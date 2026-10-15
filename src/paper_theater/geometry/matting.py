"""마스크 -> trimap -> 알파 매팅 -> 알파 임계 (J4-3).

담당: 정아람 · 작업 항목: J1-10 (툴체인), J4-3 (파이프라인)

SAM 경계는 실제 윤곽에서 몇 px 씩 벗어난다. 그 경계를 그대로 자르면 앞 시트
가장자리에 배경 색이 묻어 나오거나 물체가 깎인다. 경계 둘레만 미정으로 두고
closed-form 매팅(pymatting)으로 사진의 색 경계에 다시 맞춘다.

두 입구
-------
- :func:`matte_mask` — 마스크 하나. 알파를 ``ALPHA_THRESHOLD`` 로 다시 이진화한다.
  시트 마스크(배정 후 영역 합집합)처럼 바깥이 "그 밖 전부" 인 경우에 쓴다.
- :func:`matte_labels` — 라벨맵 전체. 영역마다 매팅하고 화소마다 **알파가 가장 큰
  영역**에 준다. 영역별로 따로 임계하면 겹침·빈틈이 생기므로 임계 대신 argmax 를
  쓴다 (두 영역 사이에서는 α_a + α_b ≈ 1 이라 임계 0.5 와 같다). 결과는 라벨맵
  계약 (tests/fixtures/README.md: 0..N-1 연속 · 빈틈 없음 · 4-연결 단일 성분) 을
  지킨다. 배정에 묶이지 않으므로 시트 마스크는 다듬은 영역의 합집합으로 만든다.

타일
----
pymatting 은 크롭 화소당 약 400 B 를 잡고 1024×768 을 한 번에 풀면 10 분을 넘는다.
미정 화소가 있는 ``TILE_PX`` 타일만 둘레 여유를 붙여 따로 푼다. 이미지 전체를 덮는
영역도 1 초 안이다 (2026-10-08 측정, 타일 경계 IoU 손실 없음).

타일 크롭에 전경이나 배경 한쪽만 있으면 closed-form 해는 그 값 하나로 상수다.
pymatting 은 이때 오류를 내므로 해를 직접 채운다.

다듬지 못하는 영역
------------------
침식하면 전경이 사라지는 얇은 영역과, 배경이 없는(이미지 전체) 영역은 매팅하지
않고 원래 화소를 그대로 지킨다 (``status``).

상수
----
정본은 ``CFG.drawing`` 이다 (아래 이름은 그 값을 가리킨다). 띠 폭과 임계값은 여전히
**임시**다. J1-10 툴체인 검증 때 쓴 값이며 실측 근거가 없다.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import ndimage

from paper_theater.config import CFG

__all__ = [
    "ALPHA_THRESHOLD",
    "TILE_PX",
    "TRIMAP_BAND_PX",
    "LabelMatte",
    "MaskMatte",
    "estimate_alpha",
    "estimate_alpha_tiled",
    "make_trimap",
    "matte_labels",
    "matte_mask",
    "threshold_alpha",
]

TRIMAP_BAND_PX = CFG.drawing.trimap_band_px
"""trimap 미정 띠의 반폭 [px]. 마스크를 이만큼 침식한 곳이 전경, 팽창한 곳 바깥이 배경."""

ALPHA_THRESHOLD = CFG.drawing.alpha_threshold
"""마스크 하나를 매팅할 때 alpha ≥ 이 값이면 전경."""

TILE_PX = CFG.drawing.matting_tile_px
"""매팅을 푸는 타일 한 변 [px]. 결과에는 거의 영향이 없고 시간·메모리를 정한다."""

MatteStatus = Literal["matted", "no_unknown", "no_fg", "no_bg"]
"""matted 매팅함 · no_unknown 미정 화소 없음 · no_fg 침식하면 전경이 없음 (얇은 영역)
· no_bg 팽창하면 배경이 없음 (이미지 전체). matted 가 아니면 원래 마스크를 그대로 쓴다."""


def make_trimap(mask: np.ndarray, band: int = TRIMAP_BAND_PX) -> np.ndarray:
    """이진 마스크(H×W, bool)에서 trimap(float64: 0 배경 / 0.5 미정 / 1 전경)을 만든다.

    이미지 가장자리는 경계로 보지 않는다 — 가장자리에 닿은 영역(하늘, 땅)이 그
    둘레에서 깎이지 않게 침식의 바깥을 전경으로 둔다.
    """
    mask = mask.astype(bool)
    fg = ndimage.binary_erosion(mask, iterations=band, border_value=1) if band else mask
    bg = ~ndimage.binary_dilation(mask, iterations=band) if band else ~mask
    trimap = np.full(mask.shape, 0.5, dtype=np.float64)
    trimap[fg] = 1.0
    trimap[bg] = 0.0
    return trimap


def _as_float_image(image: np.ndarray) -> np.ndarray:
    """H×W×3 사진을 pymatting 이 받는 float64 0..1 로. 정수형은 255 로 나눈다."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image 는 H×W×3 이어야 한다: shape={image.shape}")
    if np.issubdtype(image.dtype, np.integer):
        return image.astype(np.float64) / 255.0
    return np.clip(image.astype(np.float64), 0.0, 1.0)


def _ichol_bounded(A):
    """pymatting 기본 전처리 (ichol) 와 같은 계산이되, 미리 잡는 메모리를 행렬 크기에 맞춘다.

    ichol 은 기본으로 비영 원소 2.5 억 개 자리 (값 · 행 번호 합쳐 약 3.7 GiB) 를 크기와 상관없이
    잡는다. 타일 하나는 비영 원소가 수만 개라 그 20 배 (최소 100 만) 로 먼저 해 보고, 모자라면
    (pymatting 이 ValueError) 기본값으로 다시 한다. 한도만 다르고 계산은 같아서 결과도 같다.
    """
    from pymatting.preconditioner.ichol import ichol

    try:
        return ichol(A, max_nnz=max(20 * A.nnz, 10**6))
    except ValueError as e:
        if "max_nnz" not in str(e):
            raise
        return ichol(A)


def estimate_alpha(image: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    """image(H×W×3, float64 0..1)와 trimap 으로 알파(H×W, 0..1)를 추정한다. 한 번에 푼다."""
    from pymatting import estimate_alpha_cf

    alpha = estimate_alpha_cf(image, trimap, preconditioner=_ichol_bounded)
    return np.clip(alpha, 0.0, 1.0)


def estimate_alpha_tiled(
    image: np.ndarray,
    trimap: np.ndarray,
    *,
    tile: int = TILE_PX,
    margin: int | None = None,
) -> np.ndarray:
    """:func:`estimate_alpha` 를 미정 화소가 있는 타일에서만 푼다. 알파(H×W, 0..1).

    타일마다 ``margin`` px 둘레를 붙여 풀고 가운데만 가져온다. 기본 여유는
    ``2·TRIMAP_BAND_PX + 1`` 로, 미정 띠 너머의 전경·배경이 크롭에 들어오게 한다.
    알려진 화소는 trimap 값 그대로다.
    """
    if tile < 1:
        raise ValueError(f"tile 은 1 이상이어야 한다: {tile}")
    margin = 2 * TRIMAP_BAND_PX + 1 if margin is None else margin
    image = _as_float_image(image)
    if image.shape[:2] != trimap.shape:
        raise ValueError(
            f"사진 {image.shape[:2]} 과 trimap {trimap.shape} 크기가 다르다"
        )

    h, w = trimap.shape
    alpha = trimap.astype(np.float64).copy()
    unknown = trimap == 0.5
    for y in range(0, h, tile):
        for x in range(0, w, tile):
            core = unknown[y : y + tile, x : x + tile]
            if not core.any():
                continue
            y0, x0 = max(y - margin, 0), max(x - margin, 0)
            y1, x1 = min(y + tile + margin, h), min(x + tile + margin, w)
            crop = trimap[y0:y1, x0:x1]
            has_fg, has_bg = (crop == 1.0).any(), (crop == 0.0).any()
            if has_fg and has_bg:
                a = estimate_alpha(image[y0:y1, x0:x1], crop)[y - y0 :, x - x0 :]
                a = a[: core.shape[0], : core.shape[1]]
            else:
                # 한쪽 제약만 있으면 해는 그 값 하나로 상수다. 둘 다 없으면 미정 그대로
                a = np.full(core.shape, 1.0 if has_fg else 0.0 if has_bg else 0.5)
            alpha[y : y + tile, x : x + tile][core] = a[core]
    return alpha


def threshold_alpha(
    alpha: np.ndarray, threshold: float = ALPHA_THRESHOLD
) -> np.ndarray:
    """알파를 임계값으로 다시 이진화한다."""
    return alpha >= threshold


def _status(trimap: np.ndarray) -> MatteStatus:
    if not (trimap == 0.5).any():
        return "no_unknown"
    if not (trimap == 1.0).any():
        return "no_fg"
    if not (trimap == 0.0).any():
        return "no_bg"
    return "matted"


@dataclass(frozen=True)
class MaskMatte:
    mask: np.ndarray
    """다듬은 마스크 (H×W bool). matted 가 아니면 입력 마스크 복사본."""
    alpha: np.ndarray
    """알파 (H×W float64, 0..1). matted 가 아니면 입력 마스크를 0/1 로."""
    status: MatteStatus


def matte_mask(
    image: np.ndarray,
    mask: np.ndarray,
    *,
    band: int = TRIMAP_BAND_PX,
    threshold: float = ALPHA_THRESHOLD,
    tile: int = TILE_PX,
) -> MaskMatte:
    """마스크 하나를 사진 색 경계에 맞춘다. trimap → 타일 매팅 → 알파 임계.

    ``image`` 는 H×W×3 (uint8 또는 0..1 실수), ``mask`` 는 같은 H×W 의 bool.
    입력은 바뀌지 않는다.
    """
    mask = np.asarray(mask, dtype=bool)
    if np.asarray(image).shape[:2] != mask.shape:
        raise ValueError(
            f"사진 {np.asarray(image).shape[:2]} 과 마스크 {mask.shape} 크기가 다르다"
        )
    trimap = make_trimap(mask, band)
    status = _status(trimap)
    if status != "matted":
        return MaskMatte(mask.copy(), mask.astype(np.float64), status)
    alpha = estimate_alpha_tiled(image, trimap, tile=tile, margin=2 * band + 1)
    return MaskMatte(threshold_alpha(alpha, threshold), alpha, status)


@dataclass(frozen=True)
class LabelMatte:
    labels: np.ndarray
    """다듬은 라벨맵 (H×W int32). 입력과 같은 id 집합, 라벨맵 계약을 지킨다."""
    alpha: np.ndarray
    """화소마다 이긴 영역의 알파 (H×W float32). 미리보기·진단용이다 — ``reverted`` 로
    되돌린 화소는 되돌리기 전 값이 남는다."""
    status: dict[int, MatteStatus]
    """영역 id → 매팅 여부."""
    reverted: tuple[int, ...]
    """매팅 결과가 계약을 깨서 (끊김·소멸) 변경을 되돌린 영역 id."""


def _bbox(mask: np.ndarray, pad: int) -> tuple[slice, slice]:
    rows, cols = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    h, w = mask.shape
    return (
        slice(max(rows[0] - pad, 0), min(rows[-1] + 1 + pad, h)),
        slice(max(cols[0] - pad, 0), min(cols[-1] + 1 + pad, w)),
    )


def _restore_contract(
    original: np.ndarray, refined: np.ndarray
) -> tuple[np.ndarray, list[int]]:
    """끊기거나 사라진 영역을 고친다. 반환은 (라벨맵, 변경을 통째로 되돌린 영역 id).

    1. 영역마다 가장 큰 조각만 남기고, 나머지 조각에서 **바뀐 화소만** 원래 라벨로
       되돌린다. 매팅 argmax 가 남기는 1~2 px 섬은 대부분 여기서 풀린다.
    2. 남은 조각이 바뀌지 않은 화소뿐이면 이웃이 목을 끊은 것이므로, 조각에 4-인접한
       바뀐 화소를 되돌린다.
    3. 그래도 깨져 있으면 (사라진 영역) 그 영역이 얽힌 변경을 모두 되돌린다.

    ``original`` 은 계약을 지키는 라벨맵이다. 매 단계 바뀐 화소가 줄고, 바뀐 화소가
    없는 영역은 원래 모양이라 끊길 수 없으므로 반드시 끝난다.
    """
    from paper_theater.pixel.segment import components4

    out = refined.copy()
    n_ids = int(original.max()) + 1
    reverted: set[int] = set()
    while True:
        n, comp = components4(out)
        comp_label = np.zeros(n, dtype=np.int64)
        comp_label[comp.ravel()] = out.ravel()
        bad = np.flatnonzero(np.bincount(comp_label, minlength=n_ids) != 1)
        if bad.size == 0:
            return out, sorted(reverted)
        changed = out != original

        size = np.bincount(comp.ravel(), minlength=n)
        order = np.lexsort((-size, comp_label))  # 라벨별로 큰 조각이 먼저
        first = np.r_[True, comp_label[order][1:] != comp_label[order][:-1]]
        is_main = np.zeros(n, dtype=bool)
        is_main[order[first]] = True
        stray = ~is_main[comp]
        fix = changed & stray
        if not fix.any():
            # 조각이 바뀌지 않은 화소뿐이면 이웃이 목을 끊은 것이다. 맞닿은 바뀐 화소를 되돌린다
            fix = changed & ndimage.binary_dilation(stray)
        if fix.any():
            out[fix] = original[fix]
            continue

        undo = changed & (np.isin(out, bad) | np.isin(original, bad))
        out[undo] = original[undo]
        reverted.update(int(r) for r in bad)


def matte_labels(
    image: np.ndarray,
    labels: np.ndarray,
    *,
    band: int = TRIMAP_BAND_PX,
    tile: int = TILE_PX,
) -> LabelMatte:
    """라벨맵의 모든 영역 경계를 사진 색 경계에 맞춘다.

    입력
        image: H×W×3 사진 (uint8 또는 0..1 실수). 작업 해상도라 ``labels`` 와 같은 H×W.
        labels: 라벨맵 계약을 지키는 int 라벨맵 (L1-6 출력).
        band: trimap 미정 띠 반폭 [px]. tile: 타일 한 변 [px].

    출력
        :class:`LabelMatte`. 화소마다 알파가 가장 큰 영역 (같으면 원래 라벨). 영역은
        자기 trimap 의 전경을 알파 1 로 가지므로 미정 띠 바깥은 바뀌지 않는다.

    보장
        - 출력 라벨맵은 계약 (0..N-1 연속 · 빈틈 없음 · 4-연결 단일 성분) 을 지키고
          id 집합이 입력과 같다. 어기면 그 영역이 얽힌 변경을 되돌린다 (``reverted``).
        - 매팅하지 못한 영역 (``status`` ≠ matted) 의 화소는 다른 영역이 가져가지 않는다.
        - 입력은 바뀌지 않는다.

    오류
        ValueError: 모양이 맞지 않거나 ``labels`` 가 2 차원 정수 배열이 아닐 때.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"labels 는 2 차원 정수 배열이어야 한다: shape={labels.shape}, dtype={labels.dtype}"
        )
    img = _as_float_image(image)
    if img.shape[:2] != labels.shape:
        raise ValueError(f"사진 {img.shape[:2]} 과 라벨맵 {labels.shape} 크기가 다르다")

    margin = 2 * band + 1
    best = np.zeros(labels.shape, dtype=np.float32)
    out = labels.astype(np.int32).copy()
    status: dict[int, MatteStatus] = {}
    pending: list[tuple[int, tuple[slice, slice], np.ndarray]] = []
    for rid in (int(r) for r in np.unique(labels)):
        mask = labels == rid
        # 미정 띠와 타일 여유가 다 들어가게 자른다. 크롭 가장자리는 이미지 가장자리일
        # 때만 영역에 닿으므로 make_trimap 의 가장자리 처리와 맞는다
        win = _bbox(mask, band + margin + 1)
        trimap = make_trimap(mask[win], band)
        status[rid] = _status(trimap)
        if status[rid] == "matted":
            pending.append((rid, win, trimap))
        else:
            best[mask] = 1.0  # 다듬지 못한 영역은 지킨다

    for rid, win, trimap in pending:
        alpha = estimate_alpha_tiled(img[win], trimap, tile=tile, margin=margin)
        sub_best, sub_out = best[win], out[win]
        wins = alpha > sub_best
        sub_best[wins] = alpha[wins]
        sub_out[wins] = rid

    out, reverted = _restore_contract(labels.astype(np.int32), out)
    return LabelMatte(out, best, status, tuple(reverted))

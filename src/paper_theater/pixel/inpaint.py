"""인쇄 내용 생성 — LaMa 인페인팅, 화소별 채움 신뢰도, 쌍별 g* 이분 탐색.

담당: 이윤교 · 작업 항목: 4절

화소별 채움 신뢰도(L4-3)와 인페인팅(L4-2)이 있다. 쌍별 g* 탐색은 아직 없다.
채움 신뢰도는 인페인팅 결과를 쓰지 않으므로 LaMa 없이 계산된다.

인페인팅
--------
a 가 b 를 가릴 때, b 의 시트는 a 안쪽으로 띠 폭만큼 그림이 더 있어야 한다
(band.py). 그 자리는 사진에서 a 의 화소가 차지하고 있어 LaMa 로 지어낸다.

- 채우는 자리(``band_mask``)는 ``band.compute_exposure_band`` 가 정한다.
- 띠 폭은 하나로 주거나 (앞, 뒤) 쌍마다 따로 줄 수 있다. 안 주면 **g* 에서 드러나는 폭**
  ``band.compute_band_width_px(CFG.placement.gstar_mm)`` (7 mm 에서 약 17.6 px) 이다 (#106).
  배치가 제약을 거는 쌍은 시트 간격이 g* 를 넘지 않으므로 그보다 넓게 채울 일이 없다.
  #88 때는 g* 가 미정이라 최대 띠 폭(약 126 px)이었다. 쌍별 간격이 정해지면
  ``compute_band_width_px(gap)`` 를 쌍마다 넘긴다 (``geometry.place`` 의 ``gstar`` 와
  같은 (앞, 뒤) 키).
- 예외: 순환을 풀면서 지워진 간선(``graph.acyclic``)은 배치가 제약을 걸지 않는다. 그 쌍의
  간격이 g* 보다 넓으면 기본 폭으로는 모자란다. 배치 결과가 나오면 쌍마다 실제 간격으로
  폭을 주는 어댑터를 붙인다 (run_inpaint 의 ``--pair-gap-json`` 경로).
- LaMa 에는 띠만이 아니라 **앞 영역 전체**를 지운 것으로 넘긴다(``hole_mask``).
  띠만 지우면 띠 바깥에 남은 앞 물체를 보고 그 물체를 띠 안으로 이어 그린다.
- 사진 전체가 아니라 띠 둘레만 잘라서 넘긴다. CPU 에서 1024 px 한 장에 20 초쯤
  걸리므로 영역마다 사진 전체를 넘기면 느리다.
- 결과에서 띠 자리만 가져다 쓴다. 영역 자체의 화소는 원본 그대로다.

LaMa 는 ``simple-lama-inpainting`` 을 쓴다. 설치 방법은 requirements.txt 에 있다.
모델을 부르는 자리는 ``inpainter`` 인자로 받으므로 테스트는 LaMa 없이 돈다.

채움 신뢰도
-----------
    c(p) = exp(-d(p) / τ_c) · (1 - H(p))          (config.py PlacementSpec)

- ``d(p)``: p 에서 가장 가까운 영역 경계까지의 거리 [px]. 경계에 접한 화소는 0.
  band.py 와 같은 4-인접 경계, 등방 거리다.
- ``H(p)``: p 에 채워질 그림이 속한 영역의 질감 복잡도, [0, 1].
  p 에서 가장 가까운 경계 건너편 영역의 값이다. a 가 b 를 가릴 때 a 안쪽의 p 에는
  b 의 그림을 지어내서 채우므로, 믿을 수 있는 정도는 b 의 질감에 달려 있다.

상수 (2026-10-04)
- ``τ_c`` 는 1.44 mm 로 정해졌다 (``placement.fill_confidence_tau_c_mm``). px 로는
  ``CFG.fill_confidence_tau_c_px`` (작업 해상도에서 약 9.96 px) 를 쓴다.
- ``H`` 는 **임시 정의**다. 제안서에 정의가 없어 "영역 안쪽 평균 기울기 크기 ÷ 사진
  전체 기울기 크기의 99 백분위수" 로 잡았다. 정해지면 ``compute_region_texture`` 만
  바꾸면 된다.

경계가 가림 경계인지는 보지 않는다. 시그니처가 라벨맵만 받기 때문이고, 가리는
쪽이 아닌 화소의 값은 쓰이지 않는다 (채울 일이 없다).

깊이 배치(J3-13)에는 화소 맵 대신 쌍별 요약 ``summarize_pair_confidence`` 를 넘긴다.
``"a-b"`` (a 가 앞) 마다 a 안쪽에서 b 와의 경계가 가장 가까운 화소의 평균 · 최솟값 ·
화소 수 · 결함량 Σ(1 − c) 이다.
상수는 paper_theater.config 에서 가져온다. 코드에 숫자를 직접 쓰지 않는다.
"""

from __future__ import annotations

import io
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from unittest import mock

import numpy as np

from paper_theater.config import CFG

__all__ = [
    "FillPlan",
    "Inpainter",
    "PairConfidence",
    "build_fill_plans",
    "build_region_layers",
    "compute_boundary_distance",
    "compute_region_texture",
    "fill_confidence",
    "fill_region_band",
    "load_lama_inpainter",
    "resolve_tau_c_px",
    "run_inpainter",
    "summarize_pair_confidence",
]

Inpainter = Callable[[np.ndarray, np.ndarray], np.ndarray]
"""(사진 uint8 H×W×3, 지울 자리 uint8 H×W, 0 또는 255) → 채운 사진 uint8.

돌려주는 사진은 입력보다 아래 · 오른쪽으로 클 수 있다 (LaMa 는 8 의 배수로 덧댄다).
"""


def _check_inputs(image: np.ndarray, labelmap: np.ndarray) -> None:
    """사진과 라벨맵의 모양 · 자료형을 검사한다. 맞지 않으면 ValueError."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image 는 H×W×3 이어야 한다: shape={image.shape}")
    is_numeric = np.issubdtype(image.dtype, np.integer) or np.issubdtype(image.dtype, np.floating)
    if not is_numeric:
        raise ValueError(f"image 는 정수 또는 실수 배열이어야 한다: dtype={image.dtype}")
    if labelmap.ndim != 2 or not np.issubdtype(labelmap.dtype, np.integer):
        raise ValueError(
            f"labelmap 은 2 차원 정수 배열이어야 한다: shape={labelmap.shape}, dtype={labelmap.dtype}"
        )
    if image.shape[:2] != labelmap.shape:
        raise ValueError(f"사진 {image.shape[:2]} 과 라벨맵 {labelmap.shape} 크기가 다르다")


def resolve_tau_c_px(tau_c_px: float | None = None) -> float:
    """감쇠 상수 τ_c [px]. 인자를 주면 그 값, 안 주면 config 의 mm 값을 px 로 바꾼 값."""
    if tau_c_px is None:
        return CFG.fill_confidence_tau_c_px
    tau_px = float(tau_c_px)
    if not np.isfinite(tau_px) or tau_px <= 0:
        raise ValueError(f"τ_c 는 양수여야 한다: {tau_c_px}")
    return tau_px


def compute_boundary_distance(labelmap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """화소마다 (가장 가까운 영역 경계까지 거리 [px], 그 경계 건너편 영역 id).

    경계 화소는 4-인접 이웃 중 라벨이 다른 것이 있는 화소다 (거리 0).
    영역이 하나뿐이라 경계가 없으면 거리는 전부 inf, 건너편 id 는 전부 -1 이다.
    """
    from scipy import ndimage

    label_map = np.asarray(labelmap)
    across = np.full(label_map.shape, -1, dtype=np.int64)
    diff_h = label_map[:, :-1] != label_map[:, 1:]
    diff_v = label_map[:-1, :] != label_map[1:, :]
    across[:, :-1][diff_h] = label_map[:, 1:][diff_h]
    across[:, 1:][diff_h] = label_map[:, :-1][diff_h]
    across[:-1, :][diff_v] = label_map[1:, :][diff_v]
    across[1:, :][diff_v] = label_map[:-1, :][diff_v]

    boundary = np.zeros(label_map.shape, dtype=bool)
    boundary[:, :-1] |= diff_h
    boundary[:, 1:] |= diff_h
    boundary[:-1, :] |= diff_v
    boundary[1:, :] |= diff_v
    if not boundary.any():
        return np.full(label_map.shape, np.inf, dtype=np.float32), across

    dist_px, (rows, cols) = ndimage.distance_transform_edt(~boundary, return_indices=True)
    return dist_px.astype(np.float32), across[rows, cols]


def compute_region_texture(image: np.ndarray, labelmap: np.ndarray) -> dict[int, float]:
    """영역 id → 질감 복잡도 H ∈ [0, 1]. **임시 정의** (모듈 설명 참고).

    영역 안쪽(경계 화소 제외) 기울기 크기의 평균을 사진 전체 기울기 크기의
    ``fill_texture_ref_percentile`` 백분위수로 나눈다. 경계 화소를 빼는 것은
    영역 사이의 윤곽선이 질감으로 세어지지 않게 하려는 것이다. 안쪽 화소가 없는
    영역은 전체 화소로 잰다.
    """
    import cv2

    _check_inputs(image, labelmap)
    gray = np.asarray(image, dtype=np.float32).mean(axis=2)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    grad_ref = float(np.percentile(grad, CFG.pixel.fill_texture_ref_percentile))

    dist_px, _ = compute_boundary_distance(labelmap)
    interior = dist_px > 0
    ids, inverse = np.unique(labelmap, return_inverse=True)
    inverse = inverse.reshape(labelmap.shape)
    num_regions = ids.size
    sum_in = np.bincount(inverse[interior], weights=grad[interior], minlength=num_regions)
    cnt_in = np.bincount(inverse[interior], minlength=num_regions)
    sum_all = np.bincount(inverse.ravel(), weights=grad.ravel(), minlength=num_regions)
    cnt_all = np.bincount(inverse.ravel(), minlength=num_regions)
    grad_mean = np.where(cnt_in > 0, sum_in / np.maximum(cnt_in, 1), sum_all / cnt_all)
    texture = np.zeros(num_regions) if grad_ref <= 0 else np.clip(grad_mean / grad_ref, 0.0, 1.0)
    return {int(i): float(v) for i, v in zip(ids, texture, strict=True)}


def fill_confidence(
    image: np.ndarray,
    labelmap: np.ndarray,
    *,
    tau_c_px: float | None = None,
    band_px: float | None = None,
) -> np.ndarray:
    """화소별 채움 신뢰도 맵 ``c(p) = exp(-d(p)/τ_c) · (1 - H(p))``.

    입력
        image: 작업 해상도의 원본 사진 (H×W×3, RGB). uint8 이 기본이고 실수 배열도
            받는다. 질감은 사진 전체 기준으로 정규화하므로 값 범위와 무관하다. 고치지 않는다.
        labelmap: 영역 라벨맵 (정수 H×W, L1-6 출력 계약). 고치지 않는다.
        tau_c_px: 감쇠 상수 [px]. 안 주면 config 의 mm 값을 px 로 바꿔 쓴다
            (``CFG.fill_confidence_tau_c_px``).
        band_px: 채울 수 있는 띠의 폭 [px]. 경계에서 이보다 먼 화소는 NaN 이다.
            안 주면 최대 띠 폭 ``CFG.max_exposure_band_px`` 를 쓴다.

    출력
        ``c_map``: float32 H×W. 화소마다 "여기를 인페인팅으로 채웠을 때 믿을 수 있는
        정도" 다. 1 이 가장 믿을 만하고 0 이 가장 못 믿는다. **띠 바깥은 NaN** 이다.

    보장
        - 모양은 ``labelmap`` 과 같다. NaN 이 아닌 값은 [0, 1] 안이다.
        - 경계에서 ``band_px`` 보다 먼 화소는 NaN 이다. 어떤 간격으로 쌓아도 드러나지
          않아 채울 일이 없는 자리이고, "신뢰도 0" 과 구분하려는 것이다. 평균을 낼
          때는 ``np.nanmean`` 을 쓰거나 ``np.isfinite`` 로 걸러야 한다.
        - 영역이 하나뿐이면 (경계가 없으면) 전 화소 NaN 이다. 채울 곳이 없다.
        - 입력 배열은 바뀌지 않는다.
        - 경계에서 멀어질수록 작아진다 (같은 건너편 영역 기준).

    오류
        ValueError: ``image`` 가 H×W×3 이 아니거나 숫자형(정수 · 실수)이 아닐 때,
            ``labelmap`` 이 2 차원 정수 배열이 아닐 때, 둘의 H×W 가 다를 때,
            ``tau_c_px`` 가 양수가 아닐 때, ``band_px`` 가 음수일 때.
    """
    _check_inputs(image, labelmap)
    tau_px = resolve_tau_c_px(tau_c_px)
    band_px = CFG.max_exposure_band_px if band_px is None else float(band_px)
    if not band_px >= 0:
        raise ValueError(f"띠 폭은 음수일 수 없다: {band_px}")
    dist_px, other = compute_boundary_distance(labelmap)
    if not np.isfinite(dist_px).any():
        return np.full(labelmap.shape, np.nan, np.float32)

    texture = compute_region_texture(image, labelmap)
    ids = np.fromiter(texture.keys(), dtype=np.int64)
    values = np.fromiter(texture.values(), dtype=np.float64)
    h = values[np.searchsorted(ids, other)]
    c = np.clip(np.exp(-dist_px.astype(np.float64) / tau_px) * (1.0 - h), 0.0, 1.0)
    c[dist_px > band_px] = np.nan
    return c.astype(np.float32)



@dataclass(frozen=True)
class PairConfidence:
    """영역 쌍 하나의 채움 신뢰도 요약. 화소는 ``summarize_pair_confidence`` 가 고른 것."""

    mean: float
    """평균 c, [0, 1]."""
    min: float
    """최솟값 c, [0, 1]."""
    n_px: int
    """센 화소 수."""
    deficit_px2: float
    """결함량 Σ(1 − c) [px²]. mm² 는 ``CFG.s_mm_per_px ** 2`` 를 곱한다 (J3-13)."""


def summarize_pair_confidence(
    c_map: np.ndarray, labelmap: np.ndarray, *, band_px: float | None = None
) -> dict[str, PairConfidence]:
    """영역 쌍별 채움 신뢰도 요약 ``{"a-b": PairConfidence}``.

    a 가 b 를 가릴 때 a 안쪽에 b 의 그림을 채운다. 그 자리의 신뢰도를 쌍마다
    평균 · 최솟값 · 화소 수 · 결함량으로 줄인 값이다. 깊이 배치의 최악 노출 결함
    면적(J3-13, 결함 면적 = Σ(1 − c)·s²)이 화소 맵을 매번 집계하지 않고 쓰게 하려는 것이다.

    입력
        c_map: ``fill_confidence`` 의 출력 (float32 H×W, 띠 밖 NaN). 고치지 않는다.
        labelmap: 그 맵을 만든 라벨맵. 고치지 않는다.
        band_px: 경계에서 이 거리 [px] 안의 화소만 센다. 안 주면 g* 에서 드러나는
            띠 폭 ``band.compute_band_width_px(CFG.placement.gstar_mm)`` 이다.

    출력
        키 ``"a-b"`` (a 가 앞, b 가 뒤). 세는 화소는 a 안쪽에서 **가장 가까운 경계가
        b 와의 경계인** 화소 중 ``band_px`` 이내이고 NaN 이 아닌 것이다.
        세는 화소가 하나도 없는 쌍은 넣지 않는다. 방향은 정하지 않으므로 맞닿은
        쌍은 보통 ``"a-b"`` 와 ``"b-a"`` 가 둘 다 있다. 키는 (a, b) 오름차순이다.

    오류
        ValueError: 두 배열의 모양이 다를 때, ``labelmap`` 이 2 차원 정수 배열이
            아닐 때, ``band_px`` 가 음수이거나 유한하지 않을 때.
    """
    from paper_theater.pixel.band import compute_band_width_px

    c_map = np.asarray(c_map)
    label_map = np.asarray(labelmap)
    if label_map.ndim != 2 or not np.issubdtype(label_map.dtype, np.integer):
        raise ValueError(f"라벨맵은 2 차원 정수 배열이어야 한다: {label_map.shape} {label_map.dtype}")
    if c_map.shape != label_map.shape:
        raise ValueError(f"c_map {c_map.shape} 과 라벨맵 {label_map.shape} 모양이 다르다")
    if band_px is None:
        band_px = compute_band_width_px(CFG.placement.gstar_mm)
    band_px = float(band_px)
    if not np.isfinite(band_px) or band_px < 0:
        raise ValueError(f"띠 폭은 0 이상의 유한한 값이어야 한다: {band_px}")

    dist_px, across = compute_boundary_distance(label_map)
    used = (dist_px <= band_px) & np.isfinite(c_map) & (across >= 0)
    if not used.any():
        return {}
    pairs = np.stack([label_map[used].astype(np.int64), across[used]], axis=1)
    keys, inverse = np.unique(pairs, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    values = c_map[used].astype(np.float64)
    num_keys = len(keys)
    sums = np.bincount(inverse, weights=values, minlength=num_keys)
    counts = np.bincount(inverse, minlength=num_keys)
    deficits = np.bincount(inverse, weights=1.0 - values, minlength=num_keys)
    mins = np.full(num_keys, np.inf)
    np.minimum.at(mins, inverse, values)
    return {
        f"{int(a)}-{int(b)}": PairConfidence(
            mean=float(total / count),
            min=float(low),
            n_px=int(count),
            deficit_px2=float(deficit),
        )
        for (a, b), total, count, low, deficit in zip(
            keys, sums, counts, mins, deficits, strict=True
        )
    }

@dataclass(frozen=True)
class FillPlan:
    """뒤 영역 하나를 채우는 데 필요한 것.

    back_id: 그림이 더 필요한 (가려지는) 영역.
    front_ids: 그 영역을 가리는 영역들. 오름차순.
    front_band_px: ``front_ids`` 와 같은 순서로, 앞 영역마다 쓴 띠 폭 [px].
    band_mask: 채운 결과를 가져다 쓸 자리. bool H×W. 앞 영역들 안쪽의 띠다.
    hole_mask: LaMa 에 지운 것으로 넘길 자리. bool H×W. 앞 영역들 전체다.
    """

    back_id: int
    front_ids: tuple[int, ...]
    band_mask: np.ndarray
    hole_mask: np.ndarray
    front_band_px: tuple[float, ...] = ()


def _check_uint8_image(image: np.ndarray) -> None:
    """LaMa 에 넘길 사진은 uint8 H×W×3 이어야 한다. 아니면 ValueError."""
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(
            f"image 는 uint8 H×W×3 이어야 한다: shape={image.shape}, dtype={image.dtype}"
        )


def _resolve_pair_band_px(
    band_px: float | Mapping[tuple[int, int], float] | None, front_id: int, back_id: int
) -> float:
    """(앞, 뒤) 쌍에 쓸 띠 폭 [px]. 하나로 준 값, 쌍별 값, 또는 g* 에서 드러나는 폭."""
    from paper_theater.pixel.band import compute_band_width_px

    if band_px is None:
        return compute_band_width_px(CFG.placement.gstar_mm)
    if isinstance(band_px, Mapping):
        if (front_id, back_id) not in band_px:
            raise ValueError(f"쌍 ({front_id}, {back_id}) 의 띠 폭이 band_px 에 없다")
        width_px = float(band_px[(front_id, back_id)])
    else:
        width_px = float(band_px)
    if not (np.isfinite(width_px) and width_px >= 0):
        raise ValueError(f"띠 폭은 0 이상의 유한한 값이어야 한다: {width_px}")
    return width_px


def build_fill_plans(
    labelmap: np.ndarray,
    occlusion_pairs: Iterable[tuple[int, int]],
    *,
    band_px: float | Mapping[tuple[int, int], float] | None = None,
) -> dict[int, FillPlan]:
    """(앞 영역, 뒤 영역) 쌍들을 뒤 영역별 채움 계획으로 묶는다.

    입력
        labelmap: 영역 라벨맵 (정수 H×W). 고치지 않는다.
        occlusion_pairs: (앞 영역 id, 뒤 영역 id) 정수 쌍. relation.json 의 간선이면
            ``band.to_occlusion_pairs`` 로 바꿔서 넘긴다. 같은 쌍이 여러 번 와도 된다.
        band_px: 띠 폭 [px]. 숫자 하나면 모든 쌍에 그 폭을 쓴다. ``{(앞, 뒤): 폭}``
            이면 쌍마다 그 폭을 쓴다 (``geometry.place`` 의 ``gstar`` 와 같은 키).
            안 주면 g* 에서 드러나는 폭 ``band.compute_band_width_px(CFG.placement.gstar_mm)``.

    출력
        뒤 영역 id → ``FillPlan``. 띠가 비는 쌍(맞닿지 않은 쌍)은 빠진다. 가리는
        영역이 하나도 없는 영역은 키가 없다.

    오류
        TypeError: 쌍이 정수 두 개가 아닐 때.
        ValueError: 라벨맵에 없는 id 가 있을 때, 앞과 뒤가 같은 영역일 때,
            ``labelmap`` 이 2 차원 정수 배열이 아닐 때, 띠 폭이 음수이거나 유한하지
            않을 때, 쌍별로 준 ``band_px`` 에 어떤 쌍의 폭이 없을 때.
    """
    from paper_theater.pixel.band import compute_exposure_band

    label_map = np.asarray(labelmap)
    if label_map.ndim != 2 or not np.issubdtype(label_map.dtype, np.integer):
        raise ValueError(
            f"labelmap 은 2 차원 정수 배열이어야 한다: shape={label_map.shape}, dtype={label_map.dtype}"
        )
    region_ids = {int(i) for i in np.unique(label_map)}

    fronts_by_back: dict[int, set[int]] = {}
    for index, pair in enumerate(occlusion_pairs):
        if len(pair) != 2 or not all(isinstance(v, (int, np.integer)) for v in pair):
            raise TypeError(f"쌍 {index} 는 (앞 영역, 뒤 영역) 정수 두 개여야 한다: {pair!r}")
        front_id, back_id = int(pair[0]), int(pair[1])
        missing = [i for i in (front_id, back_id) if i not in region_ids]
        if missing:
            raise ValueError(f"쌍 {index} 에 라벨맵에 없는 영역이 있다: {missing}")
        fronts_by_back.setdefault(back_id, set()).add(front_id)

    plans: dict[int, FillPlan] = {}
    for back_id in sorted(fronts_by_back):
        band_mask = np.zeros(label_map.shape, dtype=bool)
        touching: list[int] = []
        widths_px: list[float] = []
        for front_id in sorted(fronts_by_back[back_id]):
            width_px = _resolve_pair_band_px(band_px, front_id, back_id)
            band = compute_exposure_band(label_map, front_id, back_id, band_px=width_px)
            if band.any():
                band_mask |= band
                touching.append(front_id)
                widths_px.append(width_px)
        if not touching:
            continue
        plans[back_id] = FillPlan(
            back_id=back_id,
            front_ids=tuple(touching),
            band_mask=band_mask,
            hole_mask=np.isin(label_map, touching),
            front_band_px=tuple(widths_px),
        )
    return plans


def run_inpainter(inpainter: Inpainter, image: np.ndarray, hole_mask: np.ndarray) -> np.ndarray:
    """``inpainter`` 를 한 번 부르고 결과를 입력과 같은 크기로 맞춘다.

    LaMa 는 입력을 8 의 배수로 아래 · 오른쪽에 덧대어 돌려주므로 그만큼 잘라낸다.
    지우지 않은 화소는 원본 값으로 되돌린다. 지울 자리가 없으면 부르지 않는다.

    출력
        uint8 H×W×3. 새 배열이다.

    오류
        ValueError: ``image`` 가 uint8 H×W×3 이 아닐 때, ``hole_mask`` 가 같은 H×W 의
            bool 배열이 아닐 때, 결과가 입력보다 작거나 채널이 3 이 아닐 때.
    """
    _check_uint8_image(image)
    if hole_mask.dtype != np.bool_ or hole_mask.shape != image.shape[:2]:
        raise ValueError(
            f"hole_mask 는 사진과 같은 H×W 의 bool 배열이어야 한다: "
            f"shape={hole_mask.shape}, dtype={hole_mask.dtype}"
        )
    if not hole_mask.any():
        return image.copy()

    height, width = hole_mask.shape
    mask_u8 = hole_mask.astype(np.uint8) * 255
    result = np.asarray(inpainter(np.ascontiguousarray(image), mask_u8))
    if result.ndim != 3 or result.shape[2] != 3:
        raise ValueError(f"inpainter 결과가 H×W×3 이 아니다: shape={result.shape}")
    if result.shape[0] < height or result.shape[1] < width:
        raise ValueError(f"inpainter 결과 {result.shape[:2]} 가 입력 {(height, width)} 보다 작다")
    filled = result[:height, :width].astype(np.uint8)
    filled[~hole_mask] = image[~hole_mask]
    return filled


def _compute_crop_box(mask: np.ndarray, margin_px: int) -> tuple[slice, slice]:
    """마스크를 감싸는 상자를 ``margin_px`` 만큼 넓힌 것. 사진 밖으로는 나가지 않는다."""
    rows = np.flatnonzero(mask.any(axis=1))
    cols = np.flatnonzero(mask.any(axis=0))
    height, width = mask.shape
    row_box = slice(max(int(rows[0]) - margin_px, 0), min(int(rows[-1]) + 1 + margin_px, height))
    col_box = slice(max(int(cols[0]) - margin_px, 0), min(int(cols[-1]) + 1 + margin_px, width))
    return row_box, col_box


def fill_region_band(
    image: np.ndarray,
    labelmap: np.ndarray,
    plan: FillPlan,
    *,
    inpainter: Inpainter,
    context_px: float | None = None,
) -> np.ndarray:
    """뒤 영역 하나의 그림 층을 만든다: 영역 자체 + 채운 띠.

    입력
        image: 작업 해상도의 원본 사진 (uint8 H×W×3, RGB). 고치지 않는다.
        labelmap: 영역 라벨맵 (정수 H×W). 고치지 않는다.
        plan: ``build_fill_plans`` 가 만든 계획.
        inpainter: 채우는 함수 (``Inpainter``). 실제로는 ``load_lama_inpainter()``.
        context_px: 띠 둘레로 더 잘라 넘길 폭 [px]. LaMa 가 참고할 주변 그림이다.
            안 주면 최대 띠 폭 ``CFG.max_exposure_band_px``.

    출력
        uint8 H×W×4 (RGBA). 알파는 영역 자체와 띠에서 255, 나머지에서 0 이다.
        RGB 는 영역 자체에서 원본, 띠에서 채운 값, 나머지에서 0 이다.

    오류
        ValueError: 사진 · 라벨맵 · 계획의 모양이 서로 다를 때, ``image`` 가 uint8 이
            아닐 때, ``context_px`` 가 음수일 때.
    """
    _check_uint8_image(image)
    _check_inputs(image, labelmap)
    if plan.band_mask.shape != labelmap.shape or plan.hole_mask.shape != labelmap.shape:
        raise ValueError(
            f"계획의 마스크 {plan.band_mask.shape} 와 라벨맵 {labelmap.shape} 크기가 다르다"
        )
    context_px = CFG.max_exposure_band_px if context_px is None else float(context_px)
    if not context_px >= 0:
        raise ValueError(f"둘레 폭은 음수일 수 없다: {context_px}")

    region_mask = np.asarray(labelmap) == plan.back_id
    layer = np.zeros((*labelmap.shape, 4), dtype=np.uint8)
    layer[region_mask, :3] = image[region_mask]
    layer[region_mask, 3] = 255
    if not plan.band_mask.any():
        return layer

    row_box, col_box = _compute_crop_box(plan.band_mask, int(np.ceil(context_px)))
    filled = run_inpainter(inpainter, image[row_box, col_box], plan.hole_mask[row_box, col_box])
    band_crop = plan.band_mask[row_box, col_box]
    layer_crop = layer[row_box, col_box]
    layer_crop[band_crop, :3] = filled[band_crop]
    layer_crop[band_crop, 3] = 255
    return layer


def build_region_layers(
    image: np.ndarray,
    labelmap: np.ndarray,
    occlusion_pairs: Iterable[tuple[int, int]],
    *,
    inpainter: Inpainter,
    band_px: float | Mapping[tuple[int, int], float] | None = None,
    context_px: float | None = None,
) -> dict[int, np.ndarray]:
    """모든 영역의 그림 층. 영역 id → uint8 H×W×4 (``fill_region_band`` 의 출력).

    가리는 영역이 없는 영역은 채울 띠가 없어 영역 자체만 담기고, ``inpainter`` 를
    부르지 않는다. 인자와 오류는 ``build_fill_plans`` · ``fill_region_band`` 와 같다.
    """
    _check_uint8_image(image)
    _check_inputs(image, labelmap)
    plans = build_fill_plans(labelmap, occlusion_pairs, band_px=band_px)
    empty = np.zeros(labelmap.shape, dtype=bool)
    layers: dict[int, np.ndarray] = {}
    for region_id in (int(i) for i in np.unique(labelmap)):
        plan = plans.get(region_id) or FillPlan(region_id, (), empty, empty)
        layers[region_id] = fill_region_band(
            image, labelmap, plan, inpainter=inpainter, context_px=context_px
        )
    return layers


def load_lama_inpainter(device: str | None = None) -> Inpainter:
    """LaMa 를 불러 ``Inpainter`` 로 돌려준다. 처음 부를 때 가중치를 내려받는다.

    입력
        device: ``"cpu"`` 또는 ``"cuda"``. 안 주면 ``CFG.resolve_device()``.

    오류
        RuntimeError: torch 나 ``simple-lama-inpainting`` 이 설치되어 있지 않을 때.
            설치 방법은 requirements.txt 의 LaMa 항목에 있다.
    """
    try:
        import torch
        from simple_lama_inpainting import SimpleLama
    except ImportError as exc:
        raise RuntimeError(
            "LaMa 를 불러오지 못했다. requirements.txt 의 LaMa 항목대로 설치할 것: "
            "pip install simple-lama-inpainting==0.1.2 --no-deps"
        ) from exc

    # torch.jit.load(경로) 는 C++ fopen 으로 파일을 열어, Windows 에서 경로에 한글 등 비 ASCII 가 있으면
    # (예: C:\Users\<한글 이름>\.cache\torch\hub) errno 42 로 실패한다. 파일은 파이썬으로 열어 넘긴다
    jit_load = torch.jit.load

    def _jit_load_via_python(f, *args, **kwargs):
        if isinstance(f, (str, os.PathLike)):
            with open(f, "rb") as fh:
                return jit_load(io.BytesIO(fh.read()), *args, **kwargs)
        return jit_load(f, *args, **kwargs)

    with mock.patch.object(torch.jit, "load", _jit_load_via_python):
        lama = SimpleLama(device=torch.device(device or CFG.resolve_device()))

    def _inpaint(image: np.ndarray, mask_u8: np.ndarray) -> np.ndarray:
        """사진과 지울 자리(0 또는 255)를 LaMa 에 넘기고 결과를 배열로 돌려준다."""
        return np.asarray(lama(image, mask_u8))

    return _inpaint

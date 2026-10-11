"""국소 폭 검사 — 시트 조각의 가는 부분 (재료 최소 폭 w_min, 제안서 3.2).

기존 검사와의 관계
-----------------
``pixel/split.py`` ``_compute_inscribed_radius_px`` 와 ``pixel/segment.py``
``_inscribed_radius`` 는 **최대** 내접 반지름, 곧 조각의 가장 넓은 곳을 잰다.
몸통이 굵고 목·가지만 가는 조각은 통과한다. 둘 다 픽셀 단계의 잡음 필터
(``min_region_width_px`` = 4 px) 라 그대로 둔다.

여기는 **국소** 검사다. 지름 w_min 원판을 조각 안에서 굴려 닿지 못하는 화소
(모폴로지 열림에서 깎이는 화소)가 가는 부분이다. 이 검사를 통과하면 최대 내접
검사도 반드시 통과한다.

    centers = { p : dist(p, 조각 밖) ≥ r }        r = w_min_px / 2
    covered = { p : dist(p, centers) ≤ r }
    thin    = 조각 ∧ ¬covered

화소 중심 거리로는 폭 13 px 띠와 14 px 띠가 구분되지 않는다 (둘 다 최대 거리 7).
그래서 마스크를 2 배로 올려 반 화소 단위로 잰다. 오차는 약 0.25 px (≈ 0.04 mm) 다.

원자료와 판정의 분리 (docs/metrics.md 「국소 폭 검사」)
----------------------------------------------------
원판은 **볼록 모서리**에도 닿지 못한다. 직각 모서리는 자르는 데 문제가 없는데
순수 열림은 이것도 가늘다고 한다. 그래서 둘을 나눈다.

- :func:`thin_mask` — 순수 열림. 판정 없이 닿지 못한 화소 전부
- :func:`check_sheet_width` — 가는 성분마다 **종류 · 돌출 깊이 · 면적** 을 원자료로 낸다

  =========  ====================================================
  whole      조각 전체가 가늘다 (굵은 부분이 없다)
  neck       굵은 부분 둘 이상을 잇는 목
  spur       굵은 부분 하나에만 붙은 것 — 가시, 뾰족한 끝, 모서리
  =========  ====================================================

  돌출 깊이 = 성분 화소에서 가장 가까운 굵은 화소까지 거리의 최댓값 [px]
- 판정은 ``rule`` 함수 하나다. 기본값 :func:`provisional_rule` 은 **J3-12(아람) 확정 전
  임시**다 — whole · neck 은 가늘다, spur 는 깊이가 r/2 를 넘을 때만. 직각 모서리의
  깊이는 약 0.41 r 이라 넘기고, 약 84° 보다 뾰족한 끝과 가는 가시는 잡는다

사진 가장자리
-------------
**재료로 본다** (바깥을 1 로 채운다). 시트는 가장자리에서 프레임 띠(w_f)로 이어지므로
가장자리에 붙은 띠는 끊기지 않는다. 기존 두 함수는 가장자리를 경계로 본다 — 목적이
달라서 다르다.

단위
----
w_min 은 mm 다 (``CFG.optimization.min_sheet_width_mm`` = 1 mm, 다리 실험). ``w_min_px =
w_min_mm / s``, s = ``CFG.s_mm_per_px`` 는 장변 ``CFG.long_side_px`` 기준이라, 장변이
다른 마스크에 쓰면 폭이 틀어진다. 그런 입력은 ``mm_per_px`` 를 명시해야 한다.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

__all__ = [
    "PieceWidth",
    "ThinComponent",
    "check_mask_width",
    "check_sheet_width",
    "provisional_rule",
    "thin_mask",
]

_UP = 2
"""거리 변환 배율. 반 화소 정밀도."""

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)  # 4-연결


def thin_mask(mask: np.ndarray, w_min_px: float) -> np.ndarray:
    """``mask`` 안에서 지름 ``w_min_px`` 원판이 닿지 못하는 화소 (bool, 같은 형상)."""
    import cv2

    mask = np.asarray(mask, bool)
    if mask.ndim != 2:
        raise ValueError(f"mask 는 2차원이어야 한다: {mask.shape}")
    if not w_min_px > 0:
        raise ValueError(f"w_min_px must be > 0, got {w_min_px}")
    if not mask.any():
        return np.zeros_like(mask)

    r = _UP * w_min_px / 2  # 올린 격자 단위
    pad = math.ceil(r) + 2
    up = np.repeat(np.repeat(mask, _UP, axis=0), _UP, axis=1)
    up = np.pad(up, pad, constant_values=True)  # 사진 바깥은 재료

    dist_out = cv2.distanceTransform(
        up.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
    )
    centers = dist_out >= r
    if not centers.any():
        covered = np.zeros_like(up)
    else:
        dist_c = cv2.distanceTransform(
            (~centers).astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE
        )
        covered = dist_c <= r
    thin_up = (up & ~covered)[pad:-pad, pad:-pad]
    # 원래 화소는 하위 화소 중 하나라도 가늘면 가늘다 (보수적)
    h, w = mask.shape
    return thin_up.reshape(h, _UP, w, _UP).any(axis=(1, 3)) & mask


ThinKind = Literal["whole", "neck", "spur"]


@dataclass(frozen=True)
class ThinComponent:
    """가는 화소의 4-연결 성분 하나. 판정 없는 원자료."""

    kind: ThinKind
    depth_px: float | None
    """가장 가까운 굵은 화소까지 거리의 최댓값. whole 이면 None (붙을 굵은 부분이 없다)."""
    area_px: int
    area_mm2: float


Rule = Callable[[ThinComponent, float], bool]
"""(성분, 원판 반지름 r [px]) → 가늘다고 셀지."""


def provisional_rule(c: ThinComponent, r_px: float) -> bool:
    """**J3-12(아람) 확정 전 임시** 판정 — whole · neck 은 가늘다, spur 는 깊이 > r/2 일 때만.

    직각 모서리의 깊이는 약 (√2 − 1) r ≈ 0.41 r 이라 세지 않는다.
    """
    if c.kind in ("whole", "neck"):
        return True
    return c.depth_px is not None and c.depth_px > r_px / 2


@dataclass(frozen=True)
class PieceWidth:
    sheet: int
    piece: int
    """그 시트 안의 4-연결 조각 번호 (scipy 라벨 순서, 0 부터)."""
    area_px: int
    components: tuple[ThinComponent, ...]
    """가는 성분 전부 (판정과 무관한 원자료)."""
    failing: tuple[bool, ...]
    """components 와 같은 순서. rule 이 가늘다고 한 것."""

    @property
    def thin_px(self) -> int:
        """순수 열림에서 깎인 화소 수 (판정 전)."""
        return sum(c.area_px for c in self.components)

    @property
    def failing_px(self) -> int:
        return sum(
            c.area_px for c, f in zip(self.components, self.failing, strict=True) if f
        )

    @property
    def failing_mm2(self) -> float:
        return sum(
            c.area_mm2 for c, f in zip(self.components, self.failing, strict=True) if f
        )

    @property
    def ok(self) -> bool:
        return not any(self.failing)


def _thin_components(
    piece: np.ndarray, thin: np.ndarray, px_area_mm2: float
) -> list[ThinComponent]:
    """조각 하나(자른 창) 안의 가는 성분을 종류 · 깊이 · 면적으로 나눈다.

    성분마다 따로 돌지 않고 창 전체에서 한 번에 센다 — 가는 성분은 경계의 톱니까지 합쳐 한 장에
    수천 개라, 성분마다 팽창을 돌리면 한 번 검사에 10 초가 넘는다.
    """
    from scipy.ndimage import distance_transform_edt
    from scipy.ndimage import label as label_components

    thin = thin & piece
    if not thin.any():
        return []
    covered = piece & ~thin
    cov_lab, n_cov = label_components(covered, structure=_CROSS)
    thin_lab, n_thin = label_components(thin, structure=_CROSS)
    area = np.bincount(thin_lab.ravel(), minlength=n_thin + 1)
    if n_cov == 0:
        return [
            ThinComponent("whole", None, int(area[j]), int(area[j]) * px_area_mm2)
            for j in range(1, n_thin + 1)
        ]

    # 가는 성분마다 4-이웃으로 맞닿은 굵은 성분의 수. 맞닿은 (가는 라벨, 굵은 라벨) 쌍을 네 방향에서
    # 모아 중복을 지운 뒤 가는 라벨별로 센다
    pairs = []
    for t, c in (
        (thin_lab[:, :-1], cov_lab[:, 1:]),
        (thin_lab[:, 1:], cov_lab[:, :-1]),
        (thin_lab[:-1, :], cov_lab[1:, :]),
        (thin_lab[1:, :], cov_lab[:-1, :]),
    ):
        touching = (t > 0) & (c > 0)
        pairs.append(t[touching].astype(np.int64) * (n_cov + 1) + c[touching])
    unique = np.unique(np.concatenate(pairs))
    n_touching = np.bincount(unique // (n_cov + 1), minlength=n_thin + 1)

    # 돌출 깊이 — 성분 화소에서 가장 가까운 굵은 화소까지 거리의 최댓값
    dist = distance_transform_edt(~covered)
    depth = np.zeros(n_thin + 1)
    np.maximum.at(depth, thin_lab[thin], dist[thin])

    return [
        ThinComponent(
            "neck" if n_touching[j] >= 2 else "spur",
            float(depth[j]),
            int(area[j]),
            int(area[j]) * px_area_mm2,
        )
        for j in range(1, n_thin + 1)
    ]


def _scale(
    shape: tuple[int, ...], w_min_mm: float | None, mm_per_px: float | None
) -> tuple[float, float]:
    """(w_min_px, mm_per_px). 안 준 값은 config 에서 채운다."""
    from paper_theater.config import CFG

    if len(shape) != 2:
        raise ValueError(f"labels 는 2차원이어야 한다: {shape}")
    if mm_per_px is None:
        if max(shape) != CFG.output.long_side_px:
            raise ValueError(
                f"장변 {max(shape)} px ≠ {CFG.output.long_side_px} px: "
                "s 가 틀어진다. mm_per_px 를 명시할 것"
            )
        mm_per_px = CFG.s_mm_per_px
    if w_min_mm is None:
        w_min_mm = CFG.optimization.min_sheet_width_mm
    return w_min_mm / mm_per_px, mm_per_px


def _check_mask(
    mask: np.ndarray, sheet: int, w_min_px: float, mm_per_px: float, rule: Rule
) -> list[PieceWidth]:
    """시트 하나의 마스크를 4-연결 조각으로 나눠 조각마다 가는 성분을 내고 판정한다."""
    from scipy.ndimage import find_objects
    from scipy.ndimage import label as label_components

    r_px = w_min_px / 2
    px_area_mm2 = mm_per_px * mm_per_px
    thin = thin_mask(mask, w_min_px)
    comp, _ = label_components(mask, structure=_CROSS)
    out: list[PieceWidth] = []
    for i, box in enumerate(find_objects(comp)):
        if box is None:
            continue
        piece = comp[box] == i + 1
        comps = _thin_components(piece, thin[box], px_area_mm2)
        out.append(
            PieceWidth(
                sheet,
                i,
                int(piece.sum()),
                tuple(comps),
                tuple(rule(c, r_px) for c in comps),
            )
        )
    return out


def check_mask_width(
    mask: np.ndarray,
    sheet: int = 0,
    w_min_mm: float | None = None,
    mm_per_px: float | None = None,
    rule: Rule = provisional_rule,
) -> list[PieceWidth]:
    """시트 한 장의 마스크 (그 시트에 놓인 영역의 합집합) 만 검사한다.

    :func:`check_sheet_width` 가 시트마다 하는 일과 같고, 결과의 ``sheet`` 칸에는 넘긴 번호가
    들어간다. 배정을 조금씩 바꿔 가며 바뀐 시트만 다시 잴 때 쓴다 (``graph/assign_penalty.py``).
    빈 마스크면 빈 목록이다. 인자의 기본값과 오류는 :func:`check_sheet_width` 와 같다.
    """
    mask = np.asarray(mask, bool)
    w_min_px, mm_per_px = _scale(mask.shape, w_min_mm, mm_per_px)
    return _check_mask(mask, sheet, w_min_px, mm_per_px, rule)


def check_sheet_width(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    w_min_mm: float | None = None,
    mm_per_px: float | None = None,
    rule: Rule = provisional_rule,
) -> list[PieceWidth]:
    """시트마다 영역 합집합을 4-연결 조각으로 나눠 가는 성분을 원자료로 내고 ``rule`` 로 판정한다.

    ``w_min_mm`` 을 안 주면 config 값 (``CFG.optimization.min_sheet_width_mm``) 을 쓴다.
    ``mm_per_px`` 를 안 주면 ``CFG.s_mm_per_px`` 를 쓰고, 장변이 ``CFG.long_side_px``
    가 아니면 ``ValueError``. ``rule`` 기본값은 J3-12 확정 전 임시다.
    """
    labels = np.asarray(labels)
    w_min_px, mm_per_px = _scale(labels.shape, w_min_mm, mm_per_px)

    rids = np.unique(labels)
    missing = [int(r) for r in rids if int(r) not in sheet]
    if missing:
        raise ValueError(f"시트가 배정되지 않은 영역: {missing}")
    sheet_arr = np.array([sheet[int(r)] for r in rids])
    per_px_sheet = sheet_arr[np.searchsorted(rids, labels)]

    out: list[PieceWidth] = []
    for k in sorted(set(sheet_arr.tolist())):
        out.extend(_check_mask(per_px_sheet == k, k, w_min_px, mm_per_px, rule))
    return out

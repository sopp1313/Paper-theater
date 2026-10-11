"""국소 폭 검사 (geometry/width.py)."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.geometry.width import (
    ThinComponent,
    check_sheet_width,
    provisional_rule,
    thin_mask,
)
from paper_theater.pixel.split import _compute_inscribed_radius_px


def band(width: int, h: int = 60, w: int = 80) -> np.ndarray:
    """가장자리에 닿지 않는 가로 띠. 폭 = width 화소."""
    m = np.zeros((h, w), bool)
    top = (h - width) // 2
    m[top : top + width, 10:-10] = True
    return m


@pytest.mark.parametrize(
    ("width", "w_min", "thin"),
    [(14, 14.0, False), (13, 14.0, True), (14, 13.8, False), (13, 13.8, True)],
)
def test_band_width_boundary(width, w_min, thin):
    """반 화소 정밀도 — 폭 13 과 14 가 갈린다 (화소 중심 거리로는 둘 다 7).

    띠 양 끝은 모서리라 순수 열림이 늘 깎는다. 가운데 열만 본다.
    """
    m = band(width)
    t = thin_mask(m, w_min)
    mid = t[:, 40][m[:, 40]]
    assert mid.all() if thin else not mid.any()


def test_neck_detected_where_max_inscribed_passes():
    """굵은 몸통 + 가는 목. 기존 최대 내접 검사는 통과하지만 국소 검사는 목만 잡는다."""
    m = np.zeros((80, 120), bool)
    m[10:70, 10:50] = True  # 몸통 40 x 60
    m[37:41, 50:100] = True  # 목 폭 4
    m[20:60, 100:115] = True  # 반대쪽 덩어리 15 x 40
    w_min = 10.0
    assert _compute_inscribed_radius_px(m) >= w_min / 2  # 기존 검사 통과

    t = thin_mask(m, w_min)
    assert t[39, 75]  # 목 한가운데
    assert not t[40, 30]  # 몸통 한가운데
    assert not t[40, 107]
    assert t[:, 55:95].sum() == m[:, 55:95].sum()  # 목 구간 전부 가늘다


def test_border_counts_as_material():
    """가장자리에 붙은 가는 띠는 프레임으로 이어지므로 가늘지 않다."""
    m = np.zeros((40, 40), bool)
    m[:, :4] = True  # 왼쪽 가장자리 폭 4
    assert not thin_mask(m, 10.0).any()
    m2 = np.zeros((40, 40), bool)
    m2[:, 10:14] = True  # 같은 폭, 가장자리에서 떨어짐 — 위아래 끝은 가장자리에 붙는다
    assert thin_mask(m2, 10.0)[20, 12]


def test_empty_and_bad_input():
    assert not thin_mask(np.zeros((5, 5), bool), 3.0).any()
    with pytest.raises(ValueError):
        thin_mask(np.ones((5, 5), bool), 0.0)
    with pytest.raises(ValueError):
        thin_mask(np.ones((2, 2, 2), bool), 3.0)


def test_pure_opening_flags_convex_corners():
    """순수 열림은 직각 모서리도 깎는다 — 원자료와 판정을 나눈 이유."""
    m = np.zeros((60, 60), bool)
    m[10:50, 10:50] = True  # 40 x 40, 가장자리에서 떨어진 정사각형
    t = thin_mask(m, 14.0)
    assert t[10, 10] and t[49, 49]  # 모서리
    assert not t[30, 30] and not t[10, 30]  # 가운데와 변 한가운데


def test_kinds_whole_neck_spur_and_corner():
    s = 0.5  # mm/px, w_min 7 mm = 14 px, r = 7
    labels = np.zeros((90, 200), np.int32)
    # 1: 폭 13 띠 — whole
    labels[5:18, 10:60] = 1
    # 2: 몸통 둘을 폭 4 목으로 잇는다 — neck
    labels[30:60, 10:40] = 2
    labels[43:47, 40:70] = 2
    labels[30:60, 70:100] = 2
    # 3: 몸통 + 폭 3 가시 (길이 20) — spur, 깊이 > r/2
    labels[30:70, 130:170] = 3
    labels[48:51, 170:190] = 3
    rows = check_sheet_width(
        labels, {0: 1, 1: 0, 2: 0, 3: 0}, w_min_mm=7.0, mm_per_px=s
    )
    front = {r.area_px: r for r in rows if r.sheet == 0}

    whole = front[(labels == 1).sum()]
    assert [c.kind for c in whole.components] == ["whole"]
    assert whole.components[0].depth_px is None
    assert not whole.ok and whole.failing_px == whole.area_px

    neck = front[(labels == 2).sum()]
    necks = [c for c in neck.components if c.kind == "neck"]
    assert len(necks) == 1 and necks[0].area_px >= 4 * 30
    assert not neck.ok
    # 몸통 모서리 8개는 spur 로 남지만 깊이가 r/2 이하라 판정에서 빠진다
    corners = [c for c in neck.components if c.kind == "spur"]
    assert corners and all(c.depth_px <= 3.5 for c in corners)
    assert neck.failing_px == necks[0].area_px

    spur = front[(labels == 3).sum()]
    spikes = [c for c in spur.components if c.kind == "spur" and c.depth_px > 3.5]
    assert len(spikes) == 1 and spikes[0].depth_px >= 15
    assert not spur.ok


def test_rectangle_passes_under_provisional_rule():
    """직각 모서리만 있는 굵은 조각은 원자료에 가는 화소가 있어도 통과한다."""
    labels = np.zeros((60, 80), np.int32)
    labels[10:50, 10:70] = 1
    rows = check_sheet_width(labels, {0: 1, 1: 0}, w_min_mm=7.0, mm_per_px=0.5)
    rect = next(r for r in rows if r.sheet == 0)
    assert rect.thin_px > 0  # 원자료: 모서리가 깎였다
    assert rect.ok and rect.failing_px == 0
    assert rect.failing_mm2 == 0.0


def test_rule_is_replaceable():
    labels = np.zeros((60, 80), np.int32)
    labels[10:50, 10:70] = 1
    strict = check_sheet_width(
        labels, {0: 1, 1: 0}, w_min_mm=7.0, mm_per_px=0.5, rule=lambda c, r: True
    )
    rect = next(r for r in strict if r.sheet == 0)
    assert not rect.ok and rect.failing_px == rect.thin_px
    assert rect.failing_mm2 == pytest.approx(rect.thin_px * 0.25)


def test_provisional_rule_table():
    def c(kind, depth):
        return ThinComponent(kind, depth, 1, 1.0)

    assert provisional_rule(c("whole", None), 7.0)
    assert provisional_rule(c("neck", 1.0), 7.0)
    assert not provisional_rule(c("spur", 3.5), 7.0)
    assert provisional_rule(c("spur", 3.6), 7.0)


def test_check_sheet_width_guards():
    labels = np.zeros((64, 64), np.int32)
    with pytest.raises(ValueError, match="장변"):
        check_sheet_width(labels, {0: 0}, w_min_mm=2.0)  # 1024 가 아닌데 s 미지정
    with pytest.raises(ValueError, match="배정"):
        check_sheet_width(labels, {}, w_min_mm=2.0, mm_per_px=0.5)
    # w_min 을 안 주면 config 값 (1 mm) 을 쓴다
    default = check_sheet_width(labels, {0: 0}, mm_per_px=0.5)
    assert default == check_sheet_width(labels, {0: 0}, w_min_mm=1.0, mm_per_px=0.5)


def _thin_components_one_by_one(piece, thin, px_area_mm2):
    """가는 성분을 하나씩 팽창시켜 세는 기준 구현 (느리다). 한꺼번에 세는 본 구현과 견준다."""
    from scipy.ndimage import binary_dilation, distance_transform_edt
    from scipy.ndimage import label as label_components

    cross = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    thin = thin & piece
    covered = piece & ~thin
    cov_lab, n_cov = label_components(covered, structure=cross)
    thin_lab, n_thin = label_components(thin, structure=cross)
    dist = distance_transform_edt(~covered) if n_cov else None
    out = []
    for j in range(1, n_thin + 1):
        comp = thin_lab == j
        area = int(comp.sum())
        if n_cov == 0:
            kind, depth = "whole", None
        else:
            touching = np.unique(cov_lab[binary_dilation(comp, cross) & covered])
            kind = "neck" if touching.size >= 2 else "spur"
            depth = float(dist[comp].max())
        out.append(ThinComponent(kind, depth, area, area * px_area_mm2))
    return out


@pytest.mark.parametrize("seed", range(6))
def test_thin_components_match_the_one_by_one_reference(seed):
    """굵은 덩어리 · 목 · 가시 · 톱니가 섞인 마스크에서 종류 · 깊이 · 면적이 기준 구현과 같다."""
    from scipy.ndimage import binary_dilation

    from paper_theater.geometry.width import _thin_components

    rng = np.random.default_rng(seed)
    piece = np.zeros((70, 90), bool)
    for _ in range(5):  # 굵은 덩어리
        r, c = int(rng.integers(8, 50)), int(rng.integers(8, 70))
        piece[r : r + int(rng.integers(10, 18)), c : c + int(rng.integers(10, 18))] = (
            True
        )
    for _ in range(6):  # 덩어리를 잇거나 삐져나온 가는 띠
        r, c = int(rng.integers(5, 65)), int(rng.integers(5, 60))
        if rng.random() < 0.5:
            piece[r : r + int(rng.integers(1, 4)), c : c + int(rng.integers(8, 28))] = (
                True
            )
        else:
            piece[r : r + int(rng.integers(8, 28)), c : c + int(rng.integers(1, 4))] = (
                True
            )
    piece &= ~(
        binary_dilation(piece) & (rng.random(piece.shape) < 0.03)
    )  # 가장자리 톱니
    thin = thin_mask(piece, 6.0)
    got = _thin_components(piece, thin, 0.25)
    want = _thin_components_one_by_one(piece, thin, 0.25)
    assert got == want
    assert len(got) >= 3


def test_thin_components_whole_piece():
    """굵은 부분이 하나도 없으면 전부 whole 이고 깊이는 없다."""
    from paper_theater.geometry.width import _thin_components

    piece = np.zeros((20, 40), bool)
    piece[5:7, 3:20] = True
    piece[12:14, 10:35] = True  # 떨어진 가는 띠 둘
    got = _thin_components(piece, thin_mask(piece, 8.0), 1.0)
    assert got == _thin_components_one_by_one(piece, thin_mask(piece, 8.0), 1.0)
    assert [(c.kind, c.depth_px, c.area_px) for c in got] == [
        ("whole", None, 34),
        ("whole", None, 50),
    ]

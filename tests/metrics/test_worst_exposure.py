"""J3-13 최악 노출 결함 면적 — c ≡ 1 더미와 c_map 교체 경로."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.metrics.worst_exposure import worst_exposure


def halves(n_regions=2):
    """10×10. 왼쪽 0..4 열이 영역 0, 나머지가 영역 1 (n_regions=3 이면 7..9 열이 영역 2)."""
    labels = np.zeros((10, 10), np.int32)
    labels[:, 5:] = 1
    if n_regions == 3:
        labels[:, 7:] = 2
    return labels


def graph(n, edges):
    g = RegionGraph(width=10, height=10)
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 1, 0.5, 0.5, False))
    for u, v, typ in edges:
        g.add_edge(Edge(u, v, 1.0, typ, 1 if typ == "adj" else None))
    return g


KW = {"mm_per_px": 1.0, "tan_theta": 1.0}


def test_dummy_c_gives_band_area_and_zero_defect():
    # 간격 3 mm, tanθ = 1, s = 1 → 띠 3 px. 경계 열 4 부터 1..4 열 = 4 열 × 10 행
    r = worst_exposure(
        halves(), graph(2, [(0, 1, "adj")]), {0: 0, 1: 1}, {0: 0.0, 1: 3.0}, **KW
    )
    assert r.c_is_dummy
    (p,) = r.pairs
    assert (p.front, p.back, p.gap_mm, p.band_px) == (0, 1, 3.0, 3.0)
    assert p.exposed_px == 40 and r.exposed_mm2 == 40.0
    assert r.defect_mm2 == 0.0


def test_c_map_weights_defect_by_one_minus_c():
    c = np.full((10, 10), 0.25)
    r = worst_exposure(
        halves(),
        graph(2, [(0, 1, "adj")]),
        {0: 0, 1: 1},
        {0: 0.0, 1: 3.0},
        c_map=c,
        **KW,
    )
    assert not r.c_is_dummy
    assert r.defect_mm2 == pytest.approx(40 * 0.75)


def test_nan_in_c_map_counts_as_zero_confidence():
    c = np.full((10, 10), np.nan)
    r = worst_exposure(
        halves(),
        graph(2, [(0, 1, "adj")]),
        {0: 0, 1: 1},
        {0: 0.0, 1: 3.0},
        c_map=c,
        **KW,
    )
    assert r.defect_mm2 == pytest.approx(r.exposed_mm2)


def test_pixel_goes_only_to_its_nearest_boundary():
    # 영역 1 은 5, 6 열. 5 열은 영역 0 과의 경계, 6 열은 영역 2 와의 경계다.
    # 띠 3 px 이면 5 열도 1 → 2 경계에서 1 px 안이지만, 가장 가까운 경계가 0 이라 세지 않는다
    g = graph(3, [(1, 2, "adj"), (1, 0, "adj")])
    r = worst_exposure(halves(3), g, {0: 1, 1: 0, 2: 1}, {0: 0.0, 1: 3.0}, **KW)
    n = {(p.front, p.back): p.exposed_px for p in r.pairs}
    assert n == {(1, 2): 10, (1, 0): 10}
    # 두 쌍이 영역 1 (20 화소) 을 겹치지 않고 나눠 가진다
    assert sum(n.values()) == int((halves(3) == 1).sum())


def test_band_grows_with_gap():
    g = graph(2, [(0, 1, "adj")])
    small = worst_exposure(halves(), g, {0: 0, 1: 1}, {0: 0.0, 1: 1.0}, **KW)
    big = worst_exposure(halves(), g, {0: 0, 1: 1}, {0: 0.0, 1: 4.0}, **KW)
    assert small.exposed_mm2 < big.exposed_mm2


def test_same_sheet_and_nonadj_pairs_have_no_band():
    g = graph(3, [(0, 1, "adj"), (0, 2, "nonadj")])
    r = worst_exposure(halves(3), g, {0: 0, 1: 0, 2: 1}, {0: 0.0, 1: 5.0}, **KW)
    assert r.pairs == () and r.worst_pair is None and r.exposed_mm2 == 0.0


def test_worst_pair_is_largest_defect():
    g = graph(3, [(0, 1, "adj"), (1, 2, "adj")])
    c = np.ones((10, 10))
    c[:, 5:7] = 0.0  # 1 → 2 띠가 놓이는 영역 1 만 못 믿는다
    r = worst_exposure(
        halves(3), g, {0: 0, 1: 1, 2: 2}, {0: 0.0, 1: 3.0, 2: 6.0}, c_map=c, **KW
    )
    assert (r.worst_pair.front, r.worst_pair.back) == (1, 2)
    assert r.defect_mm2 == pytest.approx(r.worst_pair.defect_mm2)


def test_uses_config_scale_by_default():
    from paper_theater.config import CFG

    r = worst_exposure(
        halves(), graph(2, [(0, 1, "adj")]), {0: 0, 1: 1}, {0: 0.0, 1: 3.0}
    )
    assert r.pairs[0].band_px == pytest.approx(
        3.0 * CFG.viewing.tan_theta / CFG.s_mm_per_px
    )


@pytest.mark.parametrize(
    "sheet,z,c,match",
    [
        ({0: 1, 1: 0}, {0: 0.0, 1: 3.0}, None, "violates order"),
        ({0: 0}, {0: 0.0, 1: 3.0}, None, "시트가 배정되지"),
        ({0: 0, 1: 1}, {0: 0.0}, None, "z 가 없다"),
        ({0: 0, 1: 1}, {0: 0.0, 1: 3.0}, np.ones((3, 3)), "모양이 다르다"),
    ],
)
def test_bad_input_raises(sheet, z, c, match):
    with pytest.raises(ValueError, match=match):
        worst_exposure(halves(), graph(2, [(0, 1, "adj")]), sheet, z, c_map=c, **KW)

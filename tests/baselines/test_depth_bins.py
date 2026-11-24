"""깊이만 보는 비교군 (B0 균등 구간 · B2 1D k-means) — 손으로 만든 그래프, fixtures/v1."""

from __future__ import annotations

import pytest

from paper_theater.baselines.depth_bins import kmeans_1d, uniform_depth_bins
from paper_theater.baselines.interval_dp import interval_cost, solve_interval_dp
from paper_theater.graph.structures import RegionGraph, Vertex
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE


def graph(depths, areas=None) -> RegionGraph:
    """region_id = 순번."""
    g = RegionGraph(10, 10, "t")
    areas = areas or [10] * len(depths)
    for rid, (d, a) in enumerate(zip(depths, areas)):
        g.add_vertex(Vertex(rid, d, a, d, d, False))
    return g


def check_shape(g: RegionGraph, sheet: dict[int, int], K: int) -> None:
    """모든 영역이 시트를 받고, 번호가 0..n−1 이고 n ≤ K 이며, 깊이에 대해 단조다."""
    assert set(sheet) == {v.region_id for v in g.vertices}
    used = sorted(set(sheet.values()))
    assert used == list(range(len(used))) and len(used) <= K
    by_depth = sorted(g.vertices, key=lambda v: (v.depth_repr, v.region_id))
    seq = [sheet[v.region_id] for v in by_depth]
    assert seq == sorted(seq)


def test_uniform_bins_cut_at_equal_width():
    # 범위 [0, 1] 을 4 등분: [0, .25) [.25, .5) [.5, .75) [.75, 1]
    g = graph([0.0, 0.2, 0.25, 0.6, 1.0])
    assert uniform_depth_bins(g, 4) == {0: 0, 1: 0, 2: 1, 3: 2, 4: 3}


def test_uniform_bins_ignore_area():
    depths = [0.0, 0.4, 0.6, 1.0]
    assert uniform_depth_bins(graph(depths), 2) == uniform_depth_bins(
        graph(depths, [1, 1, 1000, 1]), 2
    )


def test_uniform_bins_drop_empty_bins():
    # 가운데 구간이 비면 번호를 당긴다 — 쓴 시트는 2 장
    g = graph([0.0, 0.1, 0.9, 1.0])
    assert uniform_depth_bins(g, 3) == {0: 0, 1: 0, 2: 1, 3: 1}


def test_kmeans_splits_at_largest_depth_gap():
    g = graph([0.0, 0.1, 0.9, 1.0])
    assert kmeans_1d(g, 2) == {0: 0, 1: 0, 2: 1, 3: 1}


def test_kmeans_follows_area_but_can_stop_at_local_optimum():
    depths = [0.0, 0.4, 0.6, 1.0]
    assert kmeans_1d(graph(depths), 2) == {0: 0, 1: 0, 2: 1, 3: 1}
    # 0.6 영역이 크면 그 군집 중심이 0.6 에 붙는다. 전역 최적은 0.0 을 떼는 것 (interval_dp 의 같은 시험)
    # 인데, 초기 중심에서 0.0 · 0.4 · 0.6 이 한 군집으로 묶여 거기서 멈춘다 — 국소 최적
    g = graph(depths, [1, 1, 1000, 1])
    sheet = kmeans_1d(g, 2)
    assert sheet == {0: 0, 1: 0, 2: 0, 3: 1}
    best = solve_interval_dp(g, 2, cost="depth_var")
    assert best.sheet == {0: 0, 1: 1, 2: 1, 3: 1}
    assert interval_cost(g, sheet, "all", "depth_var") > best.cost


@pytest.mark.parametrize("fn", [uniform_depth_bins, kmeans_1d])
def test_same_depth_is_one_sheet(fn):
    assert fn(graph([0.5, 0.5, 0.5]), 3) == {0: 0, 1: 0, 2: 0}


@pytest.mark.parametrize("fn", [uniform_depth_bins, kmeans_1d])
def test_k_one_and_k_larger_than_vertices(fn):
    g = graph([0.0, 0.3, 1.0])
    assert fn(g, 1) == {0: 0, 1: 0, 2: 0}
    check_shape(g, fn(g, 10), 10)


@pytest.mark.parametrize("fn", [uniform_depth_bins, kmeans_1d])
def test_rejects_bad_input(fn):
    with pytest.raises(ValueError):
        fn(graph([0.0, 1.0]), 0)
    with pytest.raises(ValueError):
        fn(RegionGraph(10, 10, "t"), 2)


def test_kmeans_rejects_bad_max_iter():
    with pytest.raises(ValueError):
        kmeans_1d(graph([0.0, 1.0]), 2, max_iter=0)


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
@pytest.mark.parametrize("K", [2, 4, 6])
def test_fixtures_shape_and_kmeans_not_below_global_optimum(image_id, K):
    """실제 그래프에서 출력 모양이 맞고, k-means 의 깊이 분산은 구간 DP 전역 최적보다 작지 않다."""
    g = load_fixture_v1(image_id, "all").graph
    best = solve_interval_dp(g, K, cost="depth_var").cost
    for fn in (uniform_depth_bins, kmeans_1d):
        sheet = fn(g, K)
        check_shape(g, sheet, K)
        assert fn(g, K) == sheet  # 결정적
        assert interval_cost(g, sheet, "all", "depth_var") >= best - 1e-9 * max(1.0, best)

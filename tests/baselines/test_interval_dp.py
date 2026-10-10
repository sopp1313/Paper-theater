"""깊이 구간 제약 DP 배정 (J5-4) — 손으로 만든 그래프, 전수 탐색, fixtures/v1."""

from __future__ import annotations

import itertools
import json

import numpy as np
import pytest

from paper_theater.baselines.interval_dp import (
    interval_cost,
    interval_dp,
    solve_interval_dp,
)
from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.io.fixtures import FIXTURE_V1_DIR, load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE


def graph(depths, areas=None, edges=()) -> RegionGraph:
    """region_id = 순번. (u, v, w) 간선은 모두 adj."""
    g = RegionGraph(10, 10, "t")
    areas = areas or [10] * len(depths)
    for rid, (d, a) in enumerate(zip(depths, areas)):
        g.add_vertex(Vertex(rid, d, a, d, d, False))
    for u, v, w in edges:
        g.add_edge(Edge(u, v, w, "adj", 5))
    return g


def brute_force(g: RegionGraph, K: int, cost: str, scope: str = "all") -> float:
    """깊이 순 줄의 모든 구간 분할 (K 개 이하) 중 최소 비용."""
    order = [v.region_id for v in sorted(g.vertices, key=lambda v: (v.depth_repr, v.region_id))]
    n = len(order)
    best = np.inf
    for k in range(1, min(K, n) + 1):
        for cuts in itertools.combinations(range(1, n), k - 1):
            bounds = (0, *cuts, n)
            sheet = {r: s for s in range(k) for r in order[bounds[s] : bounds[s + 1]]}
            best = min(best, interval_cost(g, sheet, scope, cost))
    return best


def test_splits_at_largest_depth_gap():
    g = graph([0.0, 0.1, 0.9, 1.0])
    assert interval_dp(g, 2) == {0: 0, 1: 0, 2: 1, 3: 1}


def test_area_pulls_the_cut():
    # 면적이 같으면 가운데(0.4 | 0.6)가 갈린다 (0.16 < 0.187). 0.6 영역이 크면 그 시트의
    # 평균이 0.6 에 붙어 0.4 를 그쪽에 붙이는 편이 싸다 (약 0.2 < 0.24)
    depths = [0.0, 0.4, 0.6, 1.0]
    even = interval_dp(graph(depths), 2)
    heavy = interval_dp(graph(depths, [1, 1, 1000, 1]), 2)
    assert even == {0: 0, 1: 0, 2: 1, 3: 1}
    assert heavy == {0: 0, 1: 1, 2: 1, 3: 1}


def test_sheets_are_contiguous_and_monotone_in_depth():
    rng = np.random.default_rng(0)
    depths = rng.random(30).tolist()
    res = solve_interval_dp(graph(depths), 6)
    assert sorted(set(res.sheet.values())) == list(range(res.n_sheets))
    by_depth = [res.sheet[r] for r in res.order]
    assert by_depth == sorted(by_depth)
    assert res.n_sheets == 6


def test_output_matches_assign_shape():
    g = graph([0.3, 0.1, 0.2])
    sheet = interval_dp(g, 3)
    assert set(sheet) == {0, 1, 2}
    assert all(isinstance(s, int) for s in sheet.values())


def test_k_larger_than_vertices_is_clamped():
    res = solve_interval_dp(graph([0.1, 0.2]), 10)
    assert res.n_sheets == 2
    assert res.cost == pytest.approx(0.0)


def test_ties_prefer_fewer_sheets():
    # 깊이가 같으면 나눠도 분산이 0 이라 한 장으로 둔다
    res = solve_interval_dp(graph([0.5, 0.5, 0.5]), 3)
    assert res.n_sheets == 1


@pytest.mark.parametrize("seed", range(20))
@pytest.mark.parametrize("cost", ["depth_var", "violated_w"])
def test_matches_brute_force(seed, cost):
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 8))
    depths = rng.random(n).round(2).tolist()
    areas = rng.integers(1, 100, n).tolist()
    pairs = [(u, v) for u in range(n) for v in range(u + 1, n) if rng.random() < 0.4]
    edges = [(u, v, float(rng.integers(1, 50))) if rng.random() < 0.5 else (v, u, float(rng.integers(1, 50))) for u, v in pairs]
    g = graph(depths, areas, edges)
    K = int(rng.integers(1, n + 1))
    res = solve_interval_dp(g, K, cost=cost)
    assert res.n_sheets <= K
    assert res.cost == pytest.approx(interval_cost(g, res.sheet, "all", cost))
    assert res.cost == pytest.approx(brute_force(g, K, cost), abs=1e-9)


def test_violated_w_separates_occluding_pairs():
    # 0 → 1 → 2 가 깊이 순과 같으면 시트 3 장으로 다 지킨다
    g = graph([0.1, 0.2, 0.3], edges=[(0, 1, 5.0), (1, 2, 7.0)])
    res = solve_interval_dp(g, 3, cost="violated_w")
    assert res.sheet == {0: 0, 1: 1, 2: 2}
    assert res.cost == 0.0
    # 2 장이면 w 가 작은 0 → 1 을 같은 시트에 둔다
    res2 = solve_interval_dp(g, 2, cost="violated_w")
    assert res2.sheet == {0: 0, 1: 0, 2: 1}
    assert res2.cost == pytest.approx(5.0)


def test_violated_w_counts_depth_reversed_edges_as_constant():
    # 2 가 0 을 가리는데 2 가 더 멀다 — 어떤 구간 분할로도 못 지킨다
    g = graph([0.1, 0.2, 0.3], edges=[(2, 0, 4.0)])
    res = solve_interval_dp(g, 3, cost="violated_w")
    assert res.cost == pytest.approx(4.0)
    assert res.n_sheets == 1


def test_violated_w_handles_cycles():
    g = graph([0.1, 0.2, 0.3], edges=[(0, 1, 3.0), (1, 2, 3.0), (2, 0, 1.0)])
    res = solve_interval_dp(g, 3, cost="violated_w")
    assert res.cost == pytest.approx(1.0)


def test_scope_adj_ignores_nonadj_edges():
    g = graph([0.1, 0.2])
    g.add_edge(Edge(0, 1, 9.0, "nonadj", None))
    assert solve_interval_dp(g, 1, "adj", cost="violated_w").cost == 0.0
    assert solve_interval_dp(g, 1, "all", cost="violated_w").cost == pytest.approx(9.0)


def test_depth_var_ignores_edges():
    depths = [0.0, 0.1, 0.9, 1.0]
    plain = interval_dp(graph(depths), 2)
    with_edges = interval_dp(graph(depths, edges=[(3, 0, 100.0)]), 2)
    assert plain == with_edges


def test_deterministic():
    rng = np.random.default_rng(1)
    g = graph(rng.random(25).round(1).tolist())
    assert interval_dp(g, 5) == interval_dp(g, 5)


@pytest.mark.parametrize(
    "kwargs, match",
    [({"K": 0}, "K"), ({"K": 2, "cost": "kmeans"}, "cost"), ({"K": 2, "scope": "x"}, "scope")],
)
def test_bad_arguments(kwargs, match):
    with pytest.raises(ValueError, match=match):
        solve_interval_dp(graph([0.1, 0.2]), **kwargs)


def test_empty_graph():
    with pytest.raises(ValueError, match="no vertices"):
        interval_dp(RegionGraph(1, 1), 2)


@pytest.mark.parametrize("cost", ["depth_var", "violated_w"])
@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_fixtures_v1(image_id, cost):
    # fixtures/v1 배정과 같은 K 로 풀고, 같은 정점 집합에 시트를 준다
    fx = load_fixture_v1(image_id, "all")
    doc = json.loads((FIXTURE_V1_DIR / image_id / "assignment.json").read_text(encoding="utf-8"))
    K = doc["scopes"]["all"]["nSheets"]
    res = solve_interval_dp(fx.graph, K, "all", cost=cost)
    assert set(res.sheet) == {int(r) for r in doc["scopes"]["all"]["regionToSheet"]}
    assert res.n_sheets <= K
    assert res.cost == pytest.approx(interval_cost(fx.graph, res.sheet, "all", cost))

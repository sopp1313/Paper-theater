"""배정 비용표 (Y5-7): 중심 깊이, 깊이 왜곡 단항 비용, Ishikawa · 정수계획과의 일치, 시트 수 곡선.

담당: 이예은 · 작업 항목: Y5-7.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from paper_theater.baselines.interval_dp import interval_cost, solve_interval_dp
from paper_theater.config import CFG
from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.assign_cost import (
    assign_cost,
    best_k,
    compact_sheets,
    cost_curve,
    depth_unary,
    seam_pairs,
    sheet_centers,
)
from paper_theater.graph.assign_ilp import gap_limits, solve_assign
from paper_theater.graph.connectivity import (
    connectivity_from_graph,
    contract_connectivity,
    find_unanchored,
)
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.metrics.seam_length import seam_length


def graph(depths, areas=None, edges=()) -> RegionGraph:
    """깊이 · 면적으로 정점을 만들고 (u, v, w) 인접 간선을 넣는다."""
    g = RegionGraph(10, 10, "t")
    for rid, d in enumerate(depths):
        area = 10 if areas is None else areas[rid]
        g.add_vertex(Vertex(rid, d, area, d, d, True))
    for u, v, w in edges:
        g.add_edge(Edge(u, v, w, "adj", max(1, round(w))))
    return g


def random_graph(n: int, seed: int) -> RegionGraph:
    """깊이 순서를 따르는 간선만 가진 DAG (앞 영역이 뒤 영역을 가린다)."""
    rng = np.random.default_rng(seed)
    depths = sorted(rng.random(n).round(3).tolist())
    areas = rng.integers(5, 60, n).tolist()
    edges = [
        (u, v, float(rng.integers(1, 30)))
        for u in range(n)
        for v in range(u + 1, n)
        if rng.random() < 0.4
    ]
    return graph(depths, areas, edges)


# ---------------------------------------------------------------------------
# 중심 깊이 · 단항 비용
# ---------------------------------------------------------------------------


def test_centers_are_area_weighted_means_of_the_dp_intervals():
    g = graph([0.1, 0.2, 0.8, 0.9], areas=[10, 30, 20, 20])
    assert sheet_centers(g, 1) == pytest.approx([(1 + 6 + 16 + 18) / 80])
    assert sheet_centers(g, 2) == pytest.approx([0.175, 0.85])  # {0, 1} | {2, 3}
    assert sheet_centers(g, 4) == pytest.approx([0.1, 0.2, 0.8, 0.9])


def test_centers_increase_and_pad_when_fewer_sheets_are_used():
    g = graph([0.3, 0.3, 0.7])
    centers = sheet_centers(g, 5)  # 더 잘라도 분산이 줄지 않아 2 장만 쓴다
    assert len(centers) == 5
    assert centers == pytest.approx([0.3, 0.7, 0.7, 0.7, 0.7])
    for seed in range(5):
        cs = sheet_centers(random_graph(9, seed), 4)
        assert cs == sorted(cs) and len(cs) == 4


@pytest.mark.parametrize("K", [1, 2, 3, 5])
@pytest.mark.parametrize("seed", range(5))
def test_unary_of_the_dp_assignment_equals_the_dp_cost(seed, K):
    """깊이 구간 DP 의 배정에 이 깊이 왜곡을 재면 DP 의 비용과 같다 (λ_d = 1) — 같은 잣대다."""
    g = random_graph(8, seed)
    dp = solve_interval_dp(g, K, cost="depth_var")
    unary = depth_unary(g, K, weight=1.0)
    total = sum(unary[v][dp.sheet[v]] for v in dp.sheet)
    assert total == pytest.approx(dp.cost, abs=1e-9)
    assert total == pytest.approx(interval_cost(g, dp.sheet), abs=1e-9)
    assert all(len(row) == K and min(row) >= 0 for row in unary.values())


def test_unary_scales_with_weight_and_defaults_to_config():
    g = random_graph(6, 1)
    one = depth_unary(g, 3, weight=1.0)
    assert depth_unary(g, 3, weight=2.5) == {
        v: pytest.approx([2.5 * c for c in row]) for v, row in one.items()
    }
    lam = CFG.optimization.depth_distortion_weight
    assert depth_unary(g, 3) == {
        v: pytest.approx([lam * c for c in row]) for v, row in one.items()
    }
    assert all(c == 0 for row in depth_unary(g, 3, weight=0.0).values() for c in row)
    with pytest.raises(ValueError):
        depth_unary(g, 3, weight=-1.0)


# ---------------------------------------------------------------------------
# 비용 입력 한 벌 — Ishikawa · 정수계획에 같은 것을 넣는다
# ---------------------------------------------------------------------------


def test_assign_cost_lists_live_scope_edges():
    g = graph([0.1, 0.5, 0.9], edges=[(0, 1, 5.0), (1, 2, 4.0)])
    g.add_edge(Edge(0, 2, 0.001, "nonadj"))
    g.add_edge(Edge(2, 0, 9.0, "adj", 9, deleted=True))
    cost = assign_cost(g, 3, weight=1.0)
    assert cost.order == ((0, 1), (0, 2), (1, 2))  # 삭제 간선은 없다
    assert cost.same_sheet_penalty == {(0, 1): 5.0, (0, 2): 0.001, (1, 2): 4.0}
    assert cost.max_gap == gap_limits(g)
    assert set(cost.unary) == {0, 1, 2} and cost.K == 3 and len(cost.centers) == 3
    assert assign_cost(g, 3, "adj").order == ((0, 1), (1, 2))
    # total 은 정의대로: 모두 한 시트면 w 전부 + 그 시트의 깊이 왜곡
    one = dict.fromkeys(range(3), 0)
    want = 9.001 + sum(cost.unary[v][0] for v in range(3))
    assert cost.total(one) == pytest.approx(want)


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("seed", range(6))
def test_ishikawa_and_ilp_agree_on_the_same_cost_tables(seed, K):
    pytest.importorskip("maxflow")
    from paper_theater.graph.ishikawa import solve_ishikawa

    g = random_graph(8, seed)
    cost = assign_cost(g, K, weight=1.0)
    cut = solve_ishikawa(
        cost.unary,
        cost.order,
        same_sheet_penalty=cost.same_sheet_penalty,
        max_gap=cost.max_gap,
    )
    ilp = solve_assign(g, K, unary=cost.unary, max_gap=cost.max_gap)
    assert ilp.proven
    assert ilp.cost == pytest.approx(cut.cost)
    assert cost.total(ilp.sheet) == pytest.approx(ilp.cost)
    assert cost.total(cut.sheet) == pytest.approx(cut.cost)


# ---------------------------------------------------------------------------
# 시트 수 곡선
# ---------------------------------------------------------------------------


def test_curve_first_row_is_everything_on_one_sheet():
    g = random_graph(7, 3)
    rows = cost_curve(g, ks=[1, 2, 3], weight=1.0)
    assert [r.K for r in rows] == [1, 2, 3]
    total_w = sum(e.w for e in g.edges)
    one_sheet = interval_cost(g, dict.fromkeys(range(7), 0))
    assert rows[0].pair_cost == pytest.approx(total_w)
    assert rows[0].depth_cost == pytest.approx(one_sheet)
    assert rows[0].n_used == 1 and rows[0].proven
    for r in rows:
        assert r.cost == pytest.approx(r.pair_cost + r.depth_cost + r.seam_cost)
        assert r.seam_cost == 0.0  # 미정 쌍도 분할 조각도 없다
        assert r.lower_bound == pytest.approx(r.cost)
        assert set(r.sheet) == set(range(7))
    # 연결성도 간격 상한이 걸리는 간선도 없으면 시트를 더 줄 때 나빠지지 않는다
    free = graph([0.1, 0.4, 0.6, 0.9], areas=[10, 20, 30, 40])
    costs = [r.cost for r in cost_curve(free, ks=[1, 2, 3, 4], weight=1.0)]
    assert costs == sorted(costs, reverse=True) and costs[-1] == pytest.approx(0.0)


def test_best_k_takes_lowest_cost_then_smallest_k():
    g = random_graph(7, 3)
    rows = cost_curve(g, ks=[1, 2, 3, 4], weight=1.0)
    best = best_k(rows)
    assert best.cost == min(r.cost for r in rows)
    # 동률이면 K 가 작은 쪽 — 깊이가 둘뿐이라 2 장부터 비용이 0 이다
    two = graph([0.2, 0.2, 0.8])
    tie = cost_curve(two, ks=[1, 2, 3], weight=1.0)
    assert [r.cost for r in tie][1:] == pytest.approx([0.0, 0.0])
    assert best_k(tie).K == 2
    assert best_k([]) is None


def test_curve_marks_unsolved_rows():
    g = random_graph(7, 3)
    rows = cost_curve(g, ks=[2], weight=1.0, max_vertices=3)  # 정점 수 상한에 걸린다
    assert rows[0].sheet is None and rows[0].cost == math.inf and rows[0].n_used == 0
    assert best_k(rows) is None


def test_curve_on_a_fixture_with_connectivity():
    """p054 — 순환 해소 · 축약 · 연결성까지 넣은 실제 경로. 곡선이 한 번 내려갔다 다시 오른다."""
    fx = load_fixture_v1("p054_portrait_cc0", "all")
    resolved, res = resolve_cycles(fx.graph, "all")
    g = contract_merge_groups(resolved, res.merge_groups)
    conn = contract_connectivity(connectivity_from_graph(fx.graph), res.merge_groups)
    rows = cost_curve(g, ks=[1, 2, 3, 4, 5], connectivity=conn)
    assert all(r.proven for r in rows)
    for r in rows:
        assert find_unanchored(r.sheet, conn) == []
        cost = assign_cost(g, r.K)
        assert cost.total(r.sheet) == pytest.approx(r.cost)
        for (u, v), limit in cost.max_gap.items():
            assert 0 <= r.sheet[v] - r.sheet[u] <= limit
    best = best_k(rows)
    assert 1 < best.K < 5
    assert rows[0].cost > best.cost < rows[-1].cost
    assert best.n_used <= best.K


def test_compact_sheets_closes_gaps_and_keeps_relations():
    sheet = {0: 0, 1: 3, 2: 3, 3: 5, 4: 0}
    assert compact_sheets(sheet) == {0: 0, 1: 1, 2: 1, 3: 2, 4: 0}
    assert compact_sheets({0: 0, 1: 1}) == {0: 0, 1: 1}
    assert compact_sheets({}) == {}
    packed = compact_sheets(sheet)
    for a, ka in sheet.items():
        for b, kb in sheet.items():
            assert (ka < kb) == (packed[a] < packed[b])
            assert abs(packed[a] - packed[b]) <= abs(ka - kb)


# ---------------------------------------------------------------------------
# 분절 비용 λ_s
# ---------------------------------------------------------------------------


def seam_graph() -> RegionGraph:
    """0 → 1 (살아 있음), 미정 쌍 (1, 2) · (0, 3) nonadj, 분할 형제 3 · 4 (간선 3 → 4) 와 4 · 5 (지운 간선).

    3 · 4 · 5 는 영역 9 에서 잘린 조각이다. (2, 4) 는 미정 쌍이면서 형제는 아니다.
    """
    g = RegionGraph(10, 10, "t")
    for rid, d in enumerate([0.1, 0.3, 0.5, 0.6, 0.7, 0.8]):
        g.add_vertex(Vertex(rid, d, 10, d, d, True, 9 if rid >= 3 else None))
    g.add_edge(Edge(0, 1, 5.0, "adj", 5))
    g.add_edge(Edge(3, 4, 2.0, "adj", 7))
    g.add_edge(Edge(5, 4, 1.0, "adj", 3, deleted=True))
    g.add_undecided(Undecided(1, 2, "adj", 11))
    g.add_undecided(Undecided(2, 4, "adj", 13))
    g.add_undecided(Undecided(0, 3, "nonadj"))
    return g


def test_seam_pairs_are_undecided_adjacent_pairs_and_split_siblings():
    g = seam_graph()
    assert seam_pairs(g) == {(1, 2): 11, (2, 4): 13, (3, 4): 7, (4, 5): 3}


def test_seam_pairs_follow_merge_groups():
    g = seam_graph()
    # {1, 2} 를 합치면 (1, 2) 는 안쪽이라 빠지고 (2, 4) 는 대표 1 로 옮겨진다
    assert seam_pairs(g, [(2, 1)]) == {(1, 4): 13, (3, 4): 7, (4, 5): 3}
    # {3, 5} 를 합치면 (3, 4) 와 (4, 5) 가 같은 쌍 (3, 4) 가 되어 더해진다
    assert seam_pairs(g, [[3, 5]]) == {(1, 2): 11, (2, 4): 13, (3, 4): 10}
    with pytest.raises(ValueError, match="unknown vertex"):
        seam_pairs(g, [[1, 42]])


def test_assign_cost_prices_pairs_on_different_sheets():
    g = seam_graph()
    cost = assign_cost(g, 3, weight=0.0, seam_weight=2.0)
    assert cost.seam_weight == 2.0
    assert cost.seam_penalty == {(1, 2): 22.0, (2, 4): 26.0, (3, 4): 14.0, (4, 5): 6.0}
    sheet = {0: 0, 1: 1, 2: 1, 3: 1, 4: 2, 5: 2}
    assert cost.seam_cost(sheet) == pytest.approx(26.0 + 14.0)
    assert cost.pair_cost(sheet) == 0.0
    assert cost.total(sheet) == pytest.approx(40.0)
    # λ_s = 0 이면 분절 항이 없다. 기본값은 config
    assert assign_cost(g, 3, seam_weight=0.0).seam_penalty == {}
    default = assign_cost(g, 3)
    assert default.seam_weight == CFG.optimization.seam_weight
    with pytest.raises(ValueError):
        assign_cost(g, 3, seam_weight=-1.0)
    # 주어진 seams 를 그대로 쓴다. 그래프에 없는 정점이면 거른다
    given = assign_cost(g, 3, seam_weight=1.0, seams={(2, 0): 4})
    assert given.seam_penalty == {(0, 2): 4.0}
    with pytest.raises(ValueError, match="not in graph"):
        assign_cost(g, 3, seam_weight=1.0, seams={(0, 42): 4})


def test_seam_cost_equals_the_seam_length_metric():
    """Y3-6 분절 가시 길이와 같은 쌍을 센다 — λ_s 로 나누면 그 분자다."""
    fx = load_fixture_v1("p049_object_cc0", "all")
    rng = np.random.default_rng(0)
    cost = assign_cost(fx.graph, 4, seam_weight=1.0)
    assert cost.seam_penalty  # 미정 쌍이 있는 그림이다
    for _ in range(5):
        sheet = {v.region_id: int(rng.integers(0, 4)) for v in fx.graph.vertices}
        assert cost.seam_cost(sheet) == pytest.approx(
            seam_length(fx.graph, sheet).seam_px
        )


@pytest.mark.parametrize("K", [2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_ilp_with_seam_costs_matches_total(seed, K):
    g = random_graph(7, seed)
    rng = np.random.default_rng(seed)
    seams = {
        (a, b): int(rng.integers(1, 20))
        for a in range(7)
        for b in range(a + 1, 7)
        if not g.nx.has_edge(a, b) and rng.random() < 0.4
    }
    cost = assign_cost(g, K, weight=1.0, seam_weight=0.5, seams=seams)
    res = solve_assign(
        g, K, unary=cost.unary, max_gap=cost.max_gap, seam=cost.seam_penalty
    )
    assert res.proven
    assert cost.total(res.sheet) == pytest.approx(res.cost)
    rows = cost_curve(g, ks=[K], weight=1.0, seam_weight=0.5, seams=seams)
    assert rows[0].cost == pytest.approx(res.cost)
    assert rows[0].seam_cost == pytest.approx(cost.seam_cost(rows[0].sheet))
    assert rows[0].cost == pytest.approx(
        rows[0].pair_cost + rows[0].depth_cost + rows[0].seam_cost
    )

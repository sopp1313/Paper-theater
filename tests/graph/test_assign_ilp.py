"""정수계획 시트 배정 (Y4-6): 전수 탐색과의 일치, 계약(≤), 그리디와의 비교, 축약 · 펼치기.

Y5 목적 확장 (단항 비용 · 간격 상한) 과 연결성 절단면 (Y5-1) 도 여기서 전수 탐색과 맞춘다.

담당: 이예은 · 작업 항목: Y4-6, Y5-1. 합성 그래프만 쓴다.
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from paper_theater.config import CFG, Config, OutputSpec, PlacementSpec
from paper_theater.geometry.place import (
    PlacementInfeasible,
    _check_feasible,
    sheet_pairs,
)
from paper_theater.geometry.place import place as graph_place
from paper_theater.graph import synth
from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.assign_greedy import greedy_assign
from paper_theater.graph.assign_ilp import (
    assign,
    expand_sheet,
    gap_limits,
    solve_assign,
    timed_solve_assign,
)
from paper_theater.graph.bounds import earliest_levels, min_sheets
from paper_theater.graph.connectivity import (
    Connectivity,
    connectivity_from_graph,
    find_unanchored,
    forced_groups,
    unreachable,
)
from paper_theater.graph.cycles import scope_graph
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.metrics.optimality_gap import ExactSolveResult, optimality_gap
from paper_theater.metrics.separation import separation


def build(
    n: int, edges: list[tuple[int, int, float, str]], seed: int | None = 0
) -> RegionGraph:
    """정점 n 개와 (u, v, w, type) 간선. adj 의 경계는 정수.

    깊이는 시드로 흩뿌리고, seed 가 None 이면 모두 0.5 ± 0.05 (병합 손실이 작다).
    """
    rng = np.random.default_rng(seed or 0)
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        d = 0.5 if seed is None else float(rng.random())
        g.add_vertex(Vertex(rid, d, 10, max(0.0, d - 0.05), min(1.0, d + 0.05), False))
    for u, v, w, kind in edges:
        g.add_edge(Edge(u, v, w, kind, max(1, round(w)) if kind == "adj" else None))
    return g


def random_graph(
    n: int,
    density: float,
    seed: int,
    cycles: int = 0,
    nonadj: float = 0.0,
    narrow: bool = False,
) -> RegionGraph:
    """w 가 제각각인 랜덤 그래프. cycles > 0 이면 순환을 닫는 역방향 간선을 넣는다.

    narrow 면 깊이 범위가 좁아 (build 의 seed=None) 순환 해소가 병합을 고르기 쉽다.
    """
    dag = synth.random_dag(n, density, seed)
    if cycles:
        dag, _ = synth.inject_cycles(dag, cycles, seed)
    rng = np.random.default_rng(seed + 1000)
    edges = []
    for u, v in sorted(dag.edges):
        if (v, u) in dag.edges and u > v:
            continue  # 직접 맞물린 쌍은 한 방향만 둔다 (RegionGraph 제약)
        kind = "nonadj" if rng.random() < nonadj else "adj"
        edges.append((u, v, float(rng.integers(1, 40)) / 4, kind))
    return build(n, edges, None if narrow else seed)


def brute_force(
    g: RegionGraph, K: int, unary=None, max_gap=None, conn=None, seam=None
) -> float:
    """모든 배정을 훑어 ``sheet[u] ≤ sheet[v]`` (와 간격 상한 · 연결성) 를 지키는 것 중 최소 cost.

    cost 는 같은 시트에 놓인 간선의 w 합에 ``unary[v][sheet[v]]`` 합과, 다른 시트에 놓인
    ``seam`` 쌍의 값을 더한 값이다.
    """
    ids = [v.region_id for v in g.vertices]
    edges = [(u, v, d["edge"].w) for u, v, d in g.nx.edges(data=True)]
    best = math.inf
    for combo in itertools.product(range(K), repeat=len(ids)):
        s = dict(zip(ids, combo))
        if any(s[u] > s[v] for u, v, _ in edges):
            continue
        if max_gap and any(s[v] - s[u] > G for (u, v), G in max_gap.items()):
            continue
        if conn is not None and find_unanchored(s, conn):
            continue
        cost = sum(w for u, v, w in edges if s[u] == s[v])
        if unary is not None:
            cost += sum(unary[v][s[v]] for v in ids)
        if seam is not None:
            cost += sum(p for (a, b), p in seam.items() if s[a] != s[b])
        best = min(best, cost)
    return best


def random_costs(g: RegionGraph, K: int, seed: int, gap_ratio: float = 0.5):
    """(unary, max_gap). 단항 비용은 0..10 의 1/4 단위, 간격 상한은 간선의 일부에 0..2."""
    rng = np.random.default_rng(seed + 500)
    unary = {v.region_id: (rng.integers(0, 41, K) / 4).tolist() for v in g.vertices}
    max_gap = {
        (e.u, e.v): int(rng.integers(0, 3)) for e in live(g) if rng.random() < gap_ratio
    }
    return unary, max_gap


def live(g: RegionGraph) -> list[Edge]:
    return [e for e in g.edges if not e.deleted]


def snapshot(g: RegionGraph):
    return g.vertices, g.edges, g.undecided


def merge_case() -> RegionGraph:
    """0→1→2→0 순환 (병합이 더 싸다) 과 2→3, 고립 4."""
    g = build(
        5,
        [(0, 1, 10.0, "adj"), (1, 2, 10.0, "adj"), (2, 0, 10.0, "adj")],
        seed=None,
    )
    g.add_edge(Edge(2, 3, 7.0, "adj", 7))
    return g


# ---------------------------------------------------------------------------
# 최적성 · 계약
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [1, 2, 3])
@pytest.mark.parametrize("seed", range(6))
def test_matches_brute_force_on_small_graphs(seed, K):
    n = 5 + seed % 4  # 5..8
    g = random_graph(n, 0.45, seed, nonadj=0.3)
    res = solve_assign(g, K)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, K))
    assert res.lower_bound == pytest.approx(res.cost)
    assert set(res.sheet) == set(range(n))
    assert all(0 <= s < K for s in res.sheet.values())
    for e in live(g):
        assert res.sheet[e.u] <= res.sheet[e.v]


def test_matches_brute_force_with_four_sheets():
    for seed in range(3):
        g = random_graph(6, 0.5, seed)
        assert solve_assign(g, 4).cost == pytest.approx(brute_force(g, 4))


def test_k1_cost_is_sum_of_live_w():
    g = random_graph(8, 0.5, 3, nonadj=0.4)
    res = solve_assign(g, 1)
    assert res.proven
    assert res.cost == pytest.approx(sum(e.w for e in live(g)))
    assert set(res.sheet.values()) == {0}


@pytest.mark.parametrize("seed", range(4))
def test_dag_with_enough_sheets_has_zero_cost_and_strict_order(seed):
    g = random_graph(8, 0.4, seed)
    need = min_sheets(g.nx)
    for K in (need, need + 3):
        res = solve_assign(g, K)
        assert res.proven and res.cost == 0.0
        for e in live(g):
            assert res.sheet[e.u] < res.sheet[e.v]


def test_ties_resolve_to_earliest_levels():
    g = build(5, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (0, 3, 0.7, "nonadj")])
    assert assign(g, 3) == earliest_levels(g.nx) == {0: 0, 1: 1, 2: 2, 3: 1, 4: 0}
    assert assign(g, 50) == {0: 0, 1: 1, 2: 2, 3: 1, 4: 0}  # K 가 커도 같다


@pytest.mark.parametrize("seed", range(4))
def test_fewer_sheets_than_needed_still_solves_without_reversal(seed):
    g = random_graph(8, 0.5, seed)
    need = min_sheets(g.nx)
    assert need >= 3
    for K in range(1, need):
        res = solve_assign(g, K)
        assert res.sheet is not None
        assert all(0 <= s < K for s in res.sheet.values())
        for e in live(g):
            assert res.sheet[e.u] <= res.sheet[e.v]
        assert res.cost == pytest.approx(brute_force(g, K))


def test_cost_never_increases_with_more_sheets():
    g = random_graph(8, 0.5, 2, nonadj=0.2)
    costs = [solve_assign(g, K).cost for K in range(1, min_sheets(g.nx) + 2)]
    assert costs == sorted(costs, reverse=True)
    assert costs[-1] == 0.0


def test_deleted_edges_and_undecided_pairs_do_not_matter():
    base = build(6, [(0, 1, 5.0, "adj"), (1, 2, 4.0, "adj"), (3, 4, 2.0, "adj")])
    with_extras = build(6, [(0, 1, 5.0, "adj"), (1, 2, 4.0, "adj"), (3, 4, 2.0, "adj")])
    with_extras.add_edge(
        Edge(2, 0, 99.0, "adj", 99, deleted=True)
    )  # 순환을 닫던 지운 간선
    with_extras.add_edge(Edge(4, 5, 99.0, "nonadj", None, deleted=True))
    with_extras.add_undecided(Undecided(0, 5, "adj", 50))
    for K in (1, 2, 3):
        a, b = solve_assign(base, K), solve_assign(with_extras, K)
        assert (a.cost, a.sheet) == (b.cost, b.sheet)


def test_scope_adj_ignores_nonadj_edges():
    g = build(3, [(0, 1, 5.0, "adj"), (1, 2, 50.0, "nonadj")])
    assert solve_assign(g, 1, "all").cost == 55.0
    assert solve_assign(g, 1, "adj").cost == 5.0
    assert set(solve_assign(g, 1, "adj").sheet) == {0, 1, 2}


def test_errors():
    g = build(3, [(0, 1, 1.0, "adj"), (1, 2, 1.0, "adj")])
    with pytest.raises(ValueError):
        solve_assign(g, 0)
    with pytest.raises(ValueError):
        assign(g, -1)
    with pytest.raises(ValueError):
        solve_assign(g, 2, time_limit_s=0)
    with pytest.raises(ValueError):
        solve_assign(g, 2, "everything")  # type: ignore[arg-type]


def test_cyclic_graph_is_rejected_until_contracted():
    out, res = resolve_cycles(merge_case())
    assert res.merge_groups == ((0, 1, 2),)
    with pytest.raises(ValueError):
        solve_assign(out, 3)
    sheet = assign(contract_merge_groups(out, res.merge_groups), 3)
    assert sheet == {0: 0, 3: 1, 4: 0}


# ---------------------------------------------------------------------------
# 축약 → 풀이 → 펼치기 → 분리율
# ---------------------------------------------------------------------------


def test_expand_sheet_gives_group_members_the_same_sheet():
    g = merge_case()
    out, res = resolve_cycles(g)
    contracted = contract_merge_groups(out, res.merge_groups)
    sheet = assign(contracted, 3)
    full = expand_sheet(out, res.merge_groups, sheet)
    assert set(full) == {0, 1, 2, 3, 4}
    assert full[0] == full[1] == full[2] == sheet[0]
    assert full[3] == sheet[3] and full[4] == sheet[4]
    assert full == {0: 0, 1: 0, 2: 0, 3: 1, 4: 0}


def test_expand_sheet_errors():
    out, res = resolve_cycles(merge_case())
    with pytest.raises(ValueError):
        expand_sheet(out, [(0, 1), (1, 2)], {0: 0, 3: 1, 4: 0})  # 겹침
    with pytest.raises(ValueError):
        expand_sheet(out, [(0, 99)], {0: 0})  # 모르는 정점
    with pytest.raises(ValueError):
        expand_sheet(out, res.merge_groups, {0: 0, 3: 1})  # 4 가 빠짐


def test_pipeline_to_separation_on_original_graph():
    out, res = resolve_cycles(merge_case())
    contracted = contract_merge_groups(out, res.merge_groups)
    sheet = solve_assign(contracted, 3).sheet
    full = expand_sheet(out, res.merge_groups, sheet)
    sep = separation(out, full)  # 원래 그래프 (병합 그룹의 내부 간선 포함) 에서 잰다
    # 그룹 내부 간선 3 개 (10 px 씩) 는 같은 시트, 2→3 (7 px) 은 갈라져 지켰다
    assert sep.same_sheet_px == 30
    assert sep.kept_px == 7
    assert sep.reversed_px == 0
    assert sep.total_px == 37
    assert sep.ratio == pytest.approx(7 / 37)


@pytest.mark.parametrize("narrow", [False, True])
@pytest.mark.parametrize("seed", range(6))
def test_pipeline_on_random_cyclic_graphs_never_reverses_live_edges(seed, narrow):
    g = random_graph(10, 0.3, seed, cycles=3, narrow=narrow)
    out, res = resolve_cycles(g)
    contracted = contract_merge_groups(out, res.merge_groups)
    r = solve_assign(contracted, 3)
    assert r.sheet is not None
    full = expand_sheet(out, res.merge_groups, r.sheet)
    assert set(full) == {v.region_id for v in g.vertices}
    for group in res.merge_groups:
        assert len({full[m] for m in group}) == 1
    for e in live(out):
        assert full[e.u] <= full[e.v]
    assert separation(out, full).total_px >= 0


# ---------------------------------------------------------------------------
# 그리디와 비교 (resolve_cycles 후 축약한 DAG, 같은 scope · k_max)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [1, 2, 3])
@pytest.mark.parametrize("seed", range(6))
def test_exact_is_never_worse_than_greedy_and_gap_is_computable(seed, K):
    g = random_graph(12, 0.3, seed, cycles=3, nonadj=0.2)
    out, res = resolve_cycles(g, "all")
    contracted = contract_merge_groups(out, res.merge_groups)
    assert not res.has_unresolved
    greedy = greedy_assign(contracted, "all", K)
    assert greedy.dropped == ()  # DAG 라 버리는 간선이 없다
    exact = solve_assign(contracted, K, "all")
    assert exact.proven
    assert exact.cost <= greedy.violated_w * (1 + 1e-9) + 1e-9
    gap = optimality_gap(greedy.violated_w, exact)  # ValueError 가 나지 않는다
    assert 0.0 <= gap.main_b <= 1.0


def test_exact_matches_greedy_on_adj_scope_dag():
    g = random_graph(10, 0.3, 4, nonadj=0.4)
    greedy = greedy_assign(g, "adj", 2)
    exact = solve_assign(g, 2, "adj")
    assert exact.cost <= greedy.violated_w + 1e-9
    optimality_gap(greedy.violated_w, exact)


# ---------------------------------------------------------------------------
# 풀이 한도 · 결정성 · 불변
# ---------------------------------------------------------------------------


def test_max_vertices_argument_limits_exact_solve():
    g = random_graph(8, 0.4, 0)
    res = solve_assign(g, 3, max_vertices=7)
    assert res == ExactSolveResult(math.inf, 0.0, False, None, n_vertices=8)
    assert solve_assign(g, 3, max_vertices=8).proven
    with pytest.raises(ValueError):
        assign(g, 3, max_vertices=7)


def test_default_max_vertices_comes_from_config():
    from paper_theater.config import CFG

    cap = CFG.optimization.exact_solve_max_vertices
    g = build(cap + 1, [(0, 1, 1.0, "adj")])
    assert solve_assign(g, 2).sheet is None
    assert solve_assign(g, 2, max_vertices=cap + 1).proven


def test_tiny_time_limit_keeps_lower_bound_below_cost():
    g = random_graph(30, 0.25, 1, nonadj=0.3)
    total_w = sum(e.w for e in live(g))
    res = solve_assign(g, 4, time_limit_s=1e-4)
    assert not res.proven  # 0.1 ms 안에 30 정점을 증명할 수는 없다
    assert res.lower_bound <= res.cost
    assert 0.0 <= res.lower_bound <= total_w  # 해가 없어도 하한이 터무니없이 크지 않다
    if res.sheet is not None:
        for e in live(g):
            assert res.sheet[e.u] <= res.sheet[e.v]


def test_timed_solve_reports_stage_times():
    g = random_graph(8, 0.4, 5)
    res, t1, t2 = timed_solve_assign(g, 3)
    assert res.proven and res.sheet == solve_assign(g, 3).sheet
    assert t1 > 0.0 and t2 > 0.0
    # 간선이 없으면 풀지 않는다
    res0, a, b = timed_solve_assign(build(3, []), 3)
    assert (res0.cost, res0.proven, a, b) == (0.0, True, 0.0, 0.0)
    assert res0.sheet == {0: 0, 1: 0, 2: 0}


def test_same_input_gives_same_sheet_map():
    g = random_graph(12, 0.3, 7, nonadj=0.3)
    first = solve_assign(g, 2)
    for _ in range(3):
        again = solve_assign(g, 2)
        assert again.sheet == first.sheet and again.cost == first.cost


def test_input_graph_is_not_changed():
    g = random_graph(8, 0.4, 2, nonadj=0.3)
    free = next(
        (a, b)
        for a in range(8)
        for b in range(8)
        if a != b and not g.nx.has_edge(a, b) and not g.nx.has_edge(b, a)
    )
    g.add_edge(Edge(*free, 3.0, "adj", 3, deleted=True))
    before = snapshot(g)
    solve_assign(g, 2)
    assign(g, 3, "adj")
    timed_solve_assign(g, 1)
    assert snapshot(g) == before
    assert scope_graph(g, "all").number_of_edges() == len(live(g))


def test_tiny_w_edges_are_separated_when_sheets_suffice():
    # w 가 2 단계 허용 오차 (config 1e-6) 보다 작은 비인접 간선. 2 단계가 이 간선을 같은 시트로
    # 당기면 cost 가 0 이 아닌데도 proven 으로 나간다
    tiny = 1e-8
    g = build(
        6,
        [
            (0, 1, 5.0, "adj"),
            (1, 2, 4.0, "adj"),
            (0, 2, tiny, "nonadj"),
            (3, 4, tiny, "nonadj"),
            (4, 5, tiny, "nonadj"),
        ],
    )
    for K in (3, 4, 10):
        res = solve_assign(g, K)
        assert res.proven
        assert res.cost == 0.0
        for e in live(g):
            assert res.sheet[e.u] < res.sheet[e.v]


# ---------------------------------------------------------------------------
# Y5 목적 확장 — 단항 비용 · 간격 상한
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("K", [2, 3, 4])
@pytest.mark.parametrize("seed", range(8))
def test_unary_and_gap_match_brute_force(seed, K):
    n = 5 + seed % 3  # 5..7
    g = random_graph(n, 0.45, seed, nonadj=0.3)
    unary, max_gap = random_costs(g, K, seed)
    res = solve_assign(g, K, unary=unary, max_gap=max_gap)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, K, unary, max_gap))
    assert res.lower_bound == pytest.approx(res.cost)
    assert all(0 <= s < K for s in res.sheet.values())
    for e in live(g):
        assert res.sheet[e.u] <= res.sheet[e.v]
    for (u, v), G in max_gap.items():
        assert res.sheet[v] - res.sheet[u] <= G


@pytest.mark.parametrize("seed", range(4))
def test_unary_alone_and_gap_alone_match_brute_force(seed):
    g = random_graph(6, 0.5, seed)
    unary, max_gap = random_costs(g, 3, seed, gap_ratio=1.0)
    only_unary = solve_assign(g, 3, unary=unary)
    assert only_unary.cost == pytest.approx(brute_force(g, 3, unary))
    only_gap = solve_assign(g, 3, max_gap=max_gap)
    assert only_gap.cost == pytest.approx(brute_force(g, 3, None, max_gap))


@pytest.mark.parametrize("seed", range(4))
def test_zero_unary_and_loose_gap_change_nothing(seed):
    """단항 비용 0 · 걸리지 않는 간격 상한이면 Y4-6 의 해와 시트 맵까지 같다."""
    g = random_graph(8, 0.5, seed, nonadj=0.2)
    for K in (2, min_sheets(g.nx), min_sheets(g.nx) + 2):
        plain = solve_assign(g, K)
        zero = {v.region_id: [0.0] * K for v in g.vertices}
        loose = {(e.u, e.v): K - 1 for e in live(g)}
        res = solve_assign(g, K, unary=zero, max_gap=loose)
        assert res.proven
        assert (res.cost, res.sheet) == (pytest.approx(plain.cost), plain.sheet)


def test_unary_can_use_sheets_beyond_longest_path():
    """K_eff 축소가 꺼지는지 — 최장 경로는 2 장이지만 단항 비용이 뒤 시트를 싸게 만든다."""
    g = build(2, [(0, 1, 5.0, "adj")])
    assert min_sheets(g.nx) == 2
    unary = {0: [0.0, 9.0, 9.0, 9.0], 1: [9.0, 9.0, 9.0, 0.0]}
    res = solve_assign(g, 4, unary=unary)
    assert res.sheet == {0: 0, 1: 3}
    assert res.cost == 0.0


def test_unary_trades_off_against_same_sheet_penalty():
    g = build(2, [(0, 1, 5.0, "adj")])
    # 둘 다 시트 0 이 싸다. 갈라 놓는 값 (단항 +3) 이 같은 시트 벌점 (w = 5) 보다 싸면 가른다
    cheap = solve_assign(g, 2, unary={0: [0.0, 9.0], 1: [0.0, 3.0]})
    assert (cheap.sheet, cheap.cost) == ({0: 0, 1: 1}, 3.0)
    dear = solve_assign(g, 2, unary={0: [0.0, 9.0], 1: [0.0, 7.0]})
    assert (dear.sheet, dear.cost) == ({0: 0, 1: 0}, 5.0)


def test_unary_without_edges_picks_cheapest_sheet_and_earliest_tie():
    g = build(3, [])
    unary = {0: [2.0, 1.0, 1.0], 1: [0.0, 0.0, 5.0], 2: [4.0, 4.0, 3.0]}
    res = solve_assign(g, 3, unary=unary)
    assert res.proven
    assert res.sheet == {0: 1, 1: 0, 2: 2}
    assert res.cost == 4.0


def test_gap_zero_forces_same_sheet_and_gap_one_limits_distance():
    g = build(3, [(0, 1, 5.0, "adj"), (1, 2, 4.0, "adj")])
    same = solve_assign(g, 3, max_gap={(0, 1): 0})
    assert same.sheet[0] == same.sheet[1] and same.cost == 5.0
    # 2 를 맨 뒤로 당기는 단항 비용. 간격 1 이면 1 → 2 는 한 장만 떨어질 수 있다
    unary = {0: [0.0] * 4, 1: [0.0, 9.0, 9.0, 9.0], 2: [9.0, 9.0, 9.0, 0.0]}
    free = solve_assign(g, 4, unary=unary)
    assert free.sheet == {0: 0, 1: 0, 2: 3}
    near = solve_assign(g, 4, unary=unary, max_gap={(1, 2): 1})
    assert near.sheet[2] - near.sheet[1] <= 1
    assert near.cost == pytest.approx(brute_force(g, 4, unary, {(1, 2): 1}))
    assert near.cost > free.cost


def test_gap_never_makes_the_problem_infeasible():
    g = random_graph(8, 0.5, 1, nonadj=0.3)
    tight = {(e.u, e.v): 0 for e in live(g)}
    res = solve_assign(g, 4, max_gap=tight)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, 4, None, tight))
    for e in live(g):
        assert res.sheet[e.u] == res.sheet[e.v]


def test_unary_and_gap_errors():
    g = build(3, [(0, 1, 1.0, "adj"), (1, 2, 1.0, "nonadj")])
    ok = {0: [0.0, 0.0], 1: [0.0, 0.0], 2: [0.0, 0.0]}
    for bad in (
        {0: [0.0, 0.0], 1: [0.0, 0.0]},  # 정점이 빠짐
        ok | {9: [0.0, 0.0]},  # 모르는 정점
        ok | {2: [0.0, 0.0, 0.0]},  # 길이 ≠ K
        ok | {2: [0.0, -1.0]},  # 음수
        ok | {2: [0.0, math.inf]},
        ok | {2: [0.0, math.nan]},
    ):
        with pytest.raises(ValueError):
            solve_assign(g, 2, unary=bad)
    for bad in (
        {(1, 0): 1},  # 방향이 반대
        {(0, 2): 1},  # 간선이 아님
        {(0, 1): -1},
        {(0, 1): 1.5},
        {(0, 1): True},
    ):
        with pytest.raises(ValueError):
            solve_assign(g, 2, max_gap=bad)
    with pytest.raises(ValueError):
        solve_assign(g, 2, "adj", max_gap={(1, 2): 1})  # scope 밖의 간선
    # 잘못된 입력은 정점 수 상한보다 먼저 걸린다
    with pytest.raises(ValueError):
        solve_assign(g, 2, unary={0: [0.0, 0.0]}, max_vertices=1)


def test_same_input_with_unary_gives_same_sheet_map():
    g = random_graph(8, 0.45, 5, nonadj=0.3)
    unary, max_gap = random_costs(g, 3, 5)
    a = timed_solve_assign(g, 3, unary=unary, max_gap=max_gap)[0]
    b = solve_assign(g, 3, unary=unary, max_gap=max_gap)
    assert (a.cost, a.sheet) == (b.cost, b.sheet)
    assert assign(g, 3, unary=unary, max_gap=max_gap) == a.sheet


def test_gap_limits_follow_placement_constants():
    g = build(4, [(0, 1, 5.0, "adj"), (1, 2, 4.0, "nonadj"), (2, 3, 3.0, "adj")])
    g.add_edge(Edge(3, 0, 9.0, "adj", 9, deleted=True))
    limits = gap_limits(g)
    want = math.floor(CFG.placement.gstar_mm / CFG.output.g_min_mm + 1e-9)
    assert limits == {(0, 1): want, (2, 3): want}  # 비인접 1 → 2 와 삭제 간선은 없다
    assert set(gap_limits(g, gstar_mm=7.0, g_min_mm=3.0).values()) == {2}
    assert set(gap_limits(g, gstar_mm=9.0, g_min_mm=3.0).values()) == {3}
    assert set(gap_limits(g, gstar_mm=2.0, g_min_mm=3.0).values()) == {0}
    assert gap_limits(g, gstar_mm=7.0, g_min_mm=0.0) == {}
    with pytest.raises(ValueError):
        gap_limits(g, gstar_mm=0.0)
    with pytest.raises(ValueError):
        gap_limits(g, g_min_mm=-1.0)


def test_gap_limits_make_the_assignment_placeable():
    """gap_limits 없이 푼 배정은 place 의 쌍별 간격 검사에서 떨어지고, 넣고 풀면 통과한다."""
    chain = [(i, i + 1, 5.0, "adj") for i in range(4)]
    g = build(5, chain + [(0, 4, 3.0, "adj")])  # 인접 0 → 4 가 시트 4 장을 건너뛴다
    g_min, gstar, T_mm = 3.0, 7.0, 50.0
    edges = [(e.u, e.v) for e in live(g)]

    plain = solve_assign(g, 5)
    assert plain.sheet == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4} and plain.cost == 0.0
    with pytest.raises(PlacementInfeasible):
        _check_feasible(5, sheet_pairs(plain.sheet, edges, gstar), g_min, T_mm)

    limits = gap_limits(g, gstar_mm=gstar, g_min_mm=g_min)
    res = solve_assign(g, 5, max_gap=limits)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, 5, None, limits)) == 10.0
    assert res.sheet[4] - res.sheet[0] <= 2
    _check_feasible(5, sheet_pairs(res.sheet, edges, gstar), g_min, T_mm)


def test_nonadj_edge_keeps_order_but_has_no_gap_limit():
    """비인접 간선은 간격 상한 없이 순서만 — 시트를 여러 장 건너뛰어도 배치된다."""
    chain = [(i, i + 1, 5.0, "adj") for i in range(4)]
    g = build(5, chain + [(0, 4, 3.0, "nonadj")])
    limits = gap_limits(g, gstar_mm=7.0, g_min_mm=3.0)
    assert (0, 4) not in limits and set(limits) == {(i, i + 1) for i in range(4)}
    res = solve_assign(g, 5, max_gap=limits)
    assert res.sheet == {0: 0, 1: 1, 2: 2, 3: 3, 4: 4} and res.cost == 0.0
    graph_place(res.sheet, g, Config(output=OutputSpec(T_mm=50.0, g_min_mm=3.0),
                                     placement=PlacementSpec(gstar_mm=7.0)))


def test_matches_ishikawa_on_the_same_cost_tables():
    """같은 unary · max_gap 을 넣으면 Ishikawa 최소 절단 (#105) 과 최적값이 같다."""
    pytest.importorskip("maxflow")
    from paper_theater.graph.ishikawa import solve_ishikawa

    for seed in range(6):
        for K in (2, 3, 5):
            g = random_graph(7, 0.45, seed, nonadj=0.3)
            unary, max_gap = random_costs(g, K, seed)
            order = [(e.u, e.v) for e in live(g)]
            penalty = {(e.u, e.v): e.w for e in live(g)}
            cut = solve_ishikawa(
                unary, order, same_sheet_penalty=penalty, max_gap=max_gap
            )
            res = solve_assign(g, K, unary=unary, max_gap=max_gap)
            assert res.proven
            assert res.cost == pytest.approx(cut.cost)


# ---------------------------------------------------------------------------
# Y5-1 연결성 절단면
# ---------------------------------------------------------------------------


def random_conn(
    g: RegionGraph, seed: int, anchor_ratio: float = 0.3, extra: float = 0.15
) -> Connectivity:
    """adj 간선을 인접 쌍으로 쓰고 쌍을 조금 더 얹은 연결성. 모든 영역이 고정 영역에 닿게 한다."""
    rng = np.random.default_rng(seed + 900)
    ids = [v.region_id for v in g.vertices]
    pairs = {(min(e.u, e.v), max(e.u, e.v)) for e in live(g) if e.type == "adj"}
    for a, b in itertools.combinations(ids, 2):
        if rng.random() < extra:
            pairs.add((a, b))
    anchored = {v for v in ids if rng.random() < anchor_ratio}
    while True:
        conn = Connectivity(frozenset(ids), frozenset(pairs), frozenset(anchored))
        stuck = unreachable(conn)
        if not stuck:
            return conn
        anchored.add(stuck[0])


def chain(anchored) -> tuple[RegionGraph, Connectivity]:
    """0 → 1 → 2 (w = 5, 4) 가 한 줄로 맞닿아 있다."""
    g = build(3, [(0, 1, 5.0, "adj"), (1, 2, 4.0, "adj")])
    return g, connectivity_from_graph(g, anchored)


@pytest.mark.parametrize("K", [2, 3])
@pytest.mark.parametrize("seed", range(10))
def test_connectivity_matches_brute_force(seed, K):
    n = 5 + seed % 3  # 5..7
    g = random_graph(n, 0.45, seed, nonadj=0.3)
    conn = random_conn(g, seed)
    unary, max_gap = random_costs(g, K, seed)
    if seed % 2:  # 절반은 단항 비용 없이 (빈 시트를 지우는 제약이 켜지는 경로)
        unary = None
    if seed % 3 == 0:
        max_gap = None
    res = solve_assign(g, K, unary=unary, max_gap=max_gap, connectivity=conn)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, K, unary, max_gap, conn))
    assert res.lower_bound == pytest.approx(res.cost)
    assert find_unanchored(res.sheet, conn) == []
    for e in live(g):
        assert res.sheet[e.u] <= res.sheet[e.v]
    for (u, v), G in (max_gap or {}).items():
        assert res.sheet[v] - res.sheet[u] <= G
    assert 1 <= res.n_vertices <= n
    free = solve_assign(g, K, unary=unary, max_gap=max_gap)
    assert res.cost >= free.cost - 1e-9  # 제약을 더했으니 나빠질 수만 있다


@pytest.mark.parametrize("seed", range(4))
def test_connectivity_with_four_sheets_matches_brute_force(seed):
    g = random_graph(6, 0.5, seed)
    conn = random_conn(g, seed, anchor_ratio=0.2)
    res = solve_assign(g, 4, connectivity=conn)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, 4, None, None, conn))
    assert find_unanchored(res.sheet, conn) == []


def test_connectivity_pulls_floating_regions_back():
    # 고정이 0 뿐이면 1, 2 는 0 과 같은 시트에 있어야만 프레임에 이어진다
    g, conn = chain([0])
    free = solve_assign(g, 3)
    assert free.sheet == {0: 0, 1: 1, 2: 2} and free.cost == 0.0
    assert find_unanchored(free.sheet, conn) == [(1,), (2,)]
    res = solve_assign(g, 3, connectivity=conn)
    assert res.proven
    assert res.sheet == {0: 0, 1: 0, 2: 0} and res.cost == 9.0
    # 2 도 고정이면 1 은 0 이나 2 한쪽에만 붙으면 된다 — 싼 간선 (1 → 2, w = 4) 을 포기한다
    g, conn = chain([0, 2])
    res = solve_assign(g, 3, connectivity=conn)
    assert res.sheet == {0: 0, 1: 1, 2: 1} and res.cost == 4.0
    # 모두 고정이면 연결성은 아무것도 막지 않는다
    g, conn = chain([0, 1, 2])
    res = solve_assign(g, 3, connectivity=conn)
    assert (res.sheet, res.cost, res.n_cuts) == (free.sheet, 0.0, 0)


def test_connectivity_adds_cuts_for_components_larger_than_one_region():
    # 0 — 1 — 2 — 3 이 한 줄로 맞닿고 양 끝 (0, 3) 이 고정이다. 0 → 1, 3 → 2 를 가르고 싶어서
    # 연결성이 없으면 {1, 2} 가 뒤 시트에 함께 뜬다. 1 과 2 는 서로가 「프레임 쪽 이웃」 이라
    # 처음부터 넣는 영역 하나짜리 절단면으로는 이 해를 막지 못하고, 풀다가 {1, 2} 를 잘라야 한다
    g = build(4, [(0, 1, 5.0, "adj"), (3, 2, 5.0, "adj"), (1, 2, 0.0, "adj")])
    conn = connectivity_from_graph(g, [0, 3])
    free = solve_assign(g, 2)
    assert free.cost == 0.0 and find_unanchored(free.sheet, conn) == [(1, 2)]
    res = solve_assign(g, 2, connectivity=conn)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, 2, None, None, conn)) == 5.0
    assert find_unanchored(res.sheet, conn) == []
    assert res.n_cuts >= 1 and res.n_rounds >= 2


def test_connectivity_keeps_earliest_tie_break():
    # 1 과 2 는 고정이고 간선이 없다. cost 는 어디에 두든 0 이라 모두 맨 앞 시트다
    g = build(3, [(0, 1, 5.0, "adj")])
    conn = Connectivity(frozenset(range(3)), frozenset({(0, 1)}), frozenset({0, 1, 2}))
    assert assign(g, 4, connectivity=conn) == {0: 0, 1: 1, 2: 0}


def test_connectivity_without_edges_is_all_front():
    g = build(3, [])
    conn = Connectivity(
        frozenset(range(3)), frozenset({(0, 1), (1, 2)}), frozenset({0})
    )
    res = solve_assign(g, 4, connectivity=conn)
    assert res.proven and res.sheet == {0: 0, 1: 0, 2: 0} and res.cost == 0.0


def test_connectivity_errors():
    g, _ = chain([0])
    with pytest.raises(ValueError):  # 정점이 다르다
        solve_assign(
            g,
            2,
            connectivity=Connectivity(
                frozenset({0, 1}), frozenset(), frozenset({0, 1})
            ),
        )
    with pytest.raises(ValueError):  # 어떤 배정으로도 프레임에 닿을 수 없는 영역
        solve_assign(g, 2, connectivity=connectivity_from_graph(g, []))
    floating = Connectivity(frozenset(range(3)), frozenset({(0, 1)}), frozenset({0}))
    with pytest.raises(ValueError):
        solve_assign(g, 2, connectivity=floating)


def test_same_input_with_connectivity_gives_same_result():
    g = random_graph(8, 0.45, 4, nonadj=0.3)
    conn = random_conn(g, 4)
    unary, max_gap = random_costs(g, 3, 4)
    a = solve_assign(g, 3, unary=unary, max_gap=max_gap, connectivity=conn)
    b = timed_solve_assign(g, 3, unary=unary, max_gap=max_gap, connectivity=conn)[0]
    assert (a.cost, a.sheet, a.n_cuts, a.n_rounds) == (
        b.cost,
        b.sheet,
        b.n_cuts,
        b.n_rounds,
    )
    assert snapshot(g) == snapshot(g)


def test_tiny_time_limit_with_connectivity_never_returns_a_floating_sheet():
    g = random_graph(9, 0.4, 2, nonadj=0.3)
    conn = random_conn(g, 2, anchor_ratio=0.15)
    res = solve_assign(g, 4, connectivity=conn, time_limit_s=1e-6)
    assert not res.proven or find_unanchored(res.sheet, conn) == []
    if res.sheet is None:
        assert res.cost == math.inf
    else:
        assert find_unanchored(res.sheet, conn) == []
    assert res.lower_bound <= brute_force(g, 4, None, None, conn) + 1e-9


@pytest.mark.parametrize("seed", range(30))
def test_forced_merge_keeps_the_optimum(seed):
    """같은 시트 강제 영역을 합쳐 풀어도 전수 탐색과 같다 — 일부만 합쳐지는 경우를 고른다."""
    n = 7
    g = random_graph(n, 0.4, seed + 40, nonadj=0.3)
    conn = random_conn(g, seed + 40, anchor_ratio=0.35, extra=0.3)
    K = 2 + seed % 2
    unary, max_gap = random_costs(g, K, seed + 40)
    if seed % 2:
        unary = None
    res = solve_assign(g, K, unary=unary, max_gap=max_gap, connectivity=conn)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, K, unary, max_gap, conn))
    assert set(res.sheet) == set(range(n))
    assert find_unanchored(res.sheet, conn) == []
    groups = forced_groups(conn)
    # 순서 순환으로 더 묶일 수 있어 덩어리 수보다 같거나 적다
    assert 1 <= res.n_vertices <= n - sum(len(m) - 1 for m in groups)
    for members in groups:  # 묶인 영역은 같은 시트
        assert len({res.sheet[v] for v in members}) == 1


def test_forced_merge_sample_has_partial_and_no_collapse():
    """위 테스트의 표본에 「일부만 합쳐짐」 과 「안 합쳐짐」 이 모두 들어 있다 (표본이 한쪽으로 쏠리지 않게)."""
    sizes = []
    for seed in range(30):
        g = random_graph(7, 0.4, seed + 40, nonadj=0.3)
        conn = random_conn(g, seed + 40, anchor_ratio=0.35, extra=0.3)
        sizes.append(7 - sum(len(m) - 1 for m in forced_groups(conn)))
    assert sum(1 < x < 7 for x in sizes) >= 5
    assert sizes.count(7) >= 5


def test_forced_merge_reports_reduced_size_and_respects_max_vertices():
    # 0 만 고정인 한 줄 — 1 은 0 뒤에, 2 는 1 뒤에 있어 셋이 한 영역으로 합쳐진다
    g, conn = chain([0])
    res = solve_assign(g, 3, connectivity=conn, max_vertices=1)
    assert res.proven and res.n_vertices == 1
    assert res.sheet == {0: 0, 1: 0, 2: 0} and res.cost == 9.0
    # 연결성이 없으면 정점 3 개 그대로라 상한 1 에 걸린다
    assert solve_assign(g, 3, max_vertices=1).sheet is None
    assert solve_assign(g, 3, max_vertices=1).n_vertices == 3


def test_regions_tied_by_order_are_not_treated_as_touching():
    """순서 때문에 같은 시트가 된 영역들은 맞닿은 것이 아니다 — 한쪽이 고정이라고 다른 쪽이 붙지 않는다.

    0 · 5 고정, 1 은 둘 사이 (0 — 1 — 5), 4 는 1 에 둘러싸였다. 2 는 고정 영역 3 에만 붙어 있고
    1 · 4 와는 떨어져 있다. 순서 1 ≤ 2 ≤ 4 와 「4 는 1 과 같은 시트」 때문에 1 · 2 · 3 · 4 가 모두
    같은 시트지만, {1, 4} 가 프레임에 이어지려면 여전히 0 이나 5 와 같은 시트여야 한다.
    """
    g = build(
        6,
        [
            (0, 1, 5.0, "adj"),
            (1, 5, 5.0, "adj"),
            (1, 2, 1.0, "nonadj"),
            (2, 4, 1.0, "nonadj"),
        ],
    )
    conn = Connectivity(
        frozenset(range(6)),
        frozenset({(0, 1), (1, 5), (1, 4), (2, 3)}),
        frozenset({0, 3, 5}),
    )
    res = solve_assign(g, 3, connectivity=conn)
    assert res.proven
    assert find_unanchored(res.sheet, conn) == []
    assert res.cost == pytest.approx(brute_force(g, 3, None, None, conn)) == 7.0
    assert len({res.sheet[v] for v in (1, 2, 3, 4)}) == 1
    assert res.n_vertices == 3  # {0}, {1, 2, 3, 4}, {5}


# ---------------------------------------------------------------------------
# 분절 비용 (seam) — 다른 시트에 놓인 쌍에 값을 매긴다
# ---------------------------------------------------------------------------


def random_seam(
    g: RegionGraph, seed: int, ratio: float = 0.3
) -> dict[tuple[int, int], float]:
    """간선이 있든 없든 정점 쌍의 일부에 0.25..10 의 분절 값."""
    rng = np.random.default_rng(seed + 900)
    ids = sorted(v.region_id for v in g.vertices)
    return {
        (a, b): float(rng.integers(1, 41)) / 4
        for i, a in enumerate(ids)
        for b in ids[i + 1 :]
        if rng.random() < ratio
    }


@pytest.mark.parametrize("K", [2, 3])
@pytest.mark.parametrize("seed", range(8))
def test_seam_matches_brute_force(seed, K):
    g = random_graph(6, 0.4, seed)
    seam = random_seam(g, seed)
    res = solve_assign(g, K, seam=seam)
    assert res.proven
    assert res.cost == pytest.approx(brute_force(g, K, seam=seam))
    # cost 는 시트 맵에서 다시 센 값이다
    pair = sum(e.w for e in live(g) if res.sheet[e.u] == res.sheet[e.v])
    apart = sum(p for (a, b), p in seam.items() if res.sheet[a] != res.sheet[b])
    assert res.cost == pytest.approx(pair + apart)


@pytest.mark.parametrize("seed", range(6))
def test_seam_with_unary_gaps_and_connectivity_matches_brute_force(seed):
    """축소 (연결성이 있을 때 같은 시트 묶음) 를 거쳐도 분절 값이 맞게 접힌다."""
    K = 3
    g = random_graph(6, 0.5, seed)
    unary, max_gap = random_costs(g, K, seed)
    seam = random_seam(g, seed, ratio=0.5)
    conn = random_conn(g, seed, anchor_ratio=0.2)
    res = solve_assign(g, K, unary=unary, max_gap=max_gap, seam=seam, connectivity=conn)
    want = brute_force(g, K, unary, max_gap, conn, seam)
    assert res.proven and res.cost == pytest.approx(want)
    assert find_unanchored(res.sheet, conn) == []
    # 단항 비용 없이 (빈 시트를 지우는 제약이 켜지는 경로) 도 같다
    bare = solve_assign(g, K, seam=seam, connectivity=conn)
    assert bare.cost == pytest.approx(brute_force(g, K, None, None, conn, seam))


def test_seam_pulls_an_unrelated_pair_onto_one_sheet():
    """간선 없는 두 영역은 비용이 같아 어디든 놓이지만, 분절 값이 있으면 같은 시트로 간다."""
    g = build(3, [(0, 1, 5.0, "adj")])
    unary = {0: [0.0, 9.0], 1: [9.0, 0.0], 2: [0.0, 1.0]}  # 2 는 혼자면 시트 0
    free = solve_assign(g, 2, unary=unary)
    assert free.sheet[2] == 0 and free.sheet[1] == 1
    tied = solve_assign(g, 2, unary=unary, seam={(1, 2): 3.0})  # 2 를 1 곁으로: 1 < 3
    assert tied.sheet[2] == tied.sheet[1] == 1
    assert tied.cost == pytest.approx(1.0)
    pricey = solve_assign(
        g, 2, unary=unary, seam={(2, 1): 3.0, (1, 2): 0.5}
    )  # 같은 쌍은 더한다
    assert pricey.sheet[2] == 1 and pricey.cost == pytest.approx(1.0)
    cheap = solve_assign(g, 2, unary=unary, seam={(1, 2): 0.5})  # 0.5 < 1 — 갈라놓는다
    assert cheap.sheet[2] == 0 and cheap.cost == pytest.approx(0.5)


def test_seam_is_checked():
    g = build(3, [(0, 1, 5.0, "adj")])
    with pytest.raises(ValueError, match="self pair"):
        solve_assign(g, 2, seam={(1, 1): 1.0})
    with pytest.raises(ValueError, match="not in scope graph"):
        solve_assign(g, 2, seam={(1, 7): 1.0})
    with pytest.raises(ValueError, match="finite"):
        solve_assign(g, 2, seam={(1, 2): -1.0})
    with pytest.raises(ValueError, match="finite"):
        solve_assign(g, 2, seam={(1, 2): math.inf})
    # 0 인 쌍과 빈 사전은 분절 항이 없는 것과 같다
    base = solve_assign(g, 2)
    assert solve_assign(g, 2, seam={(1, 2): 0.0}).sheet == base.sheet
    assert solve_assign(g, 2, seam={}).sheet == base.sheet

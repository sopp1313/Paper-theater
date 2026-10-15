"""순환 해소의 정확해 (graph/acyclic_ilp.py) — 손으로 만든 그래프, 전수 탐색, 판정 표본 10장."""

from __future__ import annotations

import itertools
from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from paper_theater.graph import synth
from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.acyclic_ilp import resolve_cycles_ilp, resolve_cycles_with
from paper_theater.graph.assign_greedy import greedy_assign
from paper_theater.graph.cycles import cyclic_components, is_dag, scope_graph
from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.io import schema
from paper_theater.io.sources import JUDGED_SAMPLE

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def graph(n: int, edges, depth=(0.25, 0.75)) -> RegionGraph:
    """정점 n 개 (깊이 범위 ``depth``) 와 (u, v, w, type, boundary_len) 간선."""
    lo, hi = depth
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, (lo + hi) / 2, 10, lo, hi, False))
    for u, v, w, kind, b in edges:
        g.add_edge(Edge(u, v, w, kind, b))
    return g


def two_triangles(boundary=(5, 5, 5, 5, 5)) -> RegionGraph:
    """간선 0→1 을 함께 쓰는 순환 두 개. 그리디는 w 2 짜리를 하나씩 지워 4, 최적은 0→1 하나로 3.

    깊이 범위 0.5 라 병합 비용은 λ · 0.5 · Σboundary.
    """
    b01, b12, b20, b13, b30 = boundary
    return graph(
        4,
        [
            (0, 1, 3.0, "adj", b01),
            (1, 2, 2.0, "adj", b12),
            (2, 0, 2.0, "adj", b20),
            (1, 3, 2.0, "adj", b13),
            (3, 0, 2.0, "adj", b30),
        ],
    )


def random_cyclic(n: int, density: float, k: int, seed: int) -> RegionGraph:
    """tests/graph/test_acyclic.py 의 같은 이름 함수와 같다."""
    dag = synth.random_dag(n, density, seed)
    cyc, _ = synth.inject_cycles(dag, k, seed)
    rng = np.random.default_rng(seed)
    g = RegionGraph(10, 10, "rand")
    for rid in range(n):
        lo = float(rng.uniform(0.0, 0.5))
        g.add_vertex(Vertex(rid, lo + 0.1, 10, lo, lo + 0.2, False))
    for u, v in sorted(cyc.edges):
        if g.nx.has_edge(v, u):
            continue
        if rng.random() < 0.3:
            g.add_edge(Edge(u, v, float(rng.uniform(0, 0.01)), "nonadj"))
        else:
            g.add_edge(
                Edge(u, v, float(rng.uniform(0, 50)), "adj", int(rng.integers(1, 80)))
            )
    return g


def brute_force_delete(g: RegionGraph, members) -> float:
    """성분의 최소 삭제 비용을 모든 순서로 잰다 (작은 성분만)."""
    sub = scope_graph(g, "all").subgraph(members)
    w = {(u, v): g.nx.edges[u, v]["edge"].w for u, v in sub.edges}
    best = float("inf")
    for perm in itertools.permutations(members):
        pos = {v: i for i, v in enumerate(perm)}
        best = min(best, sum(x for (u, v), x in w.items() if pos[u] > pos[v]))
    return best


def snapshot(g: RegionGraph):
    return g.vertices, g.edges, g.undecided


# ---------------------------------------------------------------------------
# 손으로 만든 그래프
# ---------------------------------------------------------------------------


def test_beats_greedy_when_one_edge_breaks_two_cycles():
    g = two_triangles()
    _, greedy = resolve_cycles(g, scale=1e9)
    out, res = resolve_cycles_ilp(g, scale=1e9)
    assert greedy.total_cost == pytest.approx(4.0)
    assert res.total_cost == pytest.approx(3.0)
    assert res.deleted == ((0, 1),)
    (c,) = res.components
    assert c.choice == "delete" and c.proven and c.lower_bound == pytest.approx(3.0)
    assert is_dag(out.nx)
    assert {(e.u, e.v) for e in out.edges if e.deleted} == {(0, 1)}
    assert res.method == "ilp" and greedy.method == "greedy"
    assert res.proven is True and greedy.proven is None


def test_merge_is_chosen_only_when_cheaper_than_the_optimal_delete():
    # 병합 3.5: 그리디 삭제 (4) 보다 싸서 그리디는 병합, 최적 삭제 (3) 보다 비싸서 정확해는 삭제
    g = two_triangles()  # Σboundary 25, 깊이 범위 0.5
    assert resolve_cycles(g, scale=0.28)[1].components[0].choice == "merge"
    _, res = resolve_cycles_ilp(g, scale=0.28)
    (c,) = res.components
    assert c.merge_cost == pytest.approx(3.5)
    assert c.choice == "delete" and c.cost == pytest.approx(3.0)
    # 병합이 최적 삭제보다 싸면 병합
    out, res = resolve_cycles_ilp(g, scale=0.2)
    (c,) = res.components
    assert c.choice == "merge" and c.deleted == () and c.cost == pytest.approx(2.5)
    assert c.delete_cost == pytest.approx(3.0)  # 고르지 않은 쪽도 기록한다
    assert c.proven and c.lower_bound == pytest.approx(2.5)
    assert res.merge_groups == ((0, 1, 2, 3),)
    assert is_dag(contract_merge_groups(out, res.merge_groups).nx)


def test_tie_goes_to_delete():
    # Σboundary 6, 깊이 범위 0.5, λ 1 → 병합 3.0 = 최적 삭제 3.0
    g = two_triangles(boundary=(2, 1, 1, 1, 1))
    (c,) = resolve_cycles_ilp(g)[1].components
    assert c.merge_cost == c.delete_cost == 3.0
    assert c.choice == "delete"


def test_nonadj_only_cycle_is_forced_to_delete():
    g = graph(
        3,
        [
            (0, 1, 1.0, "nonadj", None),
            (1, 2, 1.0, "nonadj", None),
            (2, 0, 2.0, "nonadj", None),
        ],
    )
    (c,) = resolve_cycles_ilp(g)[1].components
    assert c.forced_delete and c.choice == "delete" and c.merge_cost == 0.0
    assert c.lower_bound == pytest.approx(1.0)


def test_fewest_edges_among_equal_cost_deletions():
    # 순환 두 개가 0→1 (w 2) 을 함께 쓴다. 0→1 하나를 지우든 1→2 · 1→3 (1 + 1) 둘을 지우든 2 다.
    # 간선 수가 적은 쪽을 고른다
    g = graph(
        4,
        [
            (0, 1, 2.0, "adj", 5),
            (1, 2, 1.0, "adj", 5),
            (2, 0, 5.0, "adj", 5),
            (1, 3, 1.0, "adj", 5),
            (3, 0, 5.0, "adj", 5),
        ],
    )
    _, res = resolve_cycles_ilp(g, scale=1e9)
    assert res.total_cost == pytest.approx(2.0)
    assert res.deleted == ((0, 1),)


def test_dag_has_nothing_to_resolve():
    g = graph(3, [(0, 1, 1.0, "adj", 5), (1, 2, 1.0, "adj", 5)])
    out, res = resolve_cycles_ilp(g)
    assert res.components == () and res.deleted == () and res.total_cost == 0.0
    assert snapshot(out) == snapshot(g)


def test_scope_adj_leaves_nonadj_cycles_unresolved_like_greedy():
    g = graph(
        4,
        [
            (0, 1, 1.0, "adj", 5),
            (1, 2, 1.0, "adj", 5),
            (2, 0, 1.0, "adj", 5),
            (2, 3, 1.0, "adj", 5),
            (3, 0, 0.01, "nonadj", None),
        ],
    )
    _, a = resolve_cycles(g, "adj", scale=1e9)
    _, b = resolve_cycles_ilp(g, "adj", scale=1e9)
    assert b.total_cost == pytest.approx(a.total_cost)
    assert b.unresolved == a.unresolved


def test_arguments_are_checked():
    g = two_triangles()
    with pytest.raises(NotImplementedError):
        resolve_cycles_ilp(g, split_options={0: [object()]})
    with pytest.raises(ValueError):
        resolve_cycles_ilp(g, time_limit_s=0)
    with pytest.raises(ValueError):
        resolve_cycles_with("nope", g)
    assert resolve_cycles_with("greedy", g)[1] == resolve_cycles(g)[1]
    assert resolve_cycles_with("ilp", g)[1].method == "ilp"


def test_no_time_falls_back_to_greedy_and_is_not_proven():
    g = two_triangles()
    _, greedy = resolve_cycles(g, scale=1e9)
    _, res = resolve_cycles_ilp(g, scale=1e9, time_limit_s=1e-9)
    (c,) = res.components
    assert not c.proven and res.proven is False
    assert c.cost <= greedy.total_cost + 1e-9
    assert 0.0 <= c.lower_bound <= c.cost


# ---------------------------------------------------------------------------
# 무작위 그래프 — 전수 탐색과 그리디
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", range(12))
def test_delete_cost_matches_brute_force(seed):
    g = random_cyclic(7, 0.4, 4, seed)
    _, res = resolve_cycles_ilp(g, "all")
    for c in res.components:
        assert c.proven
        assert c.delete_cost == pytest.approx(
            brute_force_delete(g, c.members), abs=1e-9
        )


@pytest.mark.parametrize("seed", range(8))
def test_never_worse_than_greedy_and_acyclic(seed):
    g = random_cyclic(16, 0.2, 12, seed)
    assert cyclic_components(g.nx)
    _, greedy = resolve_cycles(g, "all")
    out, res = resolve_cycles_ilp(g, "all")
    assert [c.members for c in res.components] == [c.members for c in greedy.components]
    for a, b in zip(greedy.components, res.components):
        assert b.cost <= a.cost + 1e-9
        assert b.delete_cost <= a.delete_cost + 1e-9
        assert b.lower_bound <= b.cost + 1e-9
    assert [tuple(c) for c in cyclic_components(out.nx)] == list(res.merge_groups)
    for c in res.components:
        if c.choice == "delete":
            assert nx.is_directed_acyclic_graph(out.nx.subgraph(c.members))
    assert {(e.u, e.v) for e in out.edges if e.deleted} == set(res.deleted)


def test_input_graph_is_not_changed_and_result_is_deterministic():
    g = random_cyclic(16, 0.2, 12, 1)
    before = snapshot(g)
    a_graph, a = resolve_cycles_ilp(g, "all")
    b_graph, b = resolve_cycles_ilp(g, "all")
    assert snapshot(g) == before
    assert a == b and snapshot(a_graph) == snapshot(b_graph)


def test_result_round_trips_through_schema():
    g = schema.load(FIX / "example_01_graph.json")
    out, _ = resolve_cycles_ilp(g, "all")
    again = schema.from_dict(schema.to_dict(out))
    assert snapshot(again) == snapshot(out)
    assert [e.deleted for e in again.edges] == [e.deleted for e in out.edges]


# ---------------------------------------------------------------------------
# 판정 표본 10장 — 순환 해소 → 축약 → 배정
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_judged_sample_is_proven_and_reaches_assignment(image_id):
    g = schema.load(FIX / "v1" / image_id / "graph.json")
    _, greedy = resolve_cycles(g, "all")
    out, res = resolve_cycles_ilp(g, "all")
    assert res.proven and not res.has_unresolved
    # 10장에서 그리디와의 차이는 1e-4 px 아래다 (docs/constants.md 「순환 해소의 정확해」)
    assert res.total_cost <= greedy.total_cost + 1e-9
    assert res.total_cost == pytest.approx(greedy.total_cost, abs=1e-4)
    assert res.lower_bound == pytest.approx(res.total_cost, abs=1e-9)
    assert len(res.deleted) <= len(greedy.deleted)
    contracted = contract_merge_groups(out, res.merge_groups)
    assert is_dag(scope_graph(contracted, "all"))
    # 축약 그래프가 DAG 라 배정이 버리는 간선이 없다 (정수계획 배정까지는 test_run_assign.py)
    sub = scope_graph(contracted, "all")
    assert set(greedy_assign(contracted, "all").dag.edges) == set(sub.edges)

"""순환 해소 (Y4-2 ~ Y4-4) — merge_loss · resolve_cycles · merge_all_sccs · contract_merge_groups 와,
축약한 그래프를 정수계획 배정 더미 (assign_ilp) 에 넘기는 흐름. 손으로 만든 작은 그래프."""

from __future__ import annotations

from pathlib import Path

import networkx as nx
import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.graph import synth
from paper_theater.graph.acyclic import (
    contract_merge_groups,
    merge_all_sccs,
    merge_loss,
)
from paper_theater.graph.acyclic import resolve_cycles
from paper_theater.graph.assign_ilp import assign
from paper_theater.graph.bounds import condensed_levels
from paper_theater.graph.cycles import cyclic_components, scope_graph
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.io import schema

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def graph(n: int, edges) -> RegionGraph:
    """정점 n 개와 (u, v, w, type) 간선."""
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 10, 0.4, 0.6, False))
    for u, v, w, kind in edges:
        g.add_edge(Edge(u, v, w, kind, 5 if kind == "adj" else None))
    return g


def contract_all_sccs(g: RegionGraph) -> RegionGraph:
    """순환 성분을 전부 정점 하나로 병합 (옛 스텁 동작 — 지금은 contract_merge_groups)."""
    return contract_merge_groups(g, cyclic_components(g.nx))


def snapshot(g: RegionGraph):
    return g.vertices, g.edges, g.undecided


def test_dag_comes_back_unchanged_as_new_graph():
    g = graph(4, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "nonadj"), (0, 3, 0.7, "adj")])
    g.add_edge(Edge(3, 2, 0.1, "adj", 2, deleted=True))
    g.add_undecided(Undecided(1, 3, "nonadj"))
    out = contract_all_sccs(g)
    assert out is not g
    assert out.nx is not g.nx
    assert snapshot(out) == snapshot(g)
    assert (out.width, out.height, out.image_id) == (g.width, g.height, g.image_id)


def test_cycle_is_merged_into_one_vertex():
    g = RegionGraph(10, 10, "t")
    g.add_vertex(Vertex(0, 0.2, 10, 0.1, 0.3, False))
    g.add_vertex(Vertex(1, 0.5, 20, 0.4, 0.6, True))
    g.add_vertex(Vertex(2, 0.8, 30, 0.7, 0.9, False))
    g.add_vertex(Vertex(3, 0.95, 5, 0.9, 1.0, False))
    # 0→1 은 adj, 1→2→0 은 비인접 — 비인접까지 넣어야 순환이다
    g.add_edge(Edge(0, 1, 1.0, "adj", 3, confidence=0.9))
    g.add_edge(Edge(1, 2, 0.1, "nonadj"))
    g.add_edge(Edge(2, 0, 0.1, "nonadj"))
    # 성분 → 3 간선 셋이 하나로 합쳐진다
    g.add_edge(Edge(0, 3, 1.0, "adj", 4, confidence=0.5))
    g.add_edge(Edge(1, 3, 2.0, "adj", 6, confidence=1.0))
    g.add_edge(Edge(2, 3, 0.5, "nonadj"))
    before = snapshot(g)

    out = contract_all_sccs(g)
    assert nx.is_directed_acyclic_graph(out.nx)
    assert [v.region_id for v in out.vertices] == [0, 3]

    m = out.vertices[0]
    assert m.area == 60
    assert m.touches_frame is True
    assert (m.depth_min, m.depth_max) == (0.1, 0.9)
    assert m.depth_repr == pytest.approx((0.2 * 10 + 0.5 * 20 + 0.8 * 30) / 60)
    assert out.vertices[1] == g.vertices[3]

    (e,) = out.edges
    assert (e.u, e.v, e.type) == (0, 3, "adj")
    assert e.w == pytest.approx(3.5)
    assert e.boundary_len == 10
    assert e.confidence == pytest.approx((0.5 * 4 + 1.0 * 6) / 10)

    assert snapshot(g) == before


# 0→1→2→0 순환 (2→0 은 비인접)
CYCLE = [(0, 1, 1.0, "adj"), (1, 2, 1.0, "adj"), (2, 0, 1.0, "nonadj")]


def test_merged_confidence_ignores_unmeasured_and_nonadj():
    g = graph(4, CYCLE)
    g.add_edge(Edge(0, 3, 1.0, "adj", 4))  # confidence 없음
    g.add_edge(Edge(1, 3, 1.0, "adj", 6))
    out = contract_all_sccs(g)
    (e,) = out.edges
    assert e.confidence is None
    assert e.boundary_len == 10

    g = graph(4, CYCLE)
    g.add_edge(Edge(0, 3, 1.0, "adj", 4, confidence=0.4))
    g.add_edge(Edge(1, 3, 1.0, "adj", 6))
    (e,) = contract_all_sccs(g).edges
    assert e.confidence == pytest.approx(0.4)

    # 비인접만 합쳐지면 nonadj
    g = graph(4, CYCLE)
    g.add_edge(Edge(0, 3, 0.2, "nonadj"))
    g.add_edge(Edge(1, 3, 0.3, "nonadj"))
    (e,) = contract_all_sccs(g).edges
    assert (e.type, e.boundary_len, e.confidence) == ("nonadj", None, None)
    assert e.w == pytest.approx(0.5)


def test_deleted_edges_and_undecided_pairs_are_moved_or_dropped():
    # 0→1→2→3→0 순환 ((0, 2) · (1, 3) 은 간선 없는 내부 쌍), 4 · 5 · 6 은 바깥
    cycle = [(0, 1, 1.0, "adj"), (1, 2, 1.0, "adj"), (2, 3, 1.0, "adj")]
    g = graph(7, cycle + [(3, 0, 1.0, "adj"), (0, 4, 1.0, "adj")])
    g.add_edge(Edge(0, 2, 0.1, "adj", 5, deleted=True))  # 성분 내부 → 버림
    g.add_edge(Edge(1, 5, 0.1, "adj", 5, deleted=True))  # (0, 5) 로 옮김
    g.add_edge(Edge(2, 5, 0.2, "adj", 5, deleted=True))  # (0, 5) 중복 → 버림
    g.add_edge(Edge(4, 1, 0.1, "adj", 5, deleted=True))  # 살아 있는 0→4 → 버림
    g.add_undecided(Undecided(1, 3, "nonadj"))  # 성분 내부 → 버림
    g.add_undecided(Undecided(2, 4, "nonadj"))  # 살아 있는 0→4 → 버림
    g.add_undecided(Undecided(0, 5, "nonadj"))  # 삭제 간선 (0, 5) → 버림
    g.add_undecided(Undecided(1, 6, "nonadj"))  # (0, 6) 으로 옮김
    g.add_undecided(Undecided(2, 6, "nonadj"))  # (0, 6) 중복 → 버림
    before = snapshot(g)

    out = contract_all_sccs(g)
    assert nx.is_directed_acyclic_graph(out.nx)
    assert [(e.u, e.v, e.deleted) for e in out.edges] == [
        (0, 4, False),
        (0, 5, True),
    ]
    assert next(e for e in out.edges if e.deleted).w == pytest.approx(0.1)
    assert out.undecided == [Undecided(0, 6, "nonadj")]
    assert snapshot(g) == before


def test_assign_matches_longest_path_levels():
    g = graph(5, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (0, 3, 0.7, "nonadj")])
    sheet = assign(g, 3)
    assert sheet == {0: 0, 1: 1, 2: 2, 3: 1, 4: 0}
    for e in g.edges:
        assert sheet[e.u] < sheet[e.v]


def test_assign_errors():
    g = graph(3, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj")])
    with pytest.raises(ValueError):
        assign(g, 0)
    # 3 장 필요해도 K=2 로 해가 나온다 (≤ 계약). 순서 뒤집힘은 없다
    sheet = assign(g, 2)
    assert set(sheet) == {0, 1, 2}
    assert all(0 <= s < 2 for s in sheet.values())
    for e in g.edges:
        assert sheet[e.u] <= sheet[e.v]
    cyc = graph(3, CYCLE)
    with pytest.raises(ValueError):
        assign(cyc, 5)


def test_resolve_then_assign_on_cyclic_graph():
    g = graph(4, [(0, 1, 1.0, "adj"), (1, 2, 1.0, "adj"), (2, 0, 1.0, "adj")])
    g.add_edge(Edge(2, 3, 1.0, "adj", 5))
    out = contract_all_sccs(g)
    sheet = assign(out, 2)
    assert sheet == {0: 0, 3: 1}
    for e in out.edges:
        assert sheet[e.u] < sheet[e.v]


# ---------------------------------------------------------------------------
# merge_loss · resolve_cycles · merge_all_sccs (Y4-2 ~ Y4-4)
# ---------------------------------------------------------------------------


def build(ranges: dict[int, tuple[float, float]], edges: list[Edge]) -> RegionGraph:
    g = RegionGraph(10, 10, "t")
    for rid, (lo, hi) in sorted(ranges.items()):
        g.add_vertex(Vertex(rid, (lo + hi) / 2, 10, lo, hi, False))
    for e in edges:
        g.add_edge(e)
    return g


def triangle(w01: float, boundary: int) -> RegionGraph:
    """0→1→2→0, 깊이 범위 0.2, 간선마다 경계 boundary px. 0→1 만 w 가 다르다."""
    return build(
        {0: (0.4, 0.6), 1: (0.4, 0.6), 2: (0.4, 0.6)},
        [
            Edge(0, 1, w01, "adj", boundary),
            Edge(1, 2, 1.0, "adj", boundary),
            Edge(2, 0, 1.0, "adj", boundary),
        ],
    )


def mixed_component() -> RegionGraph:
    """성분 {0, 1, 2, 3} — adj 3 개 · nonadj 1 개 · 성분 밖 adj 1 개."""
    return build(
        {0: (0.1, 0.3), 1: (0.2, 0.6), 2: (0.5, 0.9), 3: (0.4, 0.7), 4: (0.0, 1.0)},
        [
            Edge(0, 1, 1.0, "adj", 10),
            Edge(1, 2, 1.0, "adj", 20),
            Edge(2, 3, 0.001, "nonadj"),
            Edge(3, 0, 1.0, "adj", 5),
            Edge(3, 4, 1.0, "adj", 7),
        ],
    )


def test_merge_loss_matches_hand_calculation():
    g = mixed_component()
    g.add_undecided(Undecided(0, 2, "adj", 100))  # 미정 쌍은 손실에 넣지 않는다
    # 깊이 범위 0.9 − 0.1 = 0.8, 경계 10 + 20 + 5 = 35 (nonadj · 성분 밖 · 미정 제외)
    assert merge_loss(g, [0, 1, 2, 3], scale=1.0) == pytest.approx(0.8 * 35)
    assert merge_loss(g, [3, 2, 1, 0], scale=0.5) == pytest.approx(0.5 * 0.8 * 35)
    assert merge_loss(g, [0, 1, 2, 3]) == pytest.approx(
        CFG.optimization.merge_loss_scale * 28.0
    )
    # 간선이 안 닿는 정점 하나면 경계 0 → 손실 0
    assert merge_loss(g, [0], scale=1.0) == 0.0
    with pytest.raises(ValueError):
        merge_loss(g, [])
    with pytest.raises(ValueError):
        merge_loss(g, [0, 99])


def test_merge_loss_ignores_deleted_edges():
    g = mixed_component()
    g.add_edge(Edge(0, 2, 0.5, "adj", 50, deleted=True))
    assert merge_loss(g, [0, 1, 2, 3], scale=1.0) == pytest.approx(0.8 * 35)


def test_resolution_records_components_with_undecided_as_reference_only():
    g = mixed_component()
    g.add_undecided(Undecided(0, 2, "adj", 100))
    out, res = resolve_cycles(g)
    assert res.scale == CFG.optimization.merge_loss_scale == 1.0
    (c,) = res.components
    assert c.members == (0, 1, 2, 3)
    assert (c.depth_range, c.boundary_len) == (pytest.approx(0.8), 35)
    assert c.undecided_boundary_len == 100
    assert c.merge_cost == pytest.approx(28.0)
    # 가장 싼 nonadj 2→3 (w 0.001) 하나로 비순환이 된다
    assert c.choice == "delete" and c.deleted == ((2, 3),)
    assert c.delete_cost == pytest.approx(0.001)
    assert nx.is_directed_acyclic_graph(out.nx)


def test_dag_has_no_deleted_edge():
    g = graph(4, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "nonadj"), (0, 3, 0.7, "adj")])
    g.add_edge(Edge(3, 2, 0.1, "adj", 2, deleted=True))
    g.add_undecided(Undecided(1, 3, "nonadj"))
    out, res = resolve_cycles(g)
    assert out is not g and out.nx is not g.nx
    assert snapshot(out) == snapshot(g)
    assert (out.width, out.height, out.image_id) == (g.width, g.height, g.image_id)
    assert res.components == () and res.deleted == () and res.merge_groups == ()
    assert res.total_cost == 0.0 and not res.has_unresolved


def test_delete_is_chosen_when_cheaper():
    g = triangle(0.5, 5)  # 삭제 0.5 · 병합 0.2 × 15 = 3.0
    out, res = resolve_cycles(g)
    (c,) = res.components
    assert c.choice == "delete" and c.members == (0, 1, 2)
    assert c.deleted == ((0, 1),)
    assert c.delete_cost == pytest.approx(0.5) and c.merge_cost == pytest.approx(3.0)
    assert (c.depth_range, c.boundary_len) == (pytest.approx(0.2), 15)
    assert res.deleted == ((0, 1),) and res.merge_groups == ()
    assert res.total_cost == pytest.approx(0.5)
    assert [(e.u, e.v, e.deleted) for e in out.edges] == [
        (0, 1, True),
        (1, 2, False),
        (2, 0, False),
    ]
    assert nx.is_directed_acyclic_graph(out.nx)
    assert not res.has_unresolved


def test_merge_is_chosen_when_cheaper():
    g = triangle(1.0, 1)  # 삭제 1.0 · 병합 0.2 × 3 = 0.6
    out, res = resolve_cycles(g)
    (c,) = res.components
    assert c.choice == "merge" and c.deleted == ()
    assert c.delete_cost == pytest.approx(1.0) and c.merge_cost == pytest.approx(0.6)
    assert res.merge_groups == ((0, 1, 2),) and res.deleted == ()
    assert res.total_cost == pytest.approx(0.6)
    # 간선을 지우지 않고 순환을 남긴다 — 남은 SCC 가 병합 그룹이다
    assert snapshot(out) == snapshot(g)
    assert cyclic_components(out.nx) == [[0, 1, 2]]
    assert not res.has_unresolved  # 의도한 순환은 unresolved 가 아니다
    # 축약하면 DAG 가 된다
    assert nx.is_directed_acyclic_graph(contract_merge_groups(out, res.merge_groups).nx)


def test_scale_argument_flips_the_choice():
    g = triangle(1.0, 1)
    assert resolve_cycles(g)[1].components[0].choice == "merge"
    assert resolve_cycles(g, scale=10.0)[1].components[0].choice == "delete"


def test_tie_goes_to_delete():
    g = triangle(1.0, 1)
    c = resolve_cycles(g)[1].components[0]
    tied_scale = c.delete_cost / (c.merge_cost / resolve_cycles(g)[1].scale)
    _, res = resolve_cycles(g, scale=tied_scale)
    assert res.components[0].merge_cost == pytest.approx(res.components[0].delete_cost)
    assert res.components[0].choice == "delete"


def test_restore_puts_back_harmless_edges():
    # 0→1 은 두 순환 {0,1,2} · {0,1,3} 에 모두 들어 있다. 가장 싼 1→2 를 먼저 지우지만
    # 그다음 0→1 을 지우면 첫 순환도 풀려 1→2 는 도로 넣어도 된다
    g = build(
        {i: (0.4, 0.6) for i in range(4)},
        [
            Edge(1, 2, 1.0, "adj", 5),
            Edge(0, 1, 2.0, "adj", 5),
            Edge(1, 3, 3.0, "adj", 5),
            Edge(2, 0, 10.0, "adj", 5),
            Edge(3, 0, 10.0, "adj", 5),
        ],
    )
    out, res = resolve_cycles(g)
    (c,) = res.components
    assert c.choice == "delete" and c.deleted == ((0, 1),)
    assert c.delete_cost == pytest.approx(2.0)
    assert nx.is_directed_acyclic_graph(out.nx)


def test_ties_are_broken_by_edge_order():
    g = build(
        {i: (0.4, 0.6) for i in range(3)},
        [
            Edge(0, 1, 1.0, "adj", 9),
            Edge(1, 2, 1.0, "adj", 9),
            Edge(2, 0, 1.0, "adj", 9),
        ],
    )
    _, res = resolve_cycles(g)
    assert res.deleted == ((0, 1),)  # w 가 같으면 (u, v) 가 작은 것부터 지운다


def test_scope_all_resolves_nonadj_cycles_example():
    g = schema.load(FIX / "example_01_graph.json")
    out, res = resolve_cycles(g, "all")
    assert [c.members for c in res.components] == [(0, 1, 2), (3, 4, 5)]
    assert res.deleted == ((2, 0), (5, 3))
    assert not res.has_unresolved
    assert nx.is_directed_acyclic_graph(out.nx)
    # {3, 4, 5} 의 병합 손실: 범위 3.4 − 1.6 = 1.8, adj 경계 70 + 95 (nonadj 5→3 제외)
    assert res.components[1].merge_cost == pytest.approx(1.8 * 165)
    assert res.components[1].delete_cost == pytest.approx(0.3)


def test_scope_adj_leaves_nonadj_cycles_flagged_as_unresolved():
    g = schema.load(FIX / "example_01_graph.json")
    out, res = resolve_cycles(g, "adj")
    assert [c.members for c in res.components] == [(0, 1, 2)]
    assert res.deleted == ((2, 0),)
    # nonadj 5→3 은 건드리지 않았다. all 범위에 순환이 남았고 병합 그룹이 아니므로 unresolved
    assert out.nx.has_edge(5, 3)
    assert res.unresolved == ((3, 4, 5),) and res.has_unresolved
    assert res.merge_groups == ()


def test_merged_group_is_not_reported_as_unresolved():
    _, res = resolve_cycles(triangle(1.0, 1), "adj")
    assert res.merge_groups == ((0, 1, 2),) and res.unresolved == ()


def test_unresolved_when_merge_group_sits_inside_a_bigger_all_scc():
    # adj 삼각형 {0,1,2} 는 병합이 싸다. nonadj 2→3→0 이 all 범위에서 성분을 {0,1,2,3} 으로 키운다
    g = build(
        {i: (0.4, 0.6) for i in range(4)},
        [
            Edge(0, 1, 1.0, "adj", 1),
            Edge(1, 2, 1.0, "adj", 1),
            Edge(2, 0, 1.0, "adj", 1),
            Edge(2, 3, 0.1, "nonadj"),
            Edge(3, 0, 0.1, "nonadj"),
        ],
    )
    out, res = resolve_cycles(g, "adj")
    assert res.merge_groups == ((0, 1, 2),)
    assert res.unresolved == ((0, 1, 2, 3),)
    with pytest.raises(ValueError):  # 그룹이 순환을 덮지 못한다
        contract_merge_groups(out, res.merge_groups)


def random_cyclic(n: int, density: float, k: int, seed: int) -> RegionGraph:
    dag = synth.random_dag(n, density, seed)
    cyc, _ = synth.inject_cycles(dag, k, seed)
    rng = np.random.default_rng(seed)
    g = RegionGraph(10, 10, "rand")
    for rid in range(n):
        lo = float(rng.uniform(0.0, 0.5))
        g.add_vertex(Vertex(rid, lo + 0.1, 10, lo, lo + 0.2, False))
    for u, v in sorted(cyc.edges):
        if g.nx.has_edge(v, u):  # 한 쌍에 살아 있는 방향은 하나뿐이다
            continue
        if rng.random() < 0.3:
            g.add_edge(Edge(u, v, float(rng.uniform(0, 0.01)), "nonadj"))
        else:
            g.add_edge(
                Edge(u, v, float(rng.uniform(0, 50)), "adj", int(rng.integers(1, 80)))
            )
    return g


@pytest.mark.parametrize("seed", range(8))
def test_components_that_chose_delete_become_acyclic(seed):
    g = random_cyclic(16, 0.2, 12, seed)
    assert cyclic_components(g.nx)  # 순환이 실제로 있다
    # 병합 비용을 크게 해 삭제만 고르게 하면 그래프 전체가 DAG 가 된다
    out, res = resolve_cycles(g, "all", scale=1e9)
    assert all(c.choice == "delete" for c in res.components)
    assert nx.is_directed_acyclic_graph(out.nx)
    assert res.deleted and not res.has_unresolved
    # 기본 λ 에서는 병합을 고른 성분만 순환으로 남는다
    out, res = resolve_cycles(g, "all")
    assert [tuple(c) for c in cyclic_components(out.nx)] == list(res.merge_groups)
    for c in res.components:
        if c.choice == "delete":
            assert nx.is_directed_acyclic_graph(out.nx.subgraph(c.members))
    assert {(e.u, e.v) for e in out.edges if e.deleted} == set(res.deleted)


def test_input_graph_is_not_changed():
    g = random_cyclic(12, 0.3, 5, 3)
    before = snapshot(g)
    edges = set(g.nx.edges)
    resolve_cycles(g, "all")
    resolve_cycles(g, "adj", scale=0.0)
    assert snapshot(g) == before
    assert set(g.nx.edges) == edges


def test_result_round_trips_through_schema():
    g = schema.load(FIX / "example_01_graph.json")
    out, _ = resolve_cycles(g, "all")
    again = schema.from_dict(schema.to_dict(out))
    assert snapshot(again) == snapshot(out)
    assert [e.deleted for e in again.edges] == [e.deleted for e in out.edges]
    # 병합을 고른 결과 (순환이 남은 그래프) 도 왕복한다
    merged, _ = resolve_cycles(triangle(1.0, 1))
    assert snapshot(schema.from_dict(schema.to_dict(merged))) == snapshot(merged)
    # scc_id_* 는 살아 있는 간선으로 다시 계산된다 — 지운 뒤에는 성분이 사라지고,
    # 병합을 고른 그래프에는 남는다
    assert all(v["scc_id_all"] is None for v in schema.to_dict(out)["vertices"])
    assert all(v["scc_id_all"] == 0 for v in schema.to_dict(merged)["vertices"])


def test_same_input_gives_same_result():
    for seed in range(4):
        g = random_cyclic(16, 0.2, 12, seed)
        a_graph, a = resolve_cycles(g, "all")
        b_graph, b = resolve_cycles(g, "all")
        assert a == b
        assert snapshot(a_graph) == snapshot(b_graph)


def test_merge_all_sccs_snapshot_on_fixtures():
    g = schema.load(FIX / "example_01_graph.json")
    assert merge_all_sccs(g, "adj") == {0: 0, 1: 0, 2: 0, 3: 1, 4: 2, 5: 3, 6: 1}
    assert merge_all_sccs(g, "all") == {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1}

    toy = graph_from_labels(
        np.load(FIX / "toy_labels.npy"), np.load(FIX / "toy_depth.npy"), image_id="toy"
    )
    assert merge_all_sccs(toy, "adj") == {0: 3, 1: 2, 2: 0, 3: 0, 4: 0, 5: 0, 6: 1}
    assert merge_all_sccs(toy, "all") == {0: 4, 1: 3, 2: 2, 3: 0, 4: 0, 5: 0, 6: 1}


def test_merge_all_sccs_wraps_condensed_levels():
    g = random_cyclic(14, 0.25, 6, 1)
    for scope in ("adj", "all"):
        assert merge_all_sccs(g, scope) == condensed_levels(scope_graph(g, scope))


def test_contract_then_assign_on_resolved_graph():
    # 병합을 고른 결과는 순환이 남아 assign 이 거부한다. 축약해서 넘긴다
    out, res = resolve_cycles(triangle(1.0, 1))
    with pytest.raises(ValueError):
        assign(out, 3)
    assert assign(contract_merge_groups(out, res.merge_groups), 3) == {0: 0}


def test_contract_rejects_overlapping_or_unknown_groups():
    g = graph(3, CYCLE)
    with pytest.raises(ValueError):
        contract_merge_groups(g, [[0, 1], [1, 2]])
    with pytest.raises(ValueError):
        contract_merge_groups(g, [[0, 7]])


def test_nonadj_only_cycle_is_forced_to_delete():
    # 경계 합 0 → 병합 손실 0. 규칙이 없으면 병합이 이긴다 (삭제 비용 0.3 > 0)
    g = build(
        {i: (0.4, 0.6) for i in range(3)},
        [
            Edge(0, 1, 0.1, "nonadj"),
            Edge(1, 2, 0.2, "nonadj"),
            Edge(2, 0, 0.3, "nonadj"),
        ],
    )
    out, res = resolve_cycles(g)
    (c,) = res.components
    assert c.boundary_len == 0 and c.merge_cost == 0.0
    assert c.choice == "delete" and c.forced_delete
    assert c.deleted == ((0, 1),) and c.delete_cost == pytest.approx(0.1)
    assert res.merge_groups == () and not res.has_unresolved
    assert nx.is_directed_acyclic_graph(out.nx)


def test_mixed_adj_nonadj_cycle_is_not_forced():
    # 경계 합 1 > 0 → 보통 규칙. 병합 0.2 × 1 = 0.2 < 삭제 1.0 이라 병합을 고른다
    g = build(
        {i: (0.4, 0.6) for i in range(3)},
        [
            Edge(0, 1, 1.0, "adj", 1),
            Edge(1, 2, 1.0, "nonadj"),
            Edge(2, 0, 1.0, "nonadj"),
        ],
    )
    _, res = resolve_cycles(g)
    (c,) = res.components
    assert c.boundary_len == 1 and not c.forced_delete
    assert c.choice == "merge" and res.merge_groups == ((0, 1, 2),)
    # 삭제가 싸면 삭제 (강제는 아니다)
    _, res = resolve_cycles(g, scale=1000.0)
    assert res.components[0].choice == "delete" and not res.components[0].forced_delete


def test_forced_delete_is_false_for_ordinary_components():
    assert not resolve_cycles(triangle(0.5, 5))[1].components[0].forced_delete
    assert not resolve_cycles(triangle(1.0, 1))[1].components[0].forced_delete

"""순환 해소 · 정수계획 배정 인터페이스 스텁 (C-2) — 손으로 만든 작은 그래프."""

from __future__ import annotations

import networkx as nx
import pytest

from paper_theater.graph.acyclic import resolve_cycles
from paper_theater.graph.assign_ilp import assign
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex


def graph(n: int, edges) -> RegionGraph:
    """정점 n 개와 (u, v, w, type) 간선."""
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 10, 0.4, 0.6, False))
    for u, v, w, kind in edges:
        g.add_edge(Edge(u, v, w, kind, 5 if kind == "adj" else None))
    return g


def snapshot(g: RegionGraph):
    return g.vertices, g.edges, g.undecided


def test_dag_comes_back_unchanged_as_new_graph():
    g = graph(4, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "nonadj"), (0, 3, 0.7, "adj")])
    g.add_edge(Edge(3, 2, 0.1, "adj", 2, deleted=True))
    g.add_undecided(Undecided(1, 3, "nonadj"))
    out = resolve_cycles(g)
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

    out = resolve_cycles(g)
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
    out = resolve_cycles(g)
    (e,) = out.edges
    assert e.confidence is None
    assert e.boundary_len == 10

    g = graph(4, CYCLE)
    g.add_edge(Edge(0, 3, 1.0, "adj", 4, confidence=0.4))
    g.add_edge(Edge(1, 3, 1.0, "adj", 6))
    (e,) = resolve_cycles(g).edges
    assert e.confidence == pytest.approx(0.4)

    # 비인접만 합쳐지면 nonadj
    g = graph(4, CYCLE)
    g.add_edge(Edge(0, 3, 0.2, "nonadj"))
    g.add_edge(Edge(1, 3, 0.3, "nonadj"))
    (e,) = resolve_cycles(g).edges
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

    out = resolve_cycles(g)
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
    with pytest.raises(ValueError):
        assign(g, 2)  # 3 장 필요
    cyc = graph(3, CYCLE)
    with pytest.raises(ValueError):
        assign(cyc, 5)


def test_resolve_then_assign_on_cyclic_graph():
    g = graph(4, [(0, 1, 1.0, "adj"), (1, 2, 1.0, "adj"), (2, 0, 1.0, "adj")])
    g.add_edge(Edge(2, 3, 1.0, "adj", 5))
    out = resolve_cycles(g)
    sheet = assign(out, 2)
    assert sheet == {0: 0, 3: 1}
    for e in out.edges:
        assert sheet[e.u] < sheet[e.v]

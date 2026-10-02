"""간이 그리디 배정 (Y2-8) — 손으로 만든 작은 그래프와 toy 장면."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph.assign_greedy import greedy_assign, timed_greedy_assign
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.pixel.merge import merge_regions

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def graph(n: int, edges) -> RegionGraph:
    """정점 n 개와 (u, v, w, type) 간선."""
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 10, 0.4, 0.6, False))
    for u, v, w, kind in edges:
        g.add_edge(Edge(u, v, w, kind, 5 if kind == "adj" else None))
    return g


@pytest.fixture(scope="module")
def toy_maps():
    return np.load(FIX / "toy_labels.npy"), np.load(FIX / "toy_depth.npy")


def test_dag_is_layered_by_longest_path():
    g = graph(4, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (0, 3, 0.7, "adj")])
    res = greedy_assign(g)
    assert res.sheet == {0: 0, 1: 1, 2: 2, 3: 1}
    assert res.n_sheets == 3
    assert res.dropped == res.violated == ()
    assert res.violated_w == 0.0


def test_cycle_drops_lowest_w_edge():
    g = graph(3, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (2, 0, 0.3, "adj")])
    res = greedy_assign(g)
    assert res.dropped == ((2, 0),)
    assert res.violated == ((2, 0),)
    assert res.violated_w == pytest.approx(0.3)
    assert res.sheet == {0: 0, 1: 1, 2: 2}


def test_scope_adj_ignores_nonadj_edges():
    # 비인접 간선 2→0 이 있어야 순환이 된다
    g = graph(3, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (2, 0, 0.0, "nonadj")])
    assert greedy_assign(g, "adj").dropped == ()
    assert greedy_assign(g, "all").dropped == ((2, 0),)


def test_k_max_folds_back_sheets():
    g = graph(3, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj")])
    res = greedy_assign(g, k_max=2)
    assert res.sheet == {0: 0, 1: 1, 2: 1}
    assert res.n_sheets == 2
    assert res.dropped == ()
    assert res.violated == ((1, 2),)
    with pytest.raises(ValueError):
        greedy_assign(g, k_max=0)


def test_toy_breaks_intended_cycle_once(toy_maps):
    labels, depth = toy_maps
    g = graph_from_labels(labels, depth, image_id="toy")
    for scope in ("adj", "all"):
        res = greedy_assign(g, scope)
        # 의도한 순환 3→5→4→3 에서 w 가 가장 작은 5→4 하나만 버린다
        assert res.dropped == ((5, 4),)
        assert res.violated == ((5, 4),)
        # 버린 간선 말고는 전부 지킨다
        for e in g.edges:
            if scope == "all" or e.type == "adj":
                assert (e.u, e.v) == (5, 4) or res.sheet[e.u] < res.sheet[e.v]


def test_toy_after_merge_has_no_violation(toy_maps):
    labels, depth = toy_maps
    g = graph_from_labels(merge_regions(labels, depth, 0.5).labels, depth, image_id="toy")
    res, t = timed_greedy_assign(g, "adj")
    assert res.violated == ()
    assert res.n_sheets == 2
    assert t >= 0.0


def test_dag_is_exposed_without_dropped_edges():
    """자유도는 그리디 DAG 위에서 계산한다 (docs/gates.md, 자유도 A)."""
    import networkx as nx

    from paper_theater.graph.bounds import freedom, min_sheets

    g = graph(3, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (2, 0, 0.3, "adj")])
    res = greedy_assign(g)
    assert set(res.dag.edges) == {(0, 1), (1, 2)}
    assert nx.is_directed_acyclic_graph(res.dag)
    assert min_sheets(res.dag) == res.n_sheets
    assert freedom(res.dag, 3) == {0: 1, 1: 1, 2: 1}

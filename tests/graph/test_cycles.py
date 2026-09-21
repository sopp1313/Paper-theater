from __future__ import annotations

import networkx as nx
import pytest

from paper_theater.graph.cycles import (
    cyclic_components,
    is_dag,
    strongly_connected_components,
    topological_order,
)
from paper_theater.graph.synth import inject_cycles, random_dag

CASES = [
    (n, d, s)
    for n in (0, 1, 2, 10, 40)
    for d in (0.0, 0.1, 0.5, 1.0)
    for s in (0, 1, 7)
]


def digraph(n: int, edges: list[tuple[int, int]]) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from(edges)
    return g


@pytest.mark.parametrize("n,density,seed", CASES)
def test_random_dag_is_dag_with_trivial_sccs(n, density, seed):
    g = random_dag(n, density, seed)
    assert g.number_of_nodes() == n
    assert is_dag(g)
    assert all(len(c) == 1 for c in strongly_connected_components(g))
    assert cyclic_components(g) == []


def test_random_dag_density_extremes():
    assert random_dag(6, 0.0).number_of_edges() == 0
    assert random_dag(6, 1.0).number_of_edges() == 15


@pytest.mark.parametrize("n,density,seed", [(12, 0.3, 0), (30, 0.2, 5), (30, 0.5, 9)])
@pytest.mark.parametrize("k", [1, 3, 8])
def test_injected_edges_close_cycles(n, density, seed, k):
    g, added = inject_cycles(random_dag(n, density, seed), k, seed)
    assert len(added) == k
    comp_of = {v: i for i, c in enumerate(strongly_connected_components(g)) for v in c}
    for u, v in added:
        assert g.has_edge(u, v)
        assert comp_of[u] == comp_of[v]
    assert not is_dag(g)


def test_inject_does_not_mutate_and_caps_at_available():
    dag = random_dag(6, 1.0)
    before = sorted(dag.edges)
    g, added = inject_cycles(dag, 1000)
    assert sorted(dag.edges) == before
    assert len(added) == 15  # 완전 DAG 는 모든 쌍이 도달 가능
    assert g.number_of_edges() == 30
    _, none = inject_cycles(random_dag(5, 0.0), 3)
    assert none == []


def test_inject_negative_k():
    with pytest.raises(ValueError):
        inject_cycles(random_dag(3, 1.0), -1)


def test_same_seed_same_result():
    a = inject_cycles(random_dag(25, 0.3, 4), 5, 11)
    b = inject_cycles(random_dag(25, 0.3, 4), 5, 11)
    assert list(a[0].edges) == list(b[0].edges)
    assert a[1] == b[1]
    assert strongly_connected_components(a[0]) == strongly_connected_components(b[0])
    assert topological_order(random_dag(25, 0.3, 4)) == topological_order(
        random_dag(25, 0.3, 4)
    )


def test_three_cycle():
    g = digraph(3, [(0, 1), (1, 2), (2, 0)])
    assert strongly_connected_components(g) == [[0, 1, 2]]
    assert cyclic_components(g) == [[0, 1, 2]]


def test_two_disjoint_cycles():
    g = digraph(7, [(3, 4), (4, 3), (0, 1), (1, 2), (2, 0), (2, 5), (5, 6)])
    assert strongly_connected_components(g) == [[0, 1, 2], [3, 4], [5], [6]]
    assert cyclic_components(g) == [[0, 1, 2], [3, 4]]


@pytest.mark.parametrize("n,density,seed", [(10, 0.3, 0), (40, 0.1, 3), (40, 0.6, 8)])
def test_topological_order_respects_edges(n, density, seed):
    g = random_dag(n, density, seed)
    order = topological_order(g)
    assert sorted(order) == list(range(n))
    pos = {v: i for i, v in enumerate(order)}
    assert all(pos[u] < pos[v] for u, v in g.edges)


def test_topological_order_breaks_ties_by_node_id():
    assert topological_order(digraph(4, [(3, 0)])) == [1, 2, 3, 0]


def test_topological_order_rejects_cycle():
    with pytest.raises(ValueError):
        topological_order(digraph(3, [(0, 1), (1, 2), (2, 0)]))
    with pytest.raises(ValueError):
        topological_order(inject_cycles(random_dag(10, 0.5), 2)[0])


def test_empty_graph():
    g = nx.DiGraph()
    assert is_dag(g)
    assert strongly_connected_components(g) == []
    assert cyclic_components(g) == []
    assert topological_order(g) == []


def test_single_node():
    g = digraph(1, [])
    assert is_dag(g)
    assert strongly_connected_components(g) == [[0]]
    assert cyclic_components(g) == []
    assert topological_order(g) == [0]


def test_self_loop():
    g = digraph(2, [(0, 0)])
    assert not is_dag(g)
    assert strongly_connected_components(g) == [[0], [1]]
    assert cyclic_components(g) == [[0]]
    with pytest.raises(ValueError):
        topological_order(g)


def test_deep_graph_does_not_recurse():
    n = 20_000
    chain = digraph(n, [(i, i + 1) for i in range(n - 1)])
    assert topological_order(chain) == list(range(n))
    ring = digraph(n, [(i, (i + 1) % n) for i in range(n)])
    assert strongly_connected_components(ring) == [list(range(n))]

from __future__ import annotations

import networkx as nx
import pytest

from paper_theater.graph.bounds import (
    condensed_freedom,
    condensed_levels,
    condensed_min_sheets,
    earliest_levels,
    freedom,
    freedom_curve,
    latest_levels,
    longest_path_length,
    min_sheets,
)
from paper_theater.graph.synth import inject_cycles, random_dag


def chain(n: int) -> nx.DiGraph:
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    g.add_edges_from((i, i + 1) for i in range(n - 1))
    return g


def dags():
    for seed in range(30):
        for n, d in ((1, 0.5), (5, 0.3), (12, 0.2), (12, 0.6), (30, 0.1)):
            yield random_dag(n, d, seed)


def brute_longest(g: nx.DiGraph) -> int:
    best = 0
    for s in g:
        for t in g:
            if s == t:
                continue
            for p in nx.all_simple_paths(g, s, t):
                best = max(best, len(p) - 1)
    return best


# --- 해석적으로 아는 구조 ---


@pytest.mark.parametrize("n", [1, 2, 5, 50])
def test_chain(n):
    g = chain(n)
    assert longest_path_length(g) == n - 1
    assert min_sheets(g) == n


@pytest.mark.parametrize("n", [1, 4, 9])
def test_no_edges(n):
    g = nx.DiGraph()
    g.add_nodes_from(range(n))
    assert min_sheets(g) == 1
    assert longest_path_length(g) == 0


@pytest.mark.parametrize("n", [1, 2, 5, 8])
def test_complete_dag(n):
    g = nx.DiGraph((i, j) for i in range(n) for j in range(i + 1, n))
    g.add_nodes_from(range(n))
    assert min_sheets(g) == n


def test_empty_graph():
    g = nx.DiGraph()
    assert longest_path_length(g) == 0
    assert min_sheets(g) == 0
    assert earliest_levels(g) == {}
    assert latest_levels(g, 0) == {}
    assert freedom(g, 0) == {}
    with pytest.raises(ValueError):
        latest_levels(g, -1)


# --- brute force 대조 ---


@pytest.mark.parametrize("seed", range(100))
def test_longest_path_matches_brute_force(seed):
    n = 2 + seed % 7
    g = random_dag(n, (seed % 5 + 1) / 6, seed)
    assert g.number_of_nodes() <= 8
    assert longest_path_length(g) == brute_longest(g)


# --- off-by-one ---


def test_three_chain_needs_exactly_three_sheets():
    assert min_sheets(chain(3)) == 3


def test_min_sheets_is_longest_plus_one():
    for g in dags():
        assert min_sheets(g) == longest_path_length(g) + 1


# --- 불변식 ---


def test_earliest_increases_along_edges():
    for g in dags():
        e = earliest_levels(g)
        assert all(e[u] < e[v] for u, v in g.edges)


def test_latest_increases_along_edges():
    for g in dags():
        lat = latest_levels(g, min_sheets(g) + 2)
        assert all(lat[u] < lat[v] for u, v in g.edges)


def test_earliest_not_after_latest():
    for g in dags():
        m = min_sheets(g)
        for k in (m, m + 1, m + 5):
            e, lat = earliest_levels(g), latest_levels(g, k)
            assert all(e[v] <= lat[v] for v in g)


def test_latest_rejects_too_few_sheets():
    for g in dags():
        with pytest.raises(ValueError):
            latest_levels(g, min_sheets(g) - 1)


def test_levels_stay_inside_sheet_range():
    for g in dags():
        k = min_sheets(g) + 3
        assert all(0 <= x <= k - 1 for x in earliest_levels(g).values())
        assert all(0 <= x <= k - 1 for x in latest_levels(g, k).values())


def test_freedom_at_least_one():
    for g in dags():
        m = min_sheets(g)
        for k in (m, m + 1, m + 4):
            assert all(f >= 1 for f in freedom(g, k).values())


def test_freedom_never_shrinks_with_more_sheets():
    for g in dags():
        m = min_sheets(g)
        prev = freedom(g, m)
        for k in range(m + 1, m + 5):
            cur = freedom(g, k)
            assert all(cur[v] >= prev[v] for v in g)
            prev = cur


def test_known_values():
    g = nx.DiGraph([(0, 1), (1, 2)])
    g.add_node(3)
    assert earliest_levels(g) == {0: 0, 1: 1, 2: 2, 3: 0}
    assert latest_levels(g, 4) == {0: 1, 1: 2, 2: 3, 3: 3}
    assert freedom(g, 4) == {0: 2, 1: 2, 2: 2, 3: 4}


# --- 기타 ---


def cyclic():
    g, _ = inject_cycles(random_dag(10, 0.4, 1), 2, 1)
    return [g, nx.DiGraph([(0, 1), (1, 0)]), nx.DiGraph([(0, 0)])]


def test_cyclic_graph_rejected_everywhere():
    for g in cyclic():
        for call in (
            earliest_levels,
            longest_path_length,
            min_sheets,
            lambda x: latest_levels(x, 99),
            lambda x: freedom(x, 99),
        ):
            with pytest.raises(ValueError):
                call(g)


def test_disconnected_graph():
    g = nx.DiGraph([(0, 1), (1, 2), (5, 6)])
    g.add_nodes_from([3, 4])
    assert min_sheets(g) == 3
    assert earliest_levels(g) == {0: 0, 1: 1, 2: 2, 3: 0, 4: 0, 5: 0, 6: 1}
    assert all(f >= 1 for f in freedom(g, 3).values())
    assert freedom(g, 3)[3] == 3


def test_deterministic_output():
    for g in dags():
        k = min_sheets(g) + 1
        for fn in (
            earliest_levels,
            lambda x: latest_levels(x, k),
            lambda x: freedom(x, k),
        ):
            a, b = fn(g), fn(g.copy())
            assert a == b
            assert list(a) == list(b) == sorted(a)


def test_deep_chain_does_not_recurse():
    g = chain(20_000)
    assert min_sheets(g) == 20_000
    assert freedom(g, 20_000)[0] == 1


# ---------------------------------------------------------------------------
# SCC 축약 후 수준 (g3_supports.compute_layers 가 쓴다)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("n,density,seed", [(0, 0.0, 0), (1, 0.0, 0), (12, 0.3, 1), (30, 0.2, 7)])
def test_condensed_levels_equal_earliest_levels_on_dag(n, density, seed):
    g = random_dag(n, density, seed)
    assert condensed_levels(g) == earliest_levels(g)
    assert condensed_min_sheets(g) == min_sheets(g)


def test_condensed_levels_put_a_cycle_on_one_level():
    # 0 → {1, 2, 3 순환} → 4
    g = nx.DiGraph([(0, 1), (1, 2), (2, 3), (3, 1), (3, 4)])
    assert condensed_levels(g) == {0: 0, 1: 1, 2: 1, 3: 1, 4: 2}
    assert condensed_min_sheets(g) == 3


def test_condensed_levels_keep_isolated_vertices_at_zero():
    g = nx.DiGraph([(0, 1), (1, 0)])
    g.add_node(5)
    assert condensed_levels(g) == {0: 0, 1: 0, 5: 0}
    assert condensed_min_sheets(g) == 1


def test_condensed_levels_on_injected_cycles_never_raise():
    g, _ = inject_cycles(random_dag(20, 0.3, 3), 4, 3)
    levels = condensed_levels(g)
    assert sorted(levels) == list(range(20))
    assert condensed_min_sheets(g) == max(levels.values()) + 1


def test_condensed_freedom_equals_freedom_on_dags():
    for g in dags():
        k = min_sheets(g) + 2
        assert condensed_freedom(g, k) == freedom(g, k)


def test_condensed_freedom_shares_value_inside_a_cycle():
    g = chain(4)
    g.add_edge(2, 1)  # 1-2 순환
    f = condensed_freedom(g, 4)
    assert f[1] == f[2]
    assert f == {0: 2, 1: 2, 2: 2, 3: 2}
    with pytest.raises(ValueError):
        freedom(g, 4)


def test_freedom_curve_runs_from_min_sheets_to_k_max():
    g = chain(3)
    rows = freedom_curve(g, 5)
    assert [r["k"] for r in rows] == [3, 4, 5]
    assert rows[0] == {"k": 3, "mean_freedom": 1.0, "n_fixed": 3}
    assert rows[-1]["mean_freedom"] == 3.0 and rows[-1]["n_fixed"] == 0


def test_freedom_curve_is_empty_when_k_max_too_small_or_graph_empty():
    assert freedom_curve(chain(5), 3) == []
    assert freedom_curve(nx.DiGraph(), 5) == []


def test_freedom_curve_condensed_accepts_cycles():
    g = chain(3)
    g.add_edge(2, 0)
    rows = freedom_curve(g, 3, condensed=True)
    assert [r["k"] for r in rows] == [1, 2, 3]
    with pytest.raises(ValueError):
        freedom_curve(g, 3)

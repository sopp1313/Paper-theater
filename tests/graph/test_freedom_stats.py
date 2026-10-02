"""graph/freedom_stats.py — Y3-1 자유도 (docs/gates.md)."""

from __future__ import annotations

import pytest

from paper_theater.graph import freedom_stats as fs
from paper_theater.graph.structures import Edge, RegionGraph, Vertex


def graph(n: int, edges) -> RegionGraph:
    """정점 n 개와 (u, v, w, type) 간선."""
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 10, 0.4, 0.6, False))
    for u, v, w, kind in edges:
        g.add_edge(Edge(u, v, w, kind, 5 if kind == "adj" else None))
    return g


def test_criteria_are_the_ones_in_gates_md():
    assert fs.FREEDOM_MIN_PCT == 20.0
    assert fs.JUDGED_METHOD == "A_adj"


def test_judged_uses_adj_greedy_dag_at_min_sheets():
    """0→1→2 사슬 옆에 3 이 0→3 으로만 매달려 있다. K=3 이면 3 만 두 시트를 고른다."""
    g = graph(4, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (0, 3, 0.7, "adj")])
    rows, curve = fs.freedom_rows(g, k_max=5)
    a = next(r for r in rows if r["method"] == "A_adj")
    assert (a["k_min"], a["n_vertices"], a["n_free"]) == (3, 4, 1)
    assert a["pct_free"] == pytest.approx(25.0)
    assert [c["k"] for c in curve if c["method"] == "A_adj"] == [3, 4, 5]


def test_nonadjacent_edges_only_reach_the_reference():
    """비인접 간선은 판정(A, adj)에 안 들어가고 참고(B, all)에만 들어간다."""
    g = graph(3, [(0, 1, 0.9, "adj"), (1, 2, 0.1, "nonadj")])
    rows, _ = fs.freedom_rows(g, k_max=5)
    by = {r["method"]: r for r in rows}
    assert by["A_adj"]["k_min"] == 2
    assert by["B_all"]["k_min"] == 3


def test_cycles_are_handled_by_both_methods():
    """adj 순환: A 는 그리디가 끊고, B 는 축약한다. 둘 다 예외 없이 값을 낸다."""
    g = graph(3, [(0, 1, 0.9, "adj"), (1, 2, 0.8, "adj"), (2, 0, 0.1, "adj")])
    rows, _ = fs.freedom_rows(g, k_max=5)
    by = {r["method"]: r for r in rows}
    assert by["A_adj"]["k_min"] == 3
    assert by["B_all"]["k_min"] == 1


def test_summary_pools_vertices_and_passes_at_20pct():
    rows = [
        {"method": "A_adj", "n_vertices": 4, "n_free": 1},
        {"method": "A_adj", "n_vertices": 6, "n_free": 1},
        {"method": "B_all", "n_vertices": 10, "n_free": 9},
    ]
    s = fs.freedom_summary(rows)
    assert s["pct_free"] == pytest.approx(20.0)
    assert s["passed"] is True
    assert fs.freedom_summary(rows, "B_all")["passed"] is None


def test_rows_by_tau_cover_raw_and_005_and_all_must_pass():
    from pathlib import Path

    import numpy as np

    from paper_theater.graph.supports import tau_graphs

    fix =Path(__file__).resolve().parents[1] / "fixtures"
    labels, depth = np.load(fix / "toy_labels.npy"), np.load(fix / "toy_depth.npy")
    rows, curve = fs.freedom_rows_by_tau(tau_graphs(labels, depth, image_id="toy"))
    assert {(r["tau"], r["method"]) for r in rows} == {
        (t, m) for t in fs.FREEDOM_TAUS for m in fs.METHODS
    }
    assert {c["tau"] for c in curve} <= set(fs.FREEDOM_TAUS)
    ok, bad = {"passed": True}, {"passed": False}
    assert fs.freedom_verdict({"raw": ok, "0.05": ok}) is True
    assert fs.freedom_verdict({"raw": ok, "0.05": bad}) is False

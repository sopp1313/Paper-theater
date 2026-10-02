"""Y3-8 최적성 갭 (docs/metrics.md). C* 는 작은 그래프 전수 탐색으로 구한다."""

from __future__ import annotations

from itertools import product

import pytest

from paper_theater.graph.assign_greedy import greedy_assign
from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.metrics.optimality_gap import (
    ExactSolveResult,
    aggregate_gap,
    optimality_gap,
)


def graph(n: int, edges) -> RegionGraph:
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 10, 0.4, 0.6, False))
    for u, v, w in edges:
        g.add_edge(Edge(u, v, w, "adj", 5))
    return g


def brute_force(g: RegionGraph, k_max: int) -> float:
    """시트 번호 0..k_max-1 의 모든 배정 중 위반 w 합의 최솟값. 정점 5개 이하용."""
    ids = [v.region_id for v in g.vertices]
    ws = [(e.u, e.v, e.w) for e in g.edges]
    best = float("inf")
    for combo in product(range(k_max), repeat=len(ids)):
        s = dict(zip(ids, combo, strict=True))
        best = min(best, sum(w for u, v, w in ws if s[u] >= s[v]))
    return best


def test_greedy_suboptimal_under_fold():
    """k_max=2 에서 그리디가 뒤를 접어 w=0.9 를 어기지만, 최적은 w=0.3 만 어긴다."""
    g = graph(3, [(0, 1, 0.3), (1, 2, 0.9), (0, 2, 0.9)])
    c_g = greedy_assign(g, "adj", k_max=2).violated_w
    c_star = brute_force(g, 2)
    assert (c_g, c_star) == (pytest.approx(0.9), pytest.approx(0.3))

    r = optimality_gap(c_g, ExactSolveResult(c_star, c_star, True))
    assert r.main_b == pytest.approx((0.9 - 0.3) / 0.9)
    assert r.ref_a == pytest.approx((0.9 - 0.3) / 0.3)
    assert r.ref_status == "ok"


def test_greedy_optimal_on_cycle():
    g = graph(3, [(0, 1, 0.9), (1, 2, 0.8), (2, 0, 0.3)])
    c_g = greedy_assign(g, "adj").violated_w
    c_star = brute_force(g, 3)
    r = optimality_gap(c_g, ExactSolveResult(c_star, c_star, True))
    assert (r.main_b, r.ref_a) == (pytest.approx(0.0), pytest.approx(0.0))


def test_unproven_gives_b_only():
    r = optimality_gap(1.0, ExactSolveResult(cost=0.8, lower_bound=0.5, proven=False))
    assert r.main_b == pytest.approx(0.5)  # (1 − 0.5) / 1, 하한을 쓴다
    assert (r.ref_a, r.ref_status, r.c_star) == (None, "unproven", None)


def test_zero_optimum_positive_greedy():
    r = optimality_gap(2.0, ExactSolveResult(0.0, 0.0, True))
    assert r.main_b == pytest.approx(1.0)
    assert (r.ref_a, r.ref_status) == (None, "zero_optimum")


def test_greedy_zero():
    r = optimality_gap(0.0, ExactSolveResult(0.0, 0.0, True))
    assert (r.main_b, r.ref_a, r.ref_status, r.greedy_zero) == (0.0, 0.0, "ok", True)


def test_lower_bound_above_greedy_is_an_error():
    """scope · k_max 가 다른 풀이를 비교했다는 뜻이다."""
    with pytest.raises(ValueError, match="scope"):
        optimality_gap(1.0, ExactSolveResult(2.0, 2.0, True))


def test_exact_result_validation():
    with pytest.raises(ValueError):
        ExactSolveResult(cost=1.0, lower_bound=2.0, proven=False)  # LB > cost
    with pytest.raises(ValueError):
        ExactSolveResult(cost=1.0, lower_bound=0.5, proven=True)  # 증명인데 차이
    with pytest.raises(ValueError):
        ExactSolveResult(cost=1.0, lower_bound=float("nan"), proven=False)
    ExactSolveResult(
        cost=float("inf"), lower_bound=3.0, proven=False
    )  # 해 없음, 하한만


def test_aggregate_pooled_median_max():
    rs = [
        optimality_gap(0.9, ExactSolveResult(0.3, 0.3, True)),  # B 2/3, A 2
        optimality_gap(1.0, ExactSolveResult(0.8, 0.5, False)),  # B 0.5, A 없음
        optimality_gap(2.0, ExactSolveResult(0.0, 0.0, True)),  # B 1, A 정의 불가
        optimality_gap(0.0, ExactSolveResult(0.0, 0.0, True)),  # B 0, A 0
    ]
    s = aggregate_gap(rs)
    assert s.main_b == pytest.approx((3.9 - 0.8) / 3.9)  # 합산
    assert s.ref_a == pytest.approx((0.9 - 0.3) / 0.3)  # ok 인 것만: (0.9+0) − (0.3+0)
    assert s.b_median == pytest.approx((0.5 + 2 / 3) / 2)
    assert s.b_max == pytest.approx(1.0)
    assert (s.a_median, s.a_max) == (pytest.approx(1.0), pytest.approx(2.0))
    assert (s.n_images, s.n_unproven, s.n_zero_optimum, s.n_greedy_zero) == (4, 1, 1, 1)


def test_aggregate_empty():
    s = aggregate_gap([])
    assert (s.main_b, s.ref_a, s.b_median, s.b_max) == (None, None, None, None)

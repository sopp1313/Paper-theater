"""Ishikawa 구성 (L6-5, #105) — 전수 탐색과 같은 최소 비용을 내는지만 단언한다.

정점 5~6개, 시트 3~4개면 전수 탐색이 많아야 4^6 = 4096 가지라 정답을 직접 구할 수 있다.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from paper_theater.graph.ishikawa import IshikawaResult, solve_ishikawa, total_cost


def brute_force(unary, order, penalty=None, max_gap=None):
    """모든 배정을 훑어 순서·간격 제약을 지키는 것 중 최소 비용. (비용, 그 비용의 배정 수)."""
    ids = sorted(unary)
    k = len(next(iter(unary.values())))
    best, count = None, 0
    for choice in itertools.product(range(k), repeat=len(ids)):
        sheet = dict(zip(ids, choice, strict=True))
        if any(sheet[u] > sheet[v] for u, v in order):
            continue
        if any(sheet[v] - sheet[u] > g for (u, v), g in (max_gap or {}).items()):
            continue
        cost = total_cost(unary, sheet, penalty)
        if best is None or cost < best - 1e-9:
            best, count = cost, 1
        elif abs(cost - best) <= 1e-9:
            count += 1
    return best, count


def _random_case(rng, num_regions, num_sheets, *, negative=False, with_penalty=True):
    ids = list(range(num_regions))
    unary = {v: rng.integers(0, 10, num_sheets).astype(float).tolist() for v in ids}
    if negative:
        unary = {v: (np.asarray(c) - 6.0).tolist() for v, c in unary.items()}
    order = []
    for u, v in itertools.combinations(ids, 2):
        if rng.random() < 0.4:
            order.append((u, v) if rng.random() < 0.7 else (v, u))
    penalty = {}
    if with_penalty:
        for pair in order:
            if rng.random() < 0.6:
                penalty[pair] = float(rng.integers(0, 8))
    gaps = {pair: int(rng.integers(0, 3)) for pair in order if rng.random() < 0.5}
    return unary, order, penalty, gaps


def _check_order(sheet, order, gaps=None):
    assert all(sheet[u] <= sheet[v] for u, v in order)
    assert all(sheet[v] - sheet[u] <= g for (u, v), g in (gaps or {}).items())


@pytest.mark.parametrize("seed", range(30))
def test_matches_brute_force_on_random_small_graphs(seed):
    rng = np.random.default_rng(seed)
    unary, order, penalty, gaps = _random_case(
        rng, int(rng.integers(5, 7)), int(rng.integers(3, 5)), negative=bool(seed % 3 == 0)
    )
    got = solve_ishikawa(unary, order, same_sheet_penalty=penalty, max_gap=gaps)
    best, _ = brute_force(unary, order, penalty, gaps)
    assert got.cost == pytest.approx(best)
    assert got.cost == pytest.approx(total_cost(unary, got.sheet, penalty))  # 비용이 배정과 맞는다
    _check_order(got.sheet, order, gaps)
    assert set(got.sheet) == set(unary) and all(0 <= s < got.num_sheets for s in got.sheet.values())


def test_unary_only_picks_cheapest_sheet_per_region():
    """순서 제약도 벌점도 없으면 영역마다 가장 싼 시트다."""
    unary = {1: [3.0, 1.0, 2.0], 2: [0.5, 9.0, 9.0], 3: [4.0, 4.0, 0.0]}
    got = solve_ishikawa(unary)
    assert got.sheet == {1: 1, 2: 0, 3: 2} and got.cost == pytest.approx(1.5)


def test_order_constraint_forces_a_later_sheet():
    """u 가 앞이면 sheet[u] ≤ sheet[v]. 싼 자리가 거꾸로여도 뒤집지 못한다."""
    unary = {1: [5.0, 0.0], 2: [0.0, 5.0]}  # 혼자라면 1 → 시트 1, 2 → 시트 0
    got = solve_ishikawa(unary, [(1, 2)])
    assert got.sheet[1] <= got.sheet[2]
    assert got.cost == pytest.approx(5.0)  # (0,0) 또는 (1,1) 둘 다 5


def test_same_sheet_penalty_matches_ilp_objective():
    """unary = 0 에 벌점 w 만 두면 Y4-6 정수계획의 목적 min Σ w·(1−sep) 과 같다."""
    zero = [0.0, 0.0, 0.0]
    unary = {1: zero, 2: zero, 3: zero}
    order = [(1, 2), (2, 3), (1, 3)]
    penalty = {(1, 2): 4.0, (2, 3): 2.0, (1, 3): 1.0}
    got = solve_ishikawa(unary, order, same_sheet_penalty=penalty)
    assert got.cost == pytest.approx(0.0)  # 시트 3개면 셋을 다 떼어놓을 수 있다
    assert got.sheet[1] < got.sheet[2] < got.sheet[3]

    two = {v: [0.0, 0.0] for v in unary}
    got2 = solve_ishikawa(two, order, same_sheet_penalty=penalty)
    # 시트 2개: 1 ≤ 2 ≤ 3 이라 (0,1,1) 로 (2,3) 만 같은 시트에 두는 것이 최선 = 2
    assert got2.cost == pytest.approx(2.0) and got2.sheet == {1: 0, 2: 1, 3: 1}
    assert got2.cost == pytest.approx(brute_force(two, order, penalty)[0])


def test_penalty_counts_once_per_pair_at_every_sheet():
    """같은 시트가 0 번이든 K-1 번이든 벌점은 정확히 한 번 붙는다 (source·sink 쪽 간선)."""
    for k in range(4):
        unary = {1: [9.0] * 4, 2: [9.0] * 4}
        unary[1][k] = 0.0
        unary[2][k] = 0.0  # 둘 다 시트 k 가 압도적으로 싸다
        got = solve_ishikawa(unary, [(1, 2)], same_sheet_penalty={(1, 2): 3.0})
        assert got.sheet == {1: k, 2: k}
        assert got.cost == pytest.approx(3.0)


def test_max_gap_caps_the_sheet_distance():
    """간격 상한: v 가 u 보다 G 장 넘게 뒤로 가지 못한다 (인접 쌍의 g*/g_min = 2)."""
    unary = {1: [0.0, 9.0, 9.0, 9.0], 2: [9.0, 9.0, 9.0, 0.0]}  # 혼자라면 (0, 3)
    free = solve_ishikawa(unary, [(1, 2)])
    assert free.sheet == {1: 0, 2: 3}
    capped = solve_ishikawa(unary, [(1, 2)], max_gap={(1, 2): 2})
    assert capped.sheet[2] - capped.sheet[1] <= 2
    assert capped.cost == pytest.approx(brute_force(unary, [(1, 2)], None, {(1, 2): 2})[0])
    loose = solve_ishikawa(unary, [(1, 2)], max_gap={(1, 2): 3})
    assert loose.sheet == free.sheet  # G ≥ K-1 이면 제약이 없는 것과 같다


def test_max_gap_zero_forces_the_same_sheet():
    unary = {1: [0.0, 5.0], 2: [5.0, 0.0]}
    got = solve_ishikawa(unary, [(1, 2)], max_gap={(1, 2): 0})
    assert got.sheet[1] == got.sheet[2] and got.cost == pytest.approx(5.0)


def test_negative_costs_are_handled():
    unary = {1: [-3.0, -1.0], 2: [2.0, -4.0]}
    got = solve_ishikawa(unary, [(1, 2)])
    assert got.sheet == {1: 0, 2: 1} and got.cost == pytest.approx(-7.0)


def test_single_sheet_puts_everything_on_sheet_zero():
    unary = {1: [2.0], 2: [3.0]}
    got = solve_ishikawa(unary, [(1, 2)], same_sheet_penalty={(1, 2): 1.0})
    assert got == IshikawaResult({1: 0, 2: 0}, 6.0, 1)


def test_cyclic_order_constraints_are_satisfiable_on_one_sheet():
    """≤ 제약은 순환이어도 같은 시트로 만족된다. 벌점만 낸다."""
    unary = {1: [0.0, 0.0], 2: [0.0, 0.0]}
    got = solve_ishikawa(unary, [(1, 2), (2, 1)], same_sheet_penalty={(1, 2): 3.0})
    assert got.sheet[1] == got.sheet[2] and got.cost == pytest.approx(3.0)


@pytest.mark.parametrize(
    "unary, order, penalty",
    [
        ({}, [], None),  # 비어 있다
        ({1: [0.0, 1.0], 2: [0.0]}, [], None),  # 시트 수가 다르다
        ({1: [0.0, 1.0]}, [(1, 2)], None),  # 없는 영역
        ({1: [0.0, 1.0]}, [(1, 1)], None),  # 자기 자신
        ({1: [0.0, 1.0], 2: [0.0, 1.0]}, [], {(1, 2): 1.0}),  # 순서 제약 없는 벌점
        ({1: [0.0, 1.0], 2: [0.0, 1.0]}, [(1, 2)], {(1, 2): -1.0}),  # 음수 벌점
        ({1: [0.0, float("nan")]}, [], None),  # 유한하지 않은 비용
    ],
)
def test_rejects_bad_input(unary, order, penalty):
    with pytest.raises(ValueError):
        solve_ishikawa(unary, order, same_sheet_penalty=penalty)


@pytest.mark.parametrize(
    "order, gaps",
    [
        ([], {(1, 2): 1}),  # 순서 제약 없는 간격 쌍
        ([(1, 2)], {(1, 2): -1}),  # 음수
        ([(1, 2)], {(1, 2): 1.5}),  # 정수가 아니다
    ],
)
def test_rejects_bad_gap(order, gaps):
    with pytest.raises(ValueError):
        solve_ishikawa({1: [0.0, 1.0], 2: [0.0, 1.0]}, order, max_gap=gaps)

"""배정 국소 탐색 (Y5-3): 지지 길이, 이웃, 두 모드, 결정성.

담당: 이예은 · 작업 항목: Y5-3.
"""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.assign_cost import AssignCost, assign_cost
from paper_theater.graph.assign_ilp import solve_assign
from paper_theater.graph.assign_local import SupportLength, local_search, violations
from paper_theater.graph.assign_penalty import WidthPenalty
from paper_theater.graph.connectivity import (
    Connectivity,
    contract_connectivity,
    find_unanchored,
    frame_connectivity,
)
from paper_theater.graph.ishikawa import solve_ishikawa
from paper_theater.io.fixtures import load_fixture_v1

BAND = 4.0


def island_map() -> np.ndarray:
    """배경 0 안에 섬 1 과 2 (서로 10 px 떨어짐), 왼쪽 띠 3 은 프레임에 닿는다."""
    labels = np.zeros((60, 100), np.int32)
    labels[:, :20] = 3
    labels[20:40, 40:50] = 1  # 띠 3 에서 20 px
    labels[20:40, 60:70] = 2  # 섬 1 에서 10 px
    return labels


def island_conn() -> Connectivity:
    return Connectivity(
        frozenset({0, 1, 2, 3}),
        frozenset({(0, 1), (0, 2), (0, 3)}),
        frozenset({0, 3}),
    )


def make_cost(K, unary, order=(), penalty=None, max_gap=None, seam=None) -> AssignCost:
    return AssignCost(
        K=K,
        scope="all",
        weight=1.0,
        centers=tuple(0.0 for _ in range(K)),
        unary={v: [float(c) for c in row] for v, row in unary.items()},
        order=tuple(order),
        same_sheet_penalty={e: float(w) for e, w in (penalty or {}).items()},
        max_gap=dict(max_gap or {}),
        seam_weight=1.0 if seam else 0.0,
        seam_penalty={e: float(p) for e, p in (seam or {}).items()},
    )


# ---------------------------------------------------------------------------
# 지지 길이
# ---------------------------------------------------------------------------


def test_support_is_zero_when_every_piece_reaches_the_frame():
    support = SupportLength(island_map(), island_conn(), band_px=BAND)
    assert support.sheet([0, 1, 2, 3]) == (0.0, 0)
    assert support.sheet([0]) == (0.0, 0)
    assert support.sheet([]) == (0.0, 0)


def test_support_is_the_shortest_tree_to_the_frame_side():
    support = SupportLength(island_map(), island_conn(), band_px=BAND)
    # 섬 1 혼자: 프레임까지는 20 − 4 = 16 px (위 · 아래 테두리가 가장 가깝다)
    assert support.sheet([1]) == (pytest.approx(16.0), 1)
    # 띠 3 과 같이 놓여도 3 까지 21 px 라 프레임 쪽이 가깝다
    assert support.sheet([1, 3]) == (pytest.approx(16.0), 1)
    # 섬 둘: 하나를 프레임에 (16), 다른 하나는 옆 섬에 (11) 잇는다
    length, n = support.sheet([1, 2])
    assert n == 2
    assert length == pytest.approx(16.0 + 11.0)
    assert support.total_px({0: 0, 3: 0, 1: 1, 2: 1}) == pytest.approx(27.0)
    assert support.n_floating({0: 0, 3: 0, 1: 1, 2: 2}) == 2


def seg_len(seg) -> float:
    (r0, c0), (r1, c1) = seg
    return float(np.hypot(r1 - r0, c1 - c0))


def test_segments_are_the_support_tree():
    support = SupportLength(island_map(), island_conn(), band_px=BAND)
    assert support.segments([0, 1, 2, 3]) == []
    assert support.segments([]) == []
    # 섬 1 혼자: 맨 위 행의 첫 화소 (20, 40) 에서 위 테두리 쪽으로 20 − 4 = 16 px
    assert support.segments([1]) == [((20.0, 40.0), (4.0, 40.0))]
    # 섬 둘: 섬 1 을 프레임에 (16), 섬 2 는 섬 1 의 오른쪽 끝 열에 (11)
    two = support.segments([1, 2])
    assert two == [((20.0, 40.0), (4.0, 40.0)), ((20.0, 60.0), (20.0, 49.0))]
    assert sum(map(seg_len, two)) == pytest.approx(support.sheet_px([1, 2]))
    # 띠 3 이 같은 시트에 있어도 프레임 쪽이 가깝다 (21 > 16)
    assert support.segments([1, 3]) == [((20.0, 40.0), (4.0, 40.0))]


def test_segment_to_a_fixed_piece_when_it_is_closer():
    labels = np.zeros((60, 100), np.int32)
    labels[:, :20] = 3
    labels[25:35, 26:30] = 1  # 띠 3 에서 6 px, 위 · 아래 테두리에서 25 px
    conn = Connectivity(
        frozenset({0, 1, 3}), frozenset({(0, 1), (0, 3)}), frozenset({0, 3})
    )
    support = SupportLength(labels, conn, band_px=BAND)
    (seg,) = support.segments([1, 3])
    assert seg == ((25.0, 26.0), (25.0, 19.0))
    assert seg_len(seg) == pytest.approx(support.sheet_px([1, 3])) == 7.0


def test_segments_by_sheet_match_support_length(p054):
    fx, res, _, conn, _, start = p054
    support = SupportLength(fx.labels, conn, res.merge_groups)
    by_sheet = support.segments_by_sheet(start)
    lengths = support.by_sheet(start)
    assert set(by_sheet) == set(lengths)
    assert any(by_sheet.values())  # 출발 배정에는 떠 있는 조각이 있다
    h, w = fx.labels.shape
    for k, segs in by_sheet.items():
        length, n = lengths[k]
        assert len(segs) == n
        assert sum(map(seg_len, segs)) == pytest.approx(length)
        for (r0, c0), (r1, c1) in segs:
            assert 0 <= r0 < h and 0 <= c0 < w  # 조각 쪽 끝점은 조각 화소
            assert (
                -1 <= r1 <= h and -1 <= c1 <= w
            )  # 테두리에 붙은 조각은 사진 밖 1 px 까지
    assert support.segments_by_sheet(start) == by_sheet  # 결정적
    with pytest.raises(ValueError):
        support.segments([10**6])


def test_touching_but_unconnected_piece_needs_one_px():
    labels = island_map()
    conn = Connectivity(frozenset({0, 1, 2, 3}), frozenset({(0, 3)}), frozenset({0, 3}))
    support = SupportLength(labels, conn, band_px=BAND)
    # 섬 1 은 배경 0 과 화소로는 닿지만 연결 기준으로는 이어지지 않았다
    assert support.sheet([0, 1]) == (pytest.approx(1.0), 1)


def test_support_with_merge_groups():
    conn = contract_connectivity(island_conn(), [(1, 2)])
    support = SupportLength(island_map(), conn, [(1, 2)], band_px=BAND)
    assert support.sheet([1]) == (pytest.approx(16.0), 1)  # 섬 둘이 한 정점
    with pytest.raises(ValueError):
        SupportLength(island_map(), island_conn(), [(1, 2)], band_px=BAND)
    with pytest.raises(ValueError):
        support.sheet([2])


def test_support_does_not_change_labels():
    labels = island_map()
    before = labels.copy()
    SupportLength(labels, island_conn(), band_px=BAND).sheet([1, 2])
    assert np.array_equal(labels, before)


# ---------------------------------------------------------------------------
# 이웃과 제약
# ---------------------------------------------------------------------------


def test_violations():
    cost = make_cost(3, {0: [0] * 3, 1: [0] * 3}, [(0, 1)], max_gap={(0, 1): 1})
    assert violations(cost, {0: 0, 1: 1}) == []
    assert violations(cost, {0: 1, 1: 0}) == [(0, 1)]  # 순서
    assert violations(cost, {0: 0, 1: 2}) == [(0, 1)]  # 간격
    assert violations(cost, {0: 0, 1: 3}) == [(1, 1), (0, 1)]  # 시트 범위


def chain_conn(n: int) -> Connectivity:
    return Connectivity(
        frozenset(range(n)),
        frozenset((i, i + 1) for i in range(n - 1)),
        frozenset(range(n)),
    )


def test_start_must_be_feasible():
    cost = make_cost(2, {0: [0, 0], 1: [0, 0]}, [(0, 1)])
    with pytest.raises(ValueError):
        local_search(cost, {0: 1, 1: 0}, mode="connected", connectivity=chain_conn(2))
    with pytest.raises(ValueError):
        local_search(cost, {0: 0}, mode="connected", connectivity=chain_conn(2))
    with pytest.raises(ValueError):
        local_search(cost, {0: 0, 1: 0}, mode="connected")
    with pytest.raises(ValueError):
        local_search(cost, {0: 0, 1: 0}, mode="full")
    with pytest.raises(ValueError):
        local_search(cost, {0: 0, 1: 0}, mode="other", connectivity=chain_conn(2))


def test_single_move_follows_the_unary_cost():
    cost = make_cost(3, {0: [5, 0, 9], 1: [0, 4, 4]})
    r = local_search(cost, {0: 0, 1: 0}, mode="connected", connectivity=chain_conn(2))
    assert r.sheet == {0: 1, 1: 0}
    assert r.cost == 0.0 and r.total == 0.0
    assert (r.n_moves, r.n_swaps, r.converged) == (1, 0, True)


def test_move_pushes_the_regions_that_must_follow():
    # 0 → 1 → 2 순서. 0 을 뒤로 보내면 1, 2 가 따라가야 한다
    cost = make_cost(
        3,
        {0: [9, 9, 0], 1: [0, 0, 0], 2: [0, 0, 0]},
        [(0, 1), (1, 2)],
    )
    r = local_search(
        cost, {0: 0, 1: 0, 2: 0}, mode="connected", connectivity=chain_conn(3)
    )
    assert r.sheet == {0: 2, 1: 2, 2: 2}
    assert r.n_moves == 1


def test_move_pulls_a_region_held_by_the_gap_limit():
    # 1 을 뒤로 보내면 간격 상한 1 때문에 앞 영역 0 도 한 장 따라온다
    cost = make_cost(
        4,
        {0: [0, 1, 2, 3], 1: [9, 9, 9, 0]},
        [(0, 1)],
        max_gap={(0, 1): 1},
    )
    r = local_search(cost, {0: 0, 1: 1}, mode="connected", connectivity=chain_conn(2))
    assert r.sheet == {0: 2, 1: 3}
    assert violations(cost, r.sheet) == []


def test_swap_when_no_single_move_helps():
    # 10 · 11 은 0 이나 1 과 같은 시트에 있어야 프레임에 이어진다. 0 과 1 은 서로 자리를 바꾸는
    # 쪽이 싸지만, 하나만 옮기면 다른 시트의 영역이 뜬다
    cost3 = make_cost(2, {0: [3, 0], 1: [0, 3], 10: [0, 9], 11: [9, 0]})
    conn3 = Connectivity(
        frozenset({0, 1, 10, 11}),
        frozenset({(0, 10), (1, 10), (0, 11), (1, 11)}),
        frozenset({0, 1}),
    )
    r = local_search(
        cost3, {0: 0, 1: 1, 10: 0, 11: 1}, mode="connected", connectivity=conn3
    )
    assert r.sheet == {0: 1, 1: 0, 10: 0, 11: 1}
    assert (r.n_moves, r.n_swaps) == (0, 1)
    assert r.n_floating == 0


def test_connected_mode_removes_floating_pieces_first():
    # 1 은 0 옆에 있어야 프레임에 이어진다. 비용은 떨어져 있는 쪽이 싸다
    cost = make_cost(2, {0: [0, 5], 1: [5, 0]})
    conn = Connectivity(frozenset({0, 1}), frozenset({(0, 1)}), frozenset({0}))
    r = local_search(cost, {0: 0, 1: 1}, mode="connected", connectivity=conn)
    assert r.n_floating == 0
    assert r.sheet[0] == r.sheet[1]
    assert r.cost == 5.0
    # 이미 이어진 배정에서는 조각을 띄우는 이동을 받지 않는다
    r = local_search(cost, {0: 0, 1: 0}, mode="connected", connectivity=conn)
    assert r.sheet == {0: 0, 1: 0} and r.n_moves == 0


def test_max_steps_stops_early():
    cost = make_cost(3, {0: [5, 0, 9], 1: [4, 4, 0]})
    r = local_search(
        cost, {0: 0, 1: 0}, mode="connected", connectivity=chain_conn(2), max_steps=1
    )
    assert r.n_moves == 1 and not r.converged
    r = local_search(
        cost, {0: 0, 1: 0}, mode="connected", connectivity=chain_conn(2), max_steps=0
    )
    assert r.sheet == {0: 0, 1: 0} and not r.converged


# ---------------------------------------------------------------------------
# full 모드
# ---------------------------------------------------------------------------


def full_parts():
    labels = island_map()
    conn = island_conn()
    return (
        SupportLength(labels, conn, band_px=BAND),
        WidthPenalty(labels, w_min_mm=1.0, mm_per_px=1.0),
    )


def test_full_mode_weighs_support_against_cost():
    support, width = full_parts()
    start = {0: 0, 3: 0, 1: 1, 2: 1}  # 섬 둘이 떠 있다: 지지 27 px
    assert width.total_px(start) == 0.0  # 이 그림에는 가는 곳이 없다

    def run(gain: float, lam_c: float):
        # 섬을 시트 1 에 두면 ``gain`` 만큼씩 싸다
        cost = make_cost(2, {0: [0, 1000], 3: [0, 0], 1: [gain, 0], 2: [gain, 0]})
        return local_search(
            cost,
            start,
            mode="full",
            support=support,
            width=width,
            support_weight=lam_c,
            width_weight=1.0,
        )

    r = run(gain=100.0, lam_c=1.0)  # 지지 27 < 이득 200: 띄워 둔다
    assert r.sheet == start
    assert r.n_floating == 2
    assert r.support_px == pytest.approx(27.0)
    assert r.total == pytest.approx(r.cost + 27.0)

    r = run(gain=5.0, lam_c=1.0)  # 지지 27 > 이득 10: 배경 시트로 내린다
    assert r.sheet == {0: 0, 1: 0, 2: 0, 3: 0}
    assert (r.n_floating, r.support_px, r.cost) == (0, 0.0, 10.0)

    r = run(gain=5.0, lam_c=0.0)  # 지지를 안 세면 그대로
    assert r.sheet == start


def test_full_mode_weighs_width_penalty():
    # 굵은 덩어리 1, 3 을 가는 목 2 가 잇는다. 목이 덩어리와 같은 시트면 폭 위반이다
    labels = np.zeros((60, 120), np.int32)
    labels[10:50, 10:40] = 1
    labels[28:32, 40:80] = 2
    labels[10:50, 80:110] = 3
    conn = Connectivity(
        frozenset({0, 1, 2, 3}),
        frozenset({(0, 1), (0, 2), (0, 3)}),
        frozenset({0}),
    )
    support = SupportLength(labels, conn, band_px=BAND)
    width = WidthPenalty(labels, w_min_mm=7.0, mm_per_px=0.5)
    start = {0: 1, 1: 0, 2: 0, 3: 0}
    assert width.total_px(start) > 0
    cost = make_cost(2, {0: [0, 0], 1: [0, 0], 2: [0, 1], 3: [0, 0]})
    kw = {"mode": "full", "support": support, "width": width, "support_weight": 0.0}
    r = local_search(cost, start, width_weight=1.0, **kw)
    assert r.width_px < width.total_px(start)
    assert r.total < cost.total(start) + width.total_px(start)
    r0 = local_search(cost, start, width_weight=0.0, **kw)
    assert r0.sheet == start  # 벌점을 안 세면 움직일 이유가 없다


# ---------------------------------------------------------------------------
# 실제 그림
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def p054():
    fx = load_fixture_v1("p054_portrait_cc0", "all")
    resolved, res = resolve_cycles(fx.graph, "all")
    g = contract_merge_groups(resolved, res.merge_groups)
    conn = contract_connectivity(
        frame_connectivity(fx.graph, fx.labels), res.merge_groups
    )
    cost = assign_cost(g, 3, "all")
    start = solve_ishikawa(
        cost.unary,
        cost.order,
        same_sheet_penalty=cost.same_sheet_penalty,
        max_gap=cost.max_gap,
    ).sheet
    return fx, res, g, conn, cost, start


def test_fixture_connected_mode_against_exact(p054):
    _, _, g, conn, cost, start = p054
    assert find_unanchored(start, conn)  # 출발 배정에는 떠 있는 조각이 있다
    r = local_search(cost, start, mode="connected", connectivity=conn)
    assert r.converged
    assert violations(cost, r.sheet) == []
    assert r.n_floating == 0 and find_unanchored(r.sheet, conn) == []
    assert r.cost == pytest.approx(cost.total(r.sheet))
    assert (
        cost.seam_penalty
    )  # p054 에는 방향 미정 인접 쌍이 있다 — 분절 항이 들어간 비교다
    exact = solve_assign(
        g,
        3,
        "all",
        unary=cost.unary,
        max_gap=cost.max_gap,
        seam=cost.seam_penalty,
        connectivity=conn,
    )
    assert exact.proven
    assert r.cost >= exact.cost - 1e-6  # 같은 문제의 최적값보다 좋을 수 없다
    again = local_search(cost, start, mode="connected", connectivity=conn)
    assert again == r  # 결정적


def test_fixture_full_mode_never_gets_worse(p054):
    fx, res, _, conn, cost, start = p054
    support = SupportLength(fx.labels, conn, res.merge_groups)
    width = WidthPenalty(fx.labels, res.merge_groups)
    before = cost.total(start) + support.total_px(start) + 2.0 * width.total_px(start)
    labels_before = fx.labels.copy()
    r = local_search(
        cost,
        start,
        mode="full",
        support=support,
        width=width,
        support_weight=1.0,
        width_weight=2.0,
    )
    assert r.converged
    assert violations(cost, r.sheet) == []
    assert r.total <= before + 1e-6
    assert r.total == pytest.approx(r.cost + r.support_px + 2.0 * r.width_px)
    assert r.support_px == pytest.approx(support.total_px(r.sheet))
    assert r.width_px == pytest.approx(width.total_px(r.sheet))
    assert np.array_equal(fx.labels, labels_before)


def test_full_mode_default_weights_come_from_config(p054):
    from paper_theater.config import CFG

    fx, res, _, conn, cost, start = p054
    support = SupportLength(fx.labels, conn, res.merge_groups)
    width = WidthPenalty(fx.labels, res.merge_groups)
    assert CFG.optimization.support_weight == 1.0
    assert CFG.optimization.min_width_weight == 1.0
    r = local_search(cost, start, mode="full", support=support, width=width)
    assert r.total == pytest.approx(r.cost + r.support_px + r.width_px)


# ---------------------------------------------------------------------------
# 분절 비용
# ---------------------------------------------------------------------------


def test_seam_keeps_an_unrelated_pair_together():
    """1 과 2 는 순서 관계가 없다. 단항만 보면 2 는 시트 0 이지만 분절 값이 크면 1 곁에 남는다."""
    unary = {0: [0, 9], 1: [9, 0], 2: [1, 0]}
    start = {0: 0, 1: 1, 2: 1}
    alone = local_search(
        make_cost(2, {**unary, 2: [0, 1]}, [(0, 1)], {(0, 1): 5}),
        start,
        mode="connected",
        connectivity=Connectivity(
            frozenset({0, 1, 2}), frozenset({(0, 1), (1, 2)}), frozenset({0, 1, 2})
        ),
    )
    assert alone.sheet[2] == 0  # 분절이 없으면 단항 비용대로 앞으로 간다
    conn = Connectivity(
        frozenset({0, 1, 2}), frozenset({(0, 1), (1, 2)}), frozenset({0, 1, 2})
    )
    cheap = make_cost(
        2, {**unary, 2: [0, 1]}, [(0, 1)], {(0, 1): 5}, seam={(1, 2): 0.5}
    )
    r = local_search(cheap, start, mode="connected", connectivity=conn)
    assert r.sheet[2] == 0 and r.cost == pytest.approx(
        0.5
    )  # 0.5 < 1 — 갈라놓는 편이 싸다
    dear = make_cost(2, {**unary, 2: [0, 1]}, [(0, 1)], {(0, 1): 5}, seam={(1, 2): 3.0})
    r = local_search(dear, start, mode="connected", connectivity=conn)
    assert r.sheet[2] == 1 and r.cost == pytest.approx(1.0)  # 3 > 1 — 같이 둔다
    assert r.cost == pytest.approx(dear.total(r.sheet))


@pytest.mark.parametrize("seed", range(10))
def test_seam_moves_are_priced_like_the_total(seed):
    """매 이동 · 교환의 비용 변화를 더한 값이 total 의 실제 변화와 같아야 단조 감소가 보장된다."""
    rng = np.random.default_rng(seed)
    n, K = 7, 3
    ids = list(range(n))
    order = [(u, v) for u in ids for v in ids if u < v and rng.random() < 0.25]
    penalty = {e: float(rng.integers(1, 10)) for e in order}
    seam = {
        (a, b): float(rng.integers(1, 10))
        for a in ids
        for b in ids
        if a < b and (a, b) not in penalty and rng.random() < 0.4
    }
    unary = {v: rng.integers(0, 10, K).tolist() for v in ids}
    cost = make_cost(K, unary, order, penalty, seam=seam)
    start = dict.fromkeys(ids, 0)  # 모두 맨 앞 — 순서 제약을 지킨다
    conn = Connectivity(frozenset(ids), frozenset(), frozenset(ids))
    prev = cost.total(start)
    for steps in range(1, 30):
        r = local_search(
            cost, start, mode="connected", connectivity=conn, max_steps=steps
        )
        assert r.cost == pytest.approx(cost.total(r.sheet))
        assert r.cost <= prev + 1e-9
        prev = r.cost
        if r.converged:
            break
    assert r.converged
    assert violations(cost, r.sheet) == []

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

pytest.importorskip("cvxpy")

from paper_theater.config import CFG, Config, OutputSpec, PlacementSpec
from paper_theater.geometry.place import (
    PlacementInfeasible,
    cap_free_gaps,
    place,
    place_sheets,
    sheet_pairs,
)
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.graph.synth import random_dag

TOL = 1e-4


def check_constraints(p, pairs, g_min, T_mm):
    assert p.z_mm[0] == 0.0
    assert np.allclose(np.diff(p.z_mm), p.gaps_mm)
    assert (p.gaps_mm >= g_min - TOL).all()
    assert p.gaps_mm.sum() <= T_mm + TOL
    for (a, b), gs in pairs.items():
        assert p.z_mm[b] - p.z_mm[a] <= gs + TOL


# ---- J2-5: 제약 없는 최적해는 등간격 ----


@pytest.mark.parametrize("K", [2, 3, 5, 10])
def test_no_pairs_gives_equal_gaps(K):
    p = place_sheets(K, g_min=3.0, T_mm=50.0)
    assert np.allclose(p.gaps_mm, 50.0 / (K - 1), atol=TOL)
    assert p.objective == pytest.approx((K - 1) * np.log(50.0 / (K - 1)), abs=1e-4)


def test_single_sheet_is_trivial():
    p = place_sheets(1, g_min=3.0, T_mm=50.0)
    assert p.K == 1 and p.gaps_mm.size == 0 and p.status == "trivial"


def test_defaults_come_from_config():
    from paper_theater.config import CFG

    p = place_sheets(4)
    check_constraints(p, {}, CFG.output.g_min_mm, CFG.output.T_mm)
    assert p.gaps_mm.sum() == pytest.approx(CFG.output.T_mm, abs=TOL)


# ---- J2-6: 세 제약 ----


def test_pair_constraint_binds_and_rest_takes_slack():
    # 0-1 간격을 5 이하로 묶으면 남은 45 를 1-2, 2-3 이 반씩 나눈다
    pairs = {(0, 1): 5.0}
    p = place_sheets(4, pairs, g_min=3.0, T_mm=50.0)
    check_constraints(p, pairs, 3.0, 50.0)
    assert p.gaps_mm == pytest.approx([5.0, 22.5, 22.5], abs=TOL)


def test_span_constraint_covers_all_gaps_between():
    # z_3 - z_0 ≤ 12 는 세 간격의 합을 묶는다. 대칭이라 4 씩
    pairs = {(0, 3): 12.0}
    p = place_sheets(5, pairs, g_min=3.0, T_mm=50.0)
    check_constraints(p, pairs, 3.0, 50.0)
    assert p.gaps_mm[:3] == pytest.approx([4.0, 4.0, 4.0], abs=TOL)
    assert p.gaps_mm[3] == pytest.approx(38.0, abs=TOL)


# ---- J2-7: g* 임의 상수로 수치적으로 풀리는지 ----


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("gstar", [6.0, 10.0, 12.0, 25.0])
def test_random_dag_with_constant_gstar(seed, gstar):
    n, K = 20, 5
    g = random_dag(n, 0.2, seed=seed)
    # 최장 경로 레벨을 K 로 접어 가림 순서를 지키는 배정을 만든다
    level: dict[int, int] = {}
    for u in nx.topological_sort(g):
        level[u] = max((level[p] + 1 for p in g.predecessors(u)), default=0)
    top = max(level.values()) or 1
    assign = {u: level[u] * (K - 1) // top for u in g}

    pairs = sheet_pairs(assign, g.edges, gstar)
    # 여러 시트를 건너뛰는 간선은 (b-a)·g_min 이 필요하다. 상수 g* 가 그보다
    # 작으면 불가능이 맞는 답이다
    if any((b - a) * 3.0 > gs for (a, b), gs in pairs.items()):
        with pytest.raises(PlacementInfeasible):
            place_sheets(K, pairs, g_min=3.0, T_mm=50.0)
        return
    p = place_sheets(K, pairs, g_min=3.0, T_mm=50.0)
    check_constraints(p, pairs, 3.0, 50.0)


def test_sheet_pairs_keeps_smallest_gstar_and_skips_same_sheet():
    assign = {0: 0, 1: 1, 2: 1, 3: 0}
    gs = {(0, 1): 9.0, (0, 2): 4.0, (3, 0): 1.0}
    assert sheet_pairs(assign, gs, gs) == {(0, 1): 4.0}


def test_sheet_pairs_rejects_order_violation():
    with pytest.raises(ValueError, match="violates order"):
        sheet_pairs({0: 1, 1: 0}, [(0, 1)], 5.0)


# ---- J2-8: 경계 조건 ----


def test_too_many_sheets_is_infeasible():
    # 3mm × 17 = 51 > 50
    with pytest.raises(PlacementInfeasible, match="do not fit"):
        place_sheets(18, g_min=3.0, T_mm=50.0)


def test_exactly_tight_box_gives_all_gmin():
    p = place_sheets(17, g_min=3.0, T_mm=48.0)
    assert np.allclose(p.gaps_mm, 3.0, atol=TOL)


def test_gstar_below_min_span_is_infeasible():
    # 0→2 는 최소 6mm 인데 5 로 묶음
    with pytest.raises(PlacementInfeasible, match=r"sheets 0->2"):
        place_sheets(4, {(0, 2): 5.0}, g_min=3.0, T_mm=50.0)


def test_gstar_exactly_min_span_pins_gaps():
    p = place_sheets(4, {(0, 2): 6.0}, g_min=3.0, T_mm=50.0)
    assert p.gaps_mm[:2] == pytest.approx([3.0, 3.0], abs=TOL)


@pytest.mark.parametrize("gstar", [0.0, -1.0])
def test_nonpositive_gstar_with_zero_gmin_is_infeasible(gstar):
    # g_min = 0 이면 (b-a)·g_min > g* 검사가 g* = 0 을 놓친다. 솔버까지 가지 않고 거른다
    with pytest.raises(PlacementInfeasible, match="must be > 0"):
        place_sheets(3, {(0, 1): gstar}, g_min=0.0, T_mm=50.0)


def test_zero_gmin_does_not_collapse():
    # g_min = 0 이어도 log 장벽 때문에 간격이 0 이 되지 않는다
    pairs = {(0, 1): 0.01, (1, 2): 0.01}
    p = place_sheets(4, pairs, g_min=0.0, T_mm=50.0)
    check_constraints(p, pairs, 0.0, 50.0)
    assert (p.gaps_mm > 1e-3).all()


@pytest.mark.parametrize(
    "K,pairs",
    [(0, {}), (3, {(1, 1): 5.0}), (3, {(2, 1): 5.0}), (3, {(0, 3): 5.0})],
)
def test_bad_input_raises(K, pairs):
    with pytest.raises(ValueError):
        place_sheets(K, pairs, g_min=3.0, T_mm=50.0)


# ---- C-2: place(assignment, graph, consts) -> {sheet: z_mm} ----


def make_graph(n, edges=(), undecided=()):
    g = RegionGraph(width=10, height=10)
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 1, 0.5, 0.5, False))
    for u, v, *deleted in edges:
        g.add_edge(Edge(u, v, 1.0, "adj", 1, deleted=bool(deleted)))
    for a, b in undecided:
        g.add_undecided(Undecided(a, b, "adj", 1))
    return g


def consts(g_min=3.0, T_mm=50.0, gstar=5.0):
    return Config(
        output=OutputSpec(T_mm=T_mm, g_min_mm=g_min),
        placement=PlacementSpec(gstar_mm=gstar),
    )


def test_place_default_gstar_is_7mm():
    assert CFG.placement.gstar_mm == 7.0


def test_place_returns_dict_keyed_by_every_sheet():
    # 시트 2 에는 영역이 없지만 키는 0..K-1 전부 있어야 한다
    z = place({0: 0, 1: 1, 2: 3}, make_graph(3), consts())
    assert list(z) == [0, 1, 2, 3]
    assert all(isinstance(v, float) for v in z.values())
    assert z[0] == 0.0


def test_place_without_edges_caps_every_gap_at_gstar():
    # 간선이 없으면 모든 간격이 빈 간격이다. 상자 끝까지 벌어지지 않고 g* 에서 멈춘다
    z = place({0: 0, 1: 1, 2: 2, 3: 3}, make_graph(4), consts())
    assert list(z.values()) == pytest.approx([0.0, 5.0, 10.0, 15.0], abs=TOL)


def test_place_edgeless_back_sheet_does_not_take_the_box():
    # p035 (v3) 모양: 시트 0~2 는 가림 간선으로 묶이고, 시트 3 의 영역은 방향 미정 쌍만 있다.
    # 전에는 2→3 간격이 남은 상자 두께를 다 가져가 z[3] = 50 이었다
    g = make_graph(4, [(0, 1), (1, 2), (0, 2)], undecided=[(2, 3)])
    z = place({0: 0, 1: 1, 2: 2, 3: 3}, g, consts(gstar=7.0))
    assert z[2] - z[0] <= 7.0 + TOL
    assert z[3] - z[2] == pytest.approx(7.0, abs=TOL)


def test_cap_free_gaps_adds_only_uncovered_gaps():
    # (0, 2) 가 간격 0 · 1 을 걸친다. 간격 2 · 3 만 빈 간격
    assert cap_free_gaps(5, {(0, 2): 6.0}, 7.0) == {
        (0, 2): 6.0,
        (2, 3): 7.0,
        (3, 4): 7.0,
    }


def test_cap_free_gaps_keeps_input_and_handles_single_sheet():
    pairs = {(0, 1): 5.0}
    assert cap_free_gaps(2, pairs, 7.0) == pairs
    assert cap_free_gaps(1, {}, 7.0) == {}
    out = cap_free_gaps(3, pairs, 7.0)
    assert pairs == {(0, 1): 5.0} and out == {(0, 1): 5.0, (1, 2): 7.0}


def test_place_occluding_pair_is_capped_by_gstar():
    # 0→1 만 가림 관계. 0-1 간격은 g* = 5 로 묶이고, 빈 간격 1-2 도 g* 로 묶인다
    z = place({0: 0, 1: 1, 2: 2}, make_graph(3, [(0, 1)]), consts())
    assert z[1] - z[0] == pytest.approx(5.0, abs=TOL)
    assert z[2] == pytest.approx(10.0, abs=TOL)


def test_place_ignores_deleted_and_undecided():
    # 삭제 간선 0 → 2 를 쓰면 2·g_min = 6 > g* = 5 로 불가능하다. 안 쓰므로 빈 간격 둘이다
    g = make_graph(3, [(0, 2, True)], undecided=[(1, 2)])
    z = place({0: 0, 1: 1, 2: 2}, g, consts())
    assert list(z.values()) == pytest.approx([0.0, 5.0, 10.0], abs=TOL)


def test_place_adj_scope_ignores_nonadj_edges():
    # 0 → 1 은 비인접. adj 배정이 순서를 뒤집어도 scope="adj" 면 제약도 위반도 아니다
    g = make_graph(2)
    g.add_edge(Edge(0, 1, 1.0, "nonadj"))
    z = place({0: 1, 1: 0}, g, consts(), scope="adj")
    assert list(z.values()) == pytest.approx([0.0, 5.0], abs=TOL)
    with pytest.raises(ValueError, match="violates order"):
        place({0: 1, 1: 0}, g, consts(), scope="all")


def test_place_nonadj_edge_has_order_but_no_gstar_cap():
    # 비인접 0 → 3 은 g* 에 묶이지 않는다 (0→3 이 21 > 7). 간격은 각각 빈 간격 상한으로만
    # 묶인다. 순서는 그대로 검사한다
    g = make_graph(4)
    g.add_edge(Edge(0, 3, 1.0, "nonadj"))
    z = place({0: 0, 1: 1, 2: 2, 3: 3}, g, consts(gstar=7.0))
    assert list(z.values()) == pytest.approx([0.0, 7.0, 14.0, 21.0], abs=TOL)
    with pytest.raises(ValueError, match="violates order"):
        place({0: 3, 1: 1, 2: 2, 3: 0}, g, consts(gstar=7.0))


def test_place_single_sheet():
    assert place({0: 0, 1: 0}, make_graph(2, [(0, 1)]), consts()) == {0: 0.0}


def test_place_uses_cfg_when_consts_omitted():
    z = place({0: 0, 1: 1}, make_graph(2, [(0, 1)]))
    assert z[1] == pytest.approx(min(CFG.placement.gstar_mm, CFG.output.T_mm), abs=TOL)


def test_place_edge_skipping_a_sheet_is_infeasible():
    # 0 → 2 는 최소 2·g_min = 6 mm 인데 g* = 5 mm
    with pytest.raises(PlacementInfeasible, match=r"sheets 0->2"):
        place({0: 0, 1: 1, 2: 2}, make_graph(3, [(0, 2)]), consts())


def test_place_gstar_7mm_allows_one_skip_but_not_two():
    # g* = 7: 0 → 2 는 2·g_min = 6 mm 라 되고, 0 → 3 은 9 mm 라 안 된다
    z = place({0: 0, 1: 1, 2: 2}, make_graph(3, [(0, 2)]), consts(gstar=7.0))
    assert z[2] - z[0] <= 7.0 + TOL
    with pytest.raises(PlacementInfeasible, match=r"sheets 0->3"):
        place({0: 0, 1: 1, 2: 2, 3: 3}, make_graph(4, [(0, 3)]), consts(gstar=7.0))


def test_place_too_many_sheets_is_infeasible():
    # 3 mm × 17 = 51 > 50
    assignment = {rid: rid for rid in range(18)}
    with pytest.raises(PlacementInfeasible, match="do not fit"):
        place(assignment, make_graph(18), consts())


@pytest.mark.parametrize(
    "assignment,match",
    [
        ({}, "empty"),
        ({0: -1, 1: 0}, ">= 0"),
        ({0: 0}, "no sheet"),
        ({0: 1, 1: 0}, "violates order"),
    ],
)
def test_place_bad_input_raises(assignment, match):
    with pytest.raises(ValueError, match=match):
        place(assignment, make_graph(2, [(0, 1)]), consts())


def test_place_does_not_mutate_inputs():
    assignment = {0: 0, 1: 1}
    g = make_graph(2, [(0, 1)])
    place(assignment, g, consts())
    assert assignment == {0: 0, 1: 1}
    assert list(g.nx.edges) == [(0, 1)]

"""graph/supports.py — G3 정의 (docs/gates.md) 를 정답을 아는 장면으로 단언한다.

실제 사진에는 "이 조각이 떠 있다" 는 정답이 없다. 검사하는 것은 **세는 방법이
정의대로인가** 뿐이다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph import supports as sp
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex

FIX = Path(__file__).resolve().parents[1] / "fixtures"


def _graph(n: int, edges=(), undecided=()) -> RegionGraph:
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 1, 0.5, 0.5, False))
    for u, v in edges:
        g.add_edge(Edge(u, v, 1.0, "adj", 10))
    for a, b in undecided:
        g.add_undecided(Undecided(a, b, "adj", 10))
    return g


def _stats(labels, depth, w_f_px=0.0):
    g = graph_from_labels(labels, depth, image_id="t", nonadjacent=False)
    return sp.support_stats(labels, g, w_f_px)


# ---------------------------------------------------------------------------
# 층
# ---------------------------------------------------------------------------


def test_chain_becomes_one_layer_each():
    assert sp.layers(_graph(3, [(0, 1), (1, 2)])) == {0: 0, 1: 1, 2: 2}


def test_longest_path_decides_the_level():
    """두 경로가 있으면 **긴 쪽**이 층을 정한다. 짧은 쪽으로 정하면 간선을 어긴다."""
    g = _graph(4, [(0, 1), (1, 3), (0, 2), (2, 3), (1, 2)])
    assert sp.layers(g) == {0: 0, 1: 1, 2: 2, 3: 3}


def test_a_cycle_shares_one_layer():
    lv = sp.layers(_graph(4, [(0, 1), (1, 2), (2, 0), (2, 3)]))
    assert lv[0] == lv[1] == lv[2] < lv[3]


def test_undecided_pairs_do_not_split_layers():
    """미정 쌍은 층을 가르지 못한다 — 방향이 없는 영역은 전부 0 층."""
    assert sp.layers(_graph(3, undecided=[(0, 1), (1, 2)])) == {0: 0, 1: 0, 2: 0}


# ---------------------------------------------------------------------------
# 조각과 지지대 (프레임 없음, F0)
# ---------------------------------------------------------------------------


def _rims(mask):
    rims = sp.find_piece_rims(mask)
    h, w = mask.shape
    return rims, [sp.border_distance_px(r, h, w) for r in rims]


def test_one_piece_needs_no_support():
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    rims, border = _rims(mask)
    assert len(rims) == 1
    assert sp.support_len_px(rims, border, "F0", 0) == 0.0
    assert sp.isolated_count(border, "F0", 0) == 0


def test_diagonal_touch_is_two_pieces():
    """4-연결로 센다. 종이는 대각선 한 점으로 붙어 있지 못한다."""
    mask = np.zeros((10, 10), bool)
    mask[2:4, 2:4] = True
    mask[4:6, 4:6] = True
    assert len(sp.find_piece_rims(mask)) == 2


def test_three_pieces_are_joined_by_two_supports():
    """0..4 · 12..16 · 24..28 이면 8 + 8 = 16. 양 끝을 잇는 20 은 트리에 없다."""
    mask = np.zeros((10, 40), bool)
    for x0 in (0, 12, 24):
        mask[4:6, x0 : x0 + 5] = True
    rims, border = _rims(mask)
    assert sp.support_len_px(rims, border, "F0", 0) == pytest.approx(16.0)
    assert sp.isolated_count(border, "F0", 0) == 2


def test_min_gap_is_exact_on_large_pieces():
    """가장 가까운 짝이 가시 끝 한 화소뿐이어도 정확해야 한다 (틈 4, 표본이면 20)."""
    mask = np.zeros((70, 150), bool)
    mask[5:65, 5:65] = True
    mask[5:65, 85:145] = True
    mask[34:35, 65:82] = True
    rims, border = _rims(mask)
    assert sp.support_len_px(rims, border, "F0", 0) == pytest.approx(4.0)


def test_pieces_returns_rim_pixels_only():
    mask = np.zeros((20, 20), bool)
    mask[5:15, 5:15] = True
    (rim,) = sp.find_piece_rims(mask)
    assert len(rim) == 36


# ---------------------------------------------------------------------------
# 프레임 (F1, F2)
# ---------------------------------------------------------------------------


def test_border_distance_is_min_over_four_sides():
    rim = np.array([[3, 7], [5, 2]])
    assert sp.border_distance_px(rim, 10, 20) == 2  # (5, 2) 의 왼쪽


def test_frame_rules_on_one_floating_piece():
    """테두리에서 6 px 떨어진 조각 하나.

    F0 은 조각이 하나라 고립 0. F1 은 테두리에 안 닿아 고립 1, 지지 6.
    F2 는 띠 폭 5 면 고립 1 · 지지 1, 띠 폭 6 이상이면 고정된다.
    """
    border = [6]
    rims = [np.array([[6, 6]])]
    assert sp.isolated_count(border, "F0", 5) == 0
    assert sp.support_len_px(rims, border, "F0", 5) == 0.0
    assert sp.isolated_count(border, "F1", 5) == 1
    assert sp.support_len_px(rims, border, "F1", 5) == pytest.approx(6.0)
    assert sp.isolated_count(border, "F2", 5) == 1
    assert sp.support_len_px(rims, border, "F2", 5) == pytest.approx(1.0)
    assert sp.isolated_count(border, "F2", 6) == 0
    assert sp.support_len_px(rims, border, "F2", 6) == 0.0


def test_frame_node_can_replace_a_long_support():
    """두 조각이 멀리 떨어져 있어도 둘 다 프레임 띠에 닿으면 지지대가 필요 없다."""
    mask = np.zeros((20, 60), bool)
    mask[8:12, 0:5] = True  # 왼쪽 테두리에 닿음
    mask[8:12, 55:60] = True  # 오른쪽 테두리에 닿음
    rims, border = _rims(mask)
    assert sp.support_len_px(rims, border, "F0", 0) == pytest.approx(51.0)
    assert sp.support_len_px(rims, border, "F1", 0) == 0.0
    assert sp.isolated_count(border, "F1", 0) == 0


def test_f2_never_isolates_more_than_f1():
    """띠가 넓을수록 고정되는 조각이 늘기만 한다 (보수적 선택의 근거)."""
    border = [0, 3, 10, 40]
    for w in (0, 2, 5, 34.6):
        assert sp.isolated_count(border, "F2", w) <= sp.isolated_count(border, "F1", w)


# ---------------------------------------------------------------------------
# 관통 — 정답을 아는 장면
# ---------------------------------------------------------------------------


def test_two_clean_layers_have_no_isolated_piece():
    labels = np.zeros((40, 40), np.int32)
    labels[:, 20:] = 1
    depth = np.full((40, 40), 0.80, np.float32)
    depth[:, :20] = 0.20
    s = _stats(labels, depth)
    assert (s["num_layers"], s["num_pieces"]) == (2, 2)
    assert s["isolated_F0"] == s["isolated_F1"] == s["isolated_F2"] == 0
    assert s["support_px_F2"] == 0.0
    assert s["d_all_px"] == s["d_occ_px"] > 0


def test_a_split_layer_produces_one_isolated_piece():
    """가운데 가까운 기둥, 양옆이 같은 먼 깊이. 양옆은 같은 층인데 안 이어진다.

    양옆 다 테두리에 닿으므로 F1 · F2 에서는 뜨지 않는다. F0 만 1 을 센다.
    """
    labels = np.zeros((40, 60), np.int32)
    labels[:, 20:40] = 1
    labels[:, 40:] = 2
    depth = np.full((40, 60), 0.80, np.float32)
    depth[:, 20:40] = 0.20
    s = _stats(labels, depth)
    assert s["num_pieces"] == 3
    assert s["isolated_F0"] == 1
    assert s["support_px_F0"] == pytest.approx(21.0)
    assert s["isolated_F1"] == s["isolated_F2"] == 0


def test_undecided_boundary_counts_only_in_d_all():
    """깊이 차가 없으면 전부 미정이다. D_all 에는 들어가고 D_occ 는 0."""
    labels = np.zeros((40, 40), np.int32)
    labels[:, 20:] = 1
    depth = np.full((40, 40), 0.50, np.float32)
    s = _stats(labels, depth)
    assert s["num_unanchored"] == s["num_regions"] == 2
    assert s["num_layers"] == 1
    assert s["d_occ_px"] == 0
    assert s["d_all_px"] > 0


def test_graph_and_labels_must_match():
    labels = np.zeros((10, 10), np.int32)
    with pytest.raises(ValueError):
        sp.support_stats(labels, _graph(2), 0.0)


def test_toy_regression():
    """toy 고정값. 원본은 미정 간선이 없어 D_all = D_occ 다 (조사 표 참고)."""
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    g = graph_from_labels(labels, depth, image_id="toy", nonadjacent=False)
    assert sp.layers(g) == {0: 3, 1: 2, 2: 0, 3: 0, 4: 0, 5: 0, 6: 1}
    s = sp.support_stats(labels, g, 5.0)
    assert (s["isolated_F0"], s["isolated_F1"], s["isolated_F2"]) == (1, 2, 1)
    assert (s["support_px_F0"], s["support_px_F1"], s["support_px_F2"]) == (9.0, 12.0, 3.0)
    assert s["d_all_px"] == s["d_occ_px"] == 246


# ---------------------------------------------------------------------------
# 요약과 판정
# ---------------------------------------------------------------------------


def _row(iso: int, sup: float, d_all: int, d_occ: int) -> dict:
    return {
        **{f"isolated_{r}": iso for r in sp.FRAME_RULES},
        **{f"support_px_{r}": sup for r in sp.FRAME_RULES},
        "d_all_px": d_all,
        "d_occ_px": d_occ,
    }


def test_criteria_are_the_ones_in_gates_md():
    assert sp.MIN_ISOLATED == 3.0
    assert sp.MAX_VISIBILITY == 0.05
    assert sp.JUDGED_FRAME == "F2"


def test_visibility_sums_before_dividing_and_uses_d_all():
    s = sp.g3_summary([_row(3, 10.0, 200, 100), _row(3, 30.0, 400, 300)])
    assert s["visibility"] == pytest.approx(40 / 600)
    assert s["visibility_occ_F2"] == pytest.approx(40 / 400)
    assert s["passed"] is True


def test_d_occ_alone_would_pass_but_d_all_fails():
    """분모가 판정을 가르는 경우. 판정은 D_all 이다."""
    s = sp.g3_summary([_row(4, 9.0, 246, 178)])
    assert s["visibility_occ_F2"] > sp.MAX_VISIBILITY
    assert s["visibility"] < sp.MAX_VISIBILITY
    assert s["passed"] is False


def test_zero_denominator_is_none_and_fails():
    s = sp.g3_summary([_row(5, 10.0, 0, 0)])
    assert s["visibility"] is None
    assert s["passed"] is False


def test_verdict_needs_every_tau():
    ok, bad = {"passed": True}, {"passed": False}
    assert sp.g3_verdict({"raw": ok, "0.05": ok}) is True
    assert sp.g3_verdict({"raw": ok, "0.05": bad}) is False
    assert sp.g3_verdict({"raw": ok, "0.05": {"passed": None}}) is None
    assert sp.g3_verdict({}) is None


def test_g3_rows_cover_both_judged_taus():
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    rows = sp.g3_rows(labels, depth, image_id="toy")
    assert [r["tau"] for r in rows] == list(sp.G3_TAUS) == ["raw", "0.05"]
    assert rows[0]["d_all_px"] == 246
    assert rows[1]["num_regions"] <= rows[0]["num_regions"]
    assert set(sp.G3_COLUMNS) <= set(rows[0])


def test_j_rule_splits_pieces_touching_less_than_w_min():
    """J (확정 연결 기준): 1 px 만 닿은 두 영역은 4-연결로는 한 조각이지만 J 로는 두 조각이다."""
    from paper_theater.graph.from_relation import graph_from_labels

    labels = np.zeros((200, 200), np.int32)
    labels[40:61, 40:61] = 1
    labels[61:90, 60:90] = 2  # 영역 1 과 (60,60)-(61,60) 한 쌍으로만 닿는다
    depth = np.full(labels.shape, 0.9, np.float32)
    depth[labels > 0] = 0.2  # 1 · 2 는 같은 깊이 → 방향 미정 → 같은 층
    g = graph_from_labels(labels, depth, image_id="j")
    s = sp.support_stats(labels, g)
    layer0 = next(row for row in s["per_layer"] if row["layer"] == 0)
    assert layer0["num_pieces"] == 1 and layer0["num_pieces_J"] == 2
    assert layer0["isolated_F2"] == 1 and layer0["isolated_J"] == 2
    # 1 px 로 닿은 곳은 화소 중심 거리 1 만 더한다 (다리 길이를 작게 잰다 — 보수적)
    assert layer0["support_px_J"] == pytest.approx(layer0["support_px_F2"] + 1.0)

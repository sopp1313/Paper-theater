"""시트 연결성 (Y5-1) 과 같은 시트 강제 영역 (Y5-4 의 축소).

담당: 이예은 · 작업 항목: Y5-1, Y5-4. 화소 단위 판정과의 일치는 fixtures/v1 로 확인한다.
연결 기준 (J1-12): 재료 최소 폭 1 mm 이상으로 맞닿아야 이어진 것이다.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import label as label_components

from paper_theater.config import CFG
from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.adjacency import build_adjacency
from paper_theater.graph.connectivity import (
    Connectivity,
    anchored_from_labels,
    anchored_on_frame_ring,
    boundary,
    connectivity_from_graph,
    contract_connectivity,
    find_unanchored,
    forced_groups,
    frame_connectivity,
    restrict_connectivity,
    separator,
    unreachable,
)
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)

ONE_MM_PX = CFG.w_min_px
"""재료 최소 폭 w_min — 다리 실험의 1 mm [px] (≈ 6.92)."""


def conn_of(n: int, pairs, anchored) -> Connectivity:
    return Connectivity(frozenset(range(n)), frozenset(pairs), frozenset(anchored))


def graph_of(n: int, frame=(), areas=None) -> RegionGraph:
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        area = 10 if areas is None else areas[rid]
        g.add_vertex(Vertex(rid, 0.5, area, 0.4, 0.6, rid in frame))
    return g


# 0 - 1 - 2 - 3 한 줄과 떨어진 4 - 5
LINE = conn_of(6, [(0, 1), (1, 2), (2, 3), (4, 5)], [0, 4])


# ---------------------------------------------------------------------------
# Connectivity
# ---------------------------------------------------------------------------


def test_connectivity_rejects_bad_input():
    with pytest.raises(ValueError):
        conn_of(3, [(1, 0)], [0])  # a < b 가 아니다
    with pytest.raises(ValueError):
        conn_of(3, [(0, 5)], [0])  # 모르는 정점
    with pytest.raises(ValueError):
        conn_of(3, [(0, 1)], [7])


def test_neighbors_are_symmetric_and_sorted():
    assert LINE.neighbors == {0: (1,), 1: (0, 2), 2: (1, 3), 3: (2,), 4: (5,), 5: (4,)}


def test_from_graph_uses_every_adjacent_pair_and_touches_frame():
    g = graph_of(6, frame=(0, 3))
    g.add_edge(Edge(0, 1, 5.0, "adj", 5))
    g.add_edge(Edge(2, 1, 4.0, "adj", 4, deleted=True))  # 지운 간선도 맞닿아 있다
    g.add_undecided(Undecided(2, 3, "adj", 7))  # 방향 미정도 맞닿아 있다
    g.add_edge(Edge(0, 4, 0.001, "nonadj"))  # 비인접은 맞닿지 않았다
    g.add_undecided(Undecided(4, 5, "nonadj"))
    conn = connectivity_from_graph(g)
    assert conn.vertices == frozenset(range(6))
    assert conn.pairs == {(0, 1), (1, 2), (2, 3)}
    assert conn.anchored == {0, 3}
    assert connectivity_from_graph(g, anchored=[5]).anchored == {5}


def test_anchored_from_labels_band():
    labels = np.zeros((9, 9), np.int32)
    labels[2:7, 2:7] = 1  # 테두리에서 2 px
    labels[4, 4] = 2  # 테두리에서 4 px
    assert anchored_from_labels(labels, 0) == {0}
    assert anchored_from_labels(labels, 1.9) == {0}
    assert anchored_from_labels(labels, 2) == {0, 1}
    assert anchored_from_labels(labels, 4) == {0, 1, 2}
    with pytest.raises(ValueError):
        anchored_from_labels(labels, -1)
    with pytest.raises(ValueError):
        anchored_from_labels(labels[0], 1)


def test_from_graph_drops_contacts_narrower_than_the_minimum():
    g = graph_of(5, frame=(0,))
    g.add_edge(Edge(0, 1, 5.0, "adj", 7))
    g.add_edge(Edge(1, 2, 5.0, "adj", 6))  # 6 px — 6.92 px 에 못 미친다
    g.add_edge(Edge(3, 2, 4.0, "adj", 3, deleted=True))
    g.add_undecided(Undecided(3, 4, "adj", 20))
    assert connectivity_from_graph(g).pairs == {(0, 1), (1, 2), (2, 3), (3, 4)}
    narrow = connectivity_from_graph(g, min_contact_px=ONE_MM_PX)
    assert narrow.pairs == {(0, 1), (3, 4)}
    assert narrow.vertices == frozenset(range(5))  # 정점은 그대로, 이웃만 줄어든다
    assert connectivity_from_graph(g, min_contact_px=7).pairs == {(0, 1), (3, 4)}
    assert connectivity_from_graph(g, min_contact_px=7.5).pairs == {(3, 4)}
    with pytest.raises(ValueError):
        connectivity_from_graph(g, min_contact_px=-1)


def ring_map() -> np.ndarray:
    """12 × 12, 프레임 띠 1 px. 안쪽 경계선은 테두리 거리 1 인 10 × 10 고리 (36 화소) 다."""
    labels = np.zeros((12, 12), np.int32)
    labels[1:4, 1:4] = (
        1  # 왼쪽 위 모서리를 감싼다 — 위 변 3 + 왼쪽 변 2, 고리의 시작점에 걸친다
    )
    labels[1, 6] = labels[1, 8] = 2  # 위 변에 1 px 씩 두 군데 (합 2, 연속 1)
    labels[5:7, 10] = 3  # 오른쪽 변에 연속 2 px
    labels[0, 5] = 4  # 띠 안에만 있고 안쪽 경계선에는 닿지 않는다
    labels[6, 6] = 5  # 한가운데 — 프레임에서 멀다
    return labels


def test_frame_ring_counts_the_longest_continuous_run():
    labels = ring_map()
    ring = {"min_contact_px": 2, "band_px": 1}
    # 1: 모서리를 감싸 5 px 연속, 3: 2 px 연속, 0 (배경): 긴 구간. 2 는 합이 2 여도 연속은 1 이다
    assert anchored_on_frame_ring(labels, **ring) == {0, 1, 3}
    assert anchored_on_frame_ring(labels, min_contact_px=1, band_px=1) == {0, 1, 2, 3}
    # 띠 안에 화소가 있어도 (F2) 안쪽 경계선에 닿지 않으면 고정이 아니다
    assert 4 in anchored_from_labels(labels, 1)
    assert 4 not in anchored_on_frame_ring(labels, min_contact_px=1, band_px=1)


def test_frame_ring_is_a_loop_not_four_sides():
    labels = ring_map()
    # 영역 1 은 위 변에 3 px, 왼쪽 변에 2 px — 변마다 세면 3 이지만 고리로는 5 px 한 구간이다.
    # 고리를 펴는 시작점 (왼쪽 위 모서리) 에 걸쳐 있어도 둘로 쪼개지지 않는다
    assert 1 in anchored_on_frame_ring(labels, min_contact_px=5, band_px=1)
    assert 1 not in anchored_on_frame_ring(labels, min_contact_px=6, band_px=1)
    # 다른 세 모서리도 마찬가지 (오른쪽 아래를 감싸는 영역)
    labels[8:11, 8:11] = 6
    assert 6 in anchored_on_frame_ring(labels, min_contact_px=5, band_px=1)
    assert 6 not in anchored_on_frame_ring(labels, min_contact_px=6, band_px=1)


def test_frame_ring_edge_cases():
    full = np.full(
        (8, 8), 7, np.int32
    )  # 한 영역이 고리를 다 차지한다 — 고리 전체가 한 구간
    assert anchored_on_frame_ring(full, min_contact_px=3, band_px=1) == {7}
    assert anchored_on_frame_ring(full, min_contact_px=20, band_px=1) == {
        7
    }  # 고리 = 20 화소
    assert anchored_on_frame_ring(full, min_contact_px=21, band_px=1) == set()
    # 띠 폭은 올림해서 화소 줄을 고른다 (0.5 px 띠 → 테두리 거리 1 인 줄)
    labels = ring_map()
    assert anchored_on_frame_ring(labels, min_contact_px=2, band_px=0.5) == {0, 1, 3}
    assert 4 in anchored_on_frame_ring(
        labels, min_contact_px=1, band_px=0
    )  # 띠가 없으면 테두리
    with pytest.raises(ValueError):
        anchored_on_frame_ring(
            full, min_contact_px=3, band_px=4
        )  # 안쪽에 남는 것이 없다
    with pytest.raises(ValueError):
        anchored_on_frame_ring(full, min_contact_px=0, band_px=1)
    with pytest.raises(ValueError):
        anchored_on_frame_ring(full, min_contact_px=3, band_px=-1)
    with pytest.raises(ValueError):
        anchored_on_frame_ring(full[0], min_contact_px=3, band_px=1)


def test_frame_connectivity_uses_one_width_for_both():
    labels = ring_map()
    g = graph_of(6)
    g.add_edge(Edge(0, 1, 5.0, "adj", 10))
    g.add_edge(Edge(0, 3, 5.0, "adj", 2))
    g.add_undecided(Undecided(0, 5, "adj", 4))
    conn = frame_connectivity(g, labels, min_contact_px=3, band_px=1)
    assert conn.pairs == {(0, 1), (0, 5)}  # 2 px 로 닿은 (0, 3) 은 빠진다
    assert conn.anchored == {0, 1}  # 3 은 고리에 2 px 만 닿는다
    assert unreachable(conn) == [
        2,
        3,
        4,
    ]  # 좁게만 닿은 영역은 어떤 배정으로도 이어지지 않는다
    with pytest.raises(ValueError):
        frame_connectivity(
            graph_of(4), labels, min_contact_px=3, band_px=1
        )  # 영역이 다르다


def test_find_unanchored_per_sheet():
    # 한 시트에 모두 — 두 줄 다 고정 영역이 있다
    assert find_unanchored(dict.fromkeys(range(6), 0), LINE) == []
    # 2, 3 을 뒤 시트로 — 고정 영역 0 과 끊긴다
    sheet = {0: 0, 1: 0, 2: 1, 3: 1, 4: 0, 5: 0}
    assert find_unanchored(sheet, LINE) == [(2, 3)]
    # 1 만 빼면 앞 시트의 2, 3 과 뒤 시트의 1 이 각각 끊긴다 (시트 번호 순)
    sheet = {0: 0, 1: 1, 2: 0, 3: 0, 4: 0, 5: 0}
    assert find_unanchored(sheet, LINE) == [(2, 3), (1,)]
    # 고정 영역 혼자 있는 시트는 괜찮다
    assert find_unanchored({0: 2, 1: 0, 2: 0, 3: 0, 4: 0, 5: 0}, LINE) == [(1, 2, 3)]
    with pytest.raises(ValueError):
        find_unanchored({0: 0}, LINE)


def test_boundary_is_outside_neighbours():
    assert boundary((2, 3), LINE) == (1,)
    assert boundary((1,), LINE) == (0, 2)
    assert boundary((4, 5), LINE) == ()


def test_unreachable_lists_components_without_anchor():
    assert unreachable(LINE) == []
    assert unreachable(conn_of(6, LINE.pairs, [0])) == [4, 5]
    assert unreachable(conn_of(3, [], [])) == [0, 1, 2]


def test_contract_folds_groups_to_smallest_id():
    out = contract_connectivity(LINE, [(2, 1), (5, 4)])
    assert out.vertices == {0, 1, 3, 4}
    assert out.pairs == {(0, 1), (1, 3)}  # (1, 2) 와 (4, 5) 는 그룹 안이라 없어진다
    assert out.anchored == {0, 4}  # 5 는 고정이 아니지만 4 가 고정이다
    assert contract_connectivity(LINE, []) == LINE
    with pytest.raises(ValueError):
        contract_connectivity(LINE, [(1, 2), (2, 3)])
    with pytest.raises(ValueError):
        contract_connectivity(LINE, [(1, 9)])


def test_contract_matches_contracted_graph_vertices():
    g = graph_of(5, frame=(0,))
    for u, v in ((0, 1), (1, 2), (2, 0), (2, 3)):
        g.add_edge(Edge(u, v, 10.0, "adj", 10))
    resolved, res = resolve_cycles(g, "all")
    small = contract_merge_groups(resolved, res.merge_groups)
    conn = contract_connectivity(connectivity_from_graph(g), res.merge_groups)
    assert conn.vertices == {v.region_id for v in small.vertices}


def test_restrict_keeps_inner_pairs_only():
    out = restrict_connectivity(LINE, [0, 1, 3, 4])
    assert (out.vertices, out.pairs, out.anchored) == ({0, 1, 3, 4}, {(0, 1)}, {0, 4})
    with pytest.raises(ValueError):
        restrict_connectivity(LINE, [0, 9])


def test_separator_keeps_only_the_anchor_side():
    # 0 (고정) — 1 — 2 — 3. {1} 의 바깥 이웃은 0, 2 지만 2 쪽으로는 고정 영역에 닿지 못한다
    line = conn_of(4, [(0, 1), (1, 2), (2, 3)], [0])
    assert boundary((1,), line) == (0, 2)
    assert separator((1,), line) == (0,)
    assert separator((2, 3), line) == (1,)
    # 양 끝이 고정이면 2 쪽도 프레임으로 가는 길이다
    both = conn_of(4, [(0, 1), (1, 2), (2, 3)], [0, 3])
    assert separator((1,), both) == (0, 2)
    with pytest.raises(ValueError):
        separator((0, 1), line)  # 고정 영역이 든 집합


# ---------------------------------------------------------------------------
# 같은 시트 강제 영역
# ---------------------------------------------------------------------------


def test_forced_groups_gate_rule():
    # 0 (고정) — 1 — 2 한 줄: 2 는 1 을, 1 은 0 을 지나야만 프레임에 닿는다
    assert forced_groups(conn_of(3, [(0, 1), (1, 2)], [0])) == [(0, 1, 2)]
    # 양 끝이 고정이면 가운데는 어느 쪽으로든 갈 수 있어 묶이지 않는다
    assert forced_groups(conn_of(3, [(0, 1), (1, 2)], [0, 2])) == []
    # 3 이 1 에만 붙어 있으면 (둘러싸인 영역) 1 과 묶인다. 1 자신은 양쪽으로 갈 수 있다
    hole = conn_of(4, [(0, 1), (1, 2), (1, 3)], [0, 2])
    assert forced_groups(hole) == [(1, 3)]
    # 모두 고정이면 묶을 것이 없다
    assert forced_groups(conn_of(3, [(0, 1), (1, 2)], [0, 1, 2])) == []
    # 고정 영역이 하나뿐이면 모든 길이 그 영역을 지나므로 전부 한 시트다
    ring = conn_of(4, [(0, 1), (1, 2), (2, 3), (0, 3)], [0])
    assert forced_groups(ring) == [(0, 1, 2, 3)]
    # 고리에서 마주 보는 둘이 고정이면 나머지는 두 길이 있어 묶이지 않는다
    assert forced_groups(conn_of(4, ring.pairs, [0, 2])) == []


def test_forced_groups_are_connected_chunks():
    # 관문이 줄줄이 이어지면 머리까지 한 묶음이다: 0 (고정) — 1 — 2, 그리고 2 에 둘러싸인 3
    tail = conn_of(5, [(0, 1), (1, 2), (2, 3), (0, 4)], [0, 4])
    assert forced_groups(tail) == [(0, 1, 2, 3)]
    # 묶음은 맞닿은 영역들로 이어져 있다 — 접어도 조각 판정이 같다
    hole = conn_of(5, [(0, 1), (1, 2), (1, 3), (2, 4)], [0, 2])
    for members in forced_groups(hole):
        inner = restrict_connectivity(hole, members)
        assert len(find_unanchored(dict.fromkeys(members, 0), inner)) <= 1
    assert forced_groups(hole) == [(1, 3), (2, 4)]


def test_forced_groups_errors_and_contraction():
    with pytest.raises(ValueError):
        forced_groups(conn_of(3, [(0, 1)], [0]))  # 2 는 프레임에 닿을 수 없다
    hole = conn_of(4, [(0, 1), (1, 2), (1, 3)], [0, 2])
    small = contract_connectivity(hole, forced_groups(hole))
    assert small.vertices == {0, 1, 2}
    assert forced_groups(small) == []  # 한 번 접으면 더 묶을 것이 없다


# ---------------------------------------------------------------------------
# 화소 단위 판정과의 일치 — fixtures/v1
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_region_level_connectivity_matches_pixels_on_fixtures(image_id):
    fx = load_fixture_v1(image_id, "adj")
    conn = connectivity_from_graph(fx.graph)
    adjacency = build_adjacency(fx.labels)
    # 영역 그래프의 인접 쌍 = 라벨맵의 4-이웃 인접 쌍, touches_frame = 테두리에 닿은 영역
    assert conn.pairs == set(adjacency.pairs)
    assert conn.anchored == anchored_from_labels(fx.labels, 0)
    assert conn.anchored <= anchored_from_labels(fx.labels)  # F2 는 F1 을 포함한다
    # 영역마다 4-연결 한 덩어리 — 영역 단위 판정이 화소 단위와 같아지는 전제
    for rid in conn.vertices:
        assert label_components(fx.labels == rid, structure=_CROSS)[1] == 1
    # 그래서 시트별 「프레임에 닿지 않는 조각」 수가 화소로 센 것과 같다
    by_pixels = 0
    for k in set(fx.sheet.values()):
        members = [rid for rid, s in fx.sheet.items() if s == k]
        pieces, n = label_components(np.isin(fx.labels, members), structure=_CROSS)
        border = np.concatenate([pieces[0], pieces[-1], pieces[:, 0], pieces[:, -1]])
        by_pixels += n - len(set(border.tolist()) - {0})
    assert len(find_unanchored(fx.sheet, conn)) == by_pixels


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_frame_connectivity_on_fixtures(image_id):
    """확정 기준 (1 mm, 띠 안쪽 경계선) 은 예전 기준보다 좁고, 그래도 모든 영역이 프레임에 닿을 길이 있다."""
    fx = load_fixture_v1(image_id, "all")
    loose = connectivity_from_graph(
        fx.graph, anchored_from_labels(fx.labels)
    )  # F2, 1 px
    conn = frame_connectivity(fx.graph, fx.labels, min_contact_px=ONE_MM_PX)
    assert conn.vertices == loose.vertices
    assert conn.pairs <= loose.pairs
    assert conn.anchored <= loose.anchored
    assert len(conn.anchored) >= 2
    assert unreachable(conn) == []
    # 빠진 쌍은 모두 경계 길이가 7 px 미만이다
    lengths = {(min(e.u, e.v), max(e.u, e.v)): e.boundary_len for e in fx.graph.edges}
    lengths |= {(p.a, p.b): p.boundary_len for p in fx.graph.undecided}
    assert all(lengths[pair] < ONE_MM_PX for pair in loose.pairs - conn.pairs)
    assert all(lengths[pair] >= ONE_MM_PX for pair in conn.pairs)


def test_frame_connectivity_defaults_to_w_min():
    fx = load_fixture_v1("p054_portrait_cc0", "all")
    assert frame_connectivity(fx.graph, fx.labels) == frame_connectivity(
        fx.graph, fx.labels, min_contact_px=CFG.w_min_px
    )
    assert anchored_on_frame_ring(fx.labels) == anchored_on_frame_ring(
        fx.labels, min_contact_px=CFG.w_min_px, band_px=CFG.w_f_px
    )


def test_frame_connectivity_fixture_counts():
    """고정 영역 수 스냅샷 — 기준이나 고리 순서가 바뀌면 여기서 드러난다."""
    counts = {}
    for image_id in JUDGED_SAMPLE:
        fx = load_fixture_v1(image_id, "all")
        conn = frame_connectivity(fx.graph, fx.labels, min_contact_px=ONE_MM_PX)
        counts[image_id[:4]] = (len(conn.pairs), len(conn.anchored))
    assert counts == {
        "p021": (64, 19),
        "p023": (138, 19),
        "p025": (171, 27),
        "p029": (159, 23),
        "p035": (55, 13),
        "p039": (117, 26),
        "p041": (163, 27),
        "p046": (227, 27),
        "p049": (71, 18),
        "p054": (51, 9),
    }

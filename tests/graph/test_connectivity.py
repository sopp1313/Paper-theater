"""시트 연결성 (Y5-1) 과 같은 시트 강제 영역 (Y5-4 의 축소).

담당: 이예은 · 작업 항목: Y5-1, Y5-4. 화소 단위 판정과의 일치는 fixtures/v1 로 확인한다.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.ndimage import label as label_components

from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.adjacency import build_adjacency
from paper_theater.graph.connectivity import (
    Connectivity,
    anchored_from_labels,
    boundary,
    connectivity_from_graph,
    contract_connectivity,
    find_unanchored,
    forced_groups,
    restrict_connectivity,
    separator,
    unreachable,
)
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)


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

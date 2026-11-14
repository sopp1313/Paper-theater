"""graph_after_split — 분할 뒤 그래프 갱신."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from scipy import ndimage

from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.graph.split_graph import graph_after_split
from paper_theater.graph.structures import RegionGraph
from paper_theater.io.fixtures import FIXTURE_V1_DIR, load_fixture_v1
from paper_theater.metrics.seam_length import seam_length


def _with_split_from(g: RegionGraph, pieces, root: int) -> RegionGraph:
    """g 에서 조각들의 split_from 만 채운 사본."""
    out = RegionGraph(g.width, g.height, g.image_id)
    for v in g.vertices:
        out.add_vertex(dataclasses.replace(v, split_from=root) if v.region_id in pieces else v)
    for e in g.edges:
        out.add_edge(e)
    for p in g.undecided:
        out.add_undecided(p)
    return out


def _drop_distance_outside(g: RegionGraph, pieces) -> RegionGraph:
    """조각과 닿지 않는 간선의 distance_px 를 지운 사본.

    fixtures/v1 은 #171 (비인접 간선 distance_px) 전에 만들어 기존 간선에 distance_px 가 없다.
    graph_after_split 은 조각과 닿지 않는 간선을 g 에서 그대로 옮기므로, 다시 만든 그래프와는
    그 간선들의 distance_px 만 다르다. 조각의 간선은 새로 만들므로 그대로 비교한다.
    """
    out = RegionGraph(g.width, g.height, g.image_id)
    for v in g.vertices:
        out.add_vertex(v)
    for e in g.edges:
        out.add_edge(e if pieces & {e.u, e.v} else dataclasses.replace(e, distance_px=None))
    for p in g.undecided:
        out.add_undecided(p)
    return out


def _assert_same(a: RegionGraph, b: RegionGraph) -> None:
    assert (a.width, a.height, a.image_id) == (b.width, b.height, b.image_id)
    assert a.vertices == b.vertices
    assert a.edges == b.edges
    assert a.undecided == b.undecided


def _cut_in_two(labels: np.ndarray, rid: int) -> np.ndarray | None:
    """rid 를 세로선으로 둘로 자른 라벨맵. 두 쪽이 각각 4-연결 한 덩어리가 아니면 None."""
    mask = labels == rid
    cols = np.nonzero(mask)[1]
    right = mask.copy()
    right[:, : int(np.median(cols))] = False
    left = mask & ~right
    for half in (left, right):
        if not half.any() or ndimage.label(half)[1] != 1:
            return None
    out = labels.copy()
    out[right] = labels.max() + 1
    return out


def _toy():
    """0: 왼쪽 배경 (멂), 1: 가운데 막대 (위는 가깝고 아래는 멂), 2: 오른쪽, 3: 떨어진 작은 칸."""
    labels = np.zeros((40, 40), np.int32)
    labels[:, 20:] = 2
    labels[5:35, 12:24] = 1
    labels[2:6, 30:34] = 3
    depth = np.full(labels.shape, 0.8, np.float32)
    depth[labels == 2] = 0.6
    depth[labels == 3] = 0.1
    depth[5:20, 12:24] = 0.2
    depth[20:35, 12:24] = 0.7
    return labels, depth


def _toy_split(labels):
    out = labels.copy()
    out[20:35, 12:24] = labels.max() + 1
    return out


def test_toy_matches_full_rebuild():
    labels, depth = _toy()
    g = graph_from_labels(labels, depth, image_id="toy")
    new = _toy_split(labels)
    got = graph_after_split(g, new, depth, 1)
    want = _with_split_from(graph_from_labels(new, depth, image_id="toy"), {1, 4}, 1)
    _assert_same(got, want)
    # 조각 사이에도 간선이 생긴다 (위 조각이 앞)
    assert got.nx.has_edge(1, 4)


def test_input_graph_is_not_changed():
    labels, depth = _toy()
    g = graph_from_labels(labels, depth, image_id="toy")
    before = (g.vertices, g.edges, g.undecided)
    graph_after_split(g, _toy_split(labels), depth, 1)
    assert (g.vertices, g.edges, g.undecided) == before


@pytest.mark.parametrize("image_id", ["p054_portrait_cc0", "p049_object_cc0"])
def test_fixture_matches_full_rebuild(image_id):
    fx = load_fixture_v1(image_id, "all")
    depth = np.load(FIXTURE_V1_DIR / image_id / "depth.npz")["depth"]
    by_area = sorted(fx.graph.vertices, key=lambda v: -v.area)
    rid, new = next(
        (v.region_id, cut)
        for v in by_area
        if (cut := _cut_in_two(fx.labels, v.region_id)) is not None
    )
    got = graph_after_split(fx.graph, new, depth, rid)
    piece = int(new.max())
    want = _with_split_from(graph_from_labels(new, depth, image_id=image_id), {rid, piece}, rid)
    _assert_same(got, _drop_distance_outside(want, {rid, piece}))
    # 조각의 비인접 간선은 distance_px 를 새로 잰다 (#171 배치 후 재검사가 쓴다)
    piece_nonadj = [e for e in got.edges if e.type == "nonadj" and {rid, piece} & {e.u, e.v}]
    assert piece_nonadj and all(e.distance_px is not None for e in piece_nonadj)


def test_deleted_edges_elsewhere_are_kept_and_old_ones_on_the_region_are_dropped():
    labels, depth = _toy()
    base = graph_from_labels(labels, depth, image_id="toy")
    g = RegionGraph(base.width, base.height, base.image_id)
    for v in base.vertices:
        g.add_vertex(v)
    for e in base.edges:
        g.add_edge(dataclasses.replace(e, deleted=True))  # 순환 처리가 전부 지웠다고 치자
    got = graph_after_split(g, _toy_split(labels), depth, 1)
    for e in got.edges:
        touches = {e.u, e.v} & {1, 4}
        assert e.deleted is not bool(touches)


def test_second_split_keeps_the_first_origin():
    labels, depth = _toy()
    g1 = graph_after_split(
        graph_from_labels(labels, depth, image_id="toy"), _toy_split(labels), depth, 1
    )
    labels2 = _toy_split(labels)
    labels2[20:35, 18:24] = 5  # 조각 4 를 다시 자른다
    g2 = graph_after_split(g1, labels2, depth, 4)
    assert {v.region_id: v.split_from for v in g2.vertices if v.split_from is not None} == {
        1: 1,
        4: 1,
        5: 1,
    }


def test_cut_line_is_counted_as_a_seam():
    labels, depth = _toy()
    g = graph_after_split(
        graph_from_labels(labels, depth, image_id="toy"), _toy_split(labels), depth, 1
    )
    apart = {v.region_id: 0 for v in g.vertices} | {4: 1}
    together = {v.region_id: 0 for v in g.vertices}
    assert seam_length(g, apart).seam_px > seam_length(g, together).seam_px


def test_nonadjacent_can_be_left_out():
    labels, depth = _toy()
    g = graph_from_labels(labels, depth, image_id="toy", nonadjacent=False)
    new = _toy_split(labels)
    got = graph_after_split(g, new, depth, 1, nonadjacent=False)
    want = graph_from_labels(new, depth, image_id="toy", nonadjacent=False)
    _assert_same(got, _with_split_from(want, {1, 4}, 1))


def test_rejects_labels_without_a_new_piece():
    labels, depth = _toy()
    g = graph_from_labels(labels, depth, image_id="toy")
    with pytest.raises(ValueError, match="새 라벨"):
        graph_after_split(g, labels, depth, 1)


def test_rejects_labels_that_changed_another_region():
    labels, depth = _toy()
    g = graph_from_labels(labels, depth, image_id="toy")
    new = _toy_split(labels)
    new[0, 0] = 2  # 배경 화소 하나가 다른 영역으로
    with pytest.raises(ValueError, match="영역 0"):
        graph_after_split(g, new, depth, 1)


def test_rejects_unknown_region_and_wrong_shapes():
    labels, depth = _toy()
    g = graph_from_labels(labels, depth, image_id="toy")
    new = _toy_split(labels)
    with pytest.raises(ValueError, match="그래프에 없다"):
        graph_after_split(g, new, depth, 9)
    with pytest.raises(ValueError, match="그래프 크기"):
        graph_after_split(g, new[:-1], depth[:-1], 1)
    with pytest.raises(ValueError, match="깊이맵"):
        graph_after_split(g, new, depth[:, :-1], 1)
    with pytest.raises(ValueError, match="정수"):
        graph_after_split(g, new.astype(np.float32), depth, 1)


def test_other_edges_are_copied_as_is():
    labels, depth = _toy()
    g = graph_from_labels(labels, depth, image_id="toy")
    got = graph_after_split(g, _toy_split(labels), depth, 1)
    kept = [e for e in g.edges if 1 not in (e.u, e.v)]
    assert kept
    assert kept == [e for e in got.edges if not {e.u, e.v} & {1, 4}]

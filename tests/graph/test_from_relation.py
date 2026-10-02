from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph import structures
from paper_theater.graph.adjacency import boundary_pixels, build_adjacency
from paper_theater.graph.from_relation import (
    DepthConventionError,
    edge_weight,
    from_relation,
    graph_from_labels,
    vertices_from_labels,
)
from paper_theater.graph.structures import Edge, Undecided, Vertex
from paper_theater.io import schema


def vertex(rid: int) -> Vertex:
    return Vertex(rid, 0.5, 10, 0.0, 1.0, False)


def rel(a, b, direction, kind="adjacent", conf=0.4, ma=0.2, mb=0.6, length=7):
    """relation.py _edge 와 같은 모양의 간선 dict."""
    return {
        "a": a,
        "b": b,
        "direction": direction,
        "kind": kind,
        "confidence": conf,
        "band_median_a": ma,
        "band_median_b": mb,
        "band_px_a": 3,
        "band_px_b": 3,
        "features": {
            "depth_diff": None if ma is None else abs(ma - mb),
            "boundary_len_px": length,
            "depth_uncertainty": None,
            "t_junction": None,
        },
    }


def build(edges, n=4, **kw):
    return from_relation(
        edges, [vertex(i) for i in range(n)], image_id="img", width=8, height=8, **kw
    )


def test_plus_one_keeps_a_in_front():
    g = build([rel(0, 1, 1, ma=0.2, mb=0.6)])
    assert g.edges == [Edge(0, 1, 7 * 0.4, "adj", 7, confidence=0.4)]


def test_minus_one_flips_to_b_in_front():
    g = build([rel(0, 1, -1, ma=0.6, mb=0.2)])
    assert g.edges == [Edge(1, 0, 7 * 0.4, "adj", 7, confidence=0.4)]


def test_zero_goes_to_undecided():
    g = build([rel(0, 1, 0, conf=None, ma=None, mb=None, length=5)])
    assert g.edges == []
    assert g.undecided == [Undecided(0, 1, "adj", 5, None)]
    assert g.nx.number_of_edges() == 0


def test_zero_with_a_greater_than_b_is_normalized():
    g = build([rel(2, 0, 0, conf=0.1, ma=0.3, mb=0.3, length=5)])
    assert g.undecided == [Undecided(0, 2, "adj", 5, 0.1)]


@pytest.mark.parametrize(
    "direction, ma, mb, expected",
    [(1, 0.2, 0.6, (2, 0)), (-1, 0.6, 0.2, (0, 2))],
)
def test_plus_minus_one_with_a_greater_than_b_keeps_input_order(direction, ma, mb, expected):
    # a=2, b=0 그대로 해석한다: +1 이면 2 가 앞, -1 이면 0 이 앞
    g = build([rel(2, 0, direction, ma=ma, mb=mb)])
    assert [(e.u, e.v) for e in g.edges] == [expected]


def test_nonadjacent_maps_to_nonadj_without_boundary_len():
    # relation 의 nonadjacent 는 boundary_len_px = 0, confidence = None 이다
    g = build([rel(0, 2, 1, kind="nonadjacent", conf=None, length=0)])
    (e,) = g.edges
    assert (e.u, e.v, e.type, e.boundary_len, e.confidence) == (0, 2, "nonadj", None, None)
    assert e.w == pytest.approx(1e-3 * 0.4)  # ε·|Δd|, band_median 0.2 / 0.6


def test_nonadjacent_undecided():
    g = build([rel(1, 3, 0, kind="nonadjacent", conf=None, ma=0.5, mb=0.5, length=0)])
    assert g.undecided == [Undecided(1, 3, "nonadj", None, None)]


# ---------------------------------------------------------------------------
# 간선 가중치 w (2026-09-30 확정)
# ---------------------------------------------------------------------------


def build_depths(edges, depths):
    """정점마다 depth_repr 이 다른 그래프. depths 는 region_id 순서."""
    vs = [Vertex(i, d, 10, 0.0, 1.0, False) for i, d in enumerate(depths)]
    return from_relation(edges, vs, image_id="img", width=8, height=8)


def test_adjacent_w_is_boundary_len_times_confidence():
    g = build([rel(0, 1, 1, conf=0.87, length=340)])
    assert g.edges[0].w == pytest.approx(340 * 0.87)
    assert g.edges[0].confidence == 0.87


def test_adjacent_without_confidence_uses_eps_times_depth_repr_diff(caplog):
    # band_median (0.2, 0.6) 이 아니라 depth_repr (0.1, 0.7) 차를 쓴다
    edges = [rel(0, 1, 1, conf=None, ma=0.2, mb=0.6, length=7), rel(1, 2, 1, conf=0.5)]
    with caplog.at_level("WARNING", logger="paper_theater.graph.from_relation"):
        g = build_depths(edges, [0.1, 0.7, 0.9])
    assert g.edges[0].w == pytest.approx(1e-3 * 0.6)
    assert g.edges[0].confidence is None
    assert g.edges[1].w == pytest.approx(7 * 0.5)
    assert "인접 간선 1개" in caplog.text


def test_no_warning_when_all_adjacent_have_confidence(caplog):
    with caplog.at_level("WARNING", logger="paper_theater.graph.from_relation"):
        build([rel(0, 1, 1)])
    assert caplog.text == ""


def test_nonadjacent_w_is_eps_times_band_median_diff():
    # 비인접의 band_median 은 영역 전체 중앙값이다. depth_repr 보다 먼저 쓴다
    edge = rel(0, 2, 1, kind="nonadjacent", conf=None, ma=0.2, mb=0.9, length=0)
    g = build_depths([edge], [0.3, 0.5, 0.6])
    assert g.edges[0].w == pytest.approx(1e-3 * 0.7)


def test_nonadjacent_without_band_median_falls_back_to_depth_repr():
    edge = rel(0, 2, 1, kind="nonadjacent", conf=None, length=0)
    edge["band_median_a"] = edge["band_median_b"] = None
    w = edge_weight(edge, "nonadj", None, {0: 0.3, 2: 0.8})
    assert w == pytest.approx(1e-3 * 0.5)


def test_eps_comes_from_config():
    from paper_theater.config import CFG

    assert CFG.optimization.edge_weight_eps == 1e-3
    edge = rel(0, 2, 1, kind="nonadjacent", conf=None, ma=0.2, mb=0.6, length=0)
    assert edge_weight(edge, "nonadj", None, {}, eps=0.5) == pytest.approx(0.5 * 0.4)


def test_nonadjacent_w_is_smaller_than_adjacent_in_usual_case():
    # 깊이 차가 [0,1] 전체여도 비인접 w ≤ ε = 1e-3. 인접은 짧고 신뢰도가 낮아도 그보다 크다
    edges = [
        rel(0, 1, 1, conf=0.05, ma=0.1, mb=0.2, length=5),
        rel(0, 2, 1, kind="nonadjacent", conf=None, ma=0.0, mb=1.0, length=0),
    ]
    g = build_depths(edges, [0.0, 0.2, 1.0])
    adj, non = g.edges
    assert (adj.type, non.type) == ("adj", "nonadj")
    assert non.w < adj.w


def test_toy_graph_weights_follow_definition():
    labels = np.load(_FIX / "toy_labels.npy")
    depth = np.load(_FIX / "toy_depth.npy")
    g = graph_from_labels(labels, depth, image_id="toy")
    rep = {v.region_id: v.depth_repr for v in g.vertices}
    for e in g.edges:
        if e.type == "adj":
            assert e.w == pytest.approx(e.boundary_len * e.confidence)
        else:
            assert e.w == pytest.approx(1e-3 * abs(rep[e.u] - rep[e.v]), abs=1e-8)
    assert max(e.w for e in g.edges if e.type == "nonadj") < min(
        e.w for e in g.edges if e.type == "adj"
    )


@pytest.mark.parametrize(
    "edge, match",
    [
        (rel(0, 1, 1, kind="adj"), "kind"),
        (rel(0, 1, 2), "direction"),
        (rel(0, 1, 1, length=0), "boundary_len"),
        (rel(0, 1, 1, ma=None, mb=None), "median"),
    ],
)
def test_invalid_relation_edges(edge, match):
    with pytest.raises(ValueError, match=match):
        build([edge])


def test_same_pair_twice_rejected():
    with pytest.raises(ValueError):
        build([rel(0, 1, 1), rel(0, 1, -1, kind="nonadjacent", ma=0.6, mb=0.2, length=0)])


def test_direction_disagreeing_with_depth_is_caught():
    # +1 (a 앞) 이라면서 a 가 더 멀다
    with pytest.raises(DepthConventionError):
        build([rel(0, 1, 1, ma=0.6, mb=0.2)])


# ---------------------------------------------------------------------------
# 실제 relation 출력
# ---------------------------------------------------------------------------


def toy_scene():
    """0 은 가깝고 1 은 멀고 2 는 중간. 3 은 2 와 깊이가 같아 방향 미정."""
    labels = np.array(
        [
            [0, 0, 1, 1],
            [0, 0, 1, 1],
            [2, 2, 3, 3],
            [2, 2, 3, 3],
        ],
        np.int32,
    )
    depth = np.choose(labels, [0.1, 0.5, 0.3, 0.3]).astype(np.float32)
    return labels, depth


def relation_graph():
    from paper_theater.pixel.relation import adjacent_edges

    labels, depth = toy_scene()
    boundary = {
        f"{u}-{v}": np.unique(np.concatenate([c[:, :2], c[:, 2:]]), axis=0).astype(np.int64)
        for (u, v), c in boundary_pixels(labels).items()
    }
    edges = adjacent_edges(labels, depth, boundary, band=1)
    stats = build_adjacency(labels).stats
    vertices = []
    for rid, s in stats.items():
        d = depth[labels == rid]
        vertices.append(
            Vertex(rid, float(np.median(d)), s.area, float(d.min()), float(d.max()), s.touches_frame)
        )
    return edges, vertices


def test_real_relation_output_converts():
    edges, vertices = relation_graph()
    g = from_relation(edges, vertices, image_id="toy", width=4, height=4)
    assert [(e.u, e.v, e.type) for e in g.edges] == [
        (0, 1, "adj"),
        (0, 2, "adj"),
        (3, 1, "adj"),  # 1 과 2 는 대각선으로만 닿아 4-인접이 아니다
    ]
    assert [(p.a, p.b) for p in g.undecided] == [(2, 3)]
    # 스키마 1.1 로 왕복까지 된다
    g2 = schema.from_dict(schema.to_dict(g))
    assert g2.edges == g.edges and g2.undecided == g.undecided


def test_depth_convention_mismatch_is_caught(monkeypatch):
    """graph 쪽 규약만 바뀌면 변환기가 relation 과의 불일치를 잡아 멈춘다.

    DEPTH_LARGER_IS_FARTHER 는 스위치가 아니라 depth.npz 규약이다. 이 테스트는
    규약이 한쪽에서만 바뀌는 사고를 흉내 낸다.
    """
    edges, vertices = relation_graph()
    monkeypatch.setattr(structures, "DEPTH_LARGER_IS_FARTHER", False)
    with pytest.raises(DepthConventionError, match="DEPTH_LARGER_IS_FARTHER=False"):
        from_relation(edges, vertices, image_id="toy", width=4, height=4)


# ---------------------------------------------------------------------------
# 라벨맵 → 정점
# ---------------------------------------------------------------------------

_FIX = Path(__file__).resolve().parents[1] / "fixtures"


def test_vertices_from_labels_match_toy_expected():
    labels = np.load(_FIX / "toy_labels.npy")
    depth = np.load(_FIX / "toy_depth.npy")
    expected = json.loads((_FIX / "toy_expected.json").read_text(encoding="utf-8"))["regions"]
    vs = vertices_from_labels(labels, depth)
    assert [v.region_id for v in vs] == [r["id"] for r in expected]
    for v, r in zip(vs, expected):
        assert v.area == r["area_px"]
        assert v.touches_frame == r["touches_image_border"]
        assert v.depth_repr == pytest.approx(r["depth_median"], abs=1e-5)
        assert v.depth_min == pytest.approx(r["depth_p10"], abs=1e-5)
        assert v.depth_max == pytest.approx(r["depth_p90"], abs=1e-5)
        # 내부 깊이 범위 (Y2-5) 가 p90 - p10 이다
        assert v.depth_max - v.depth_min == pytest.approx(r["depth_range"], abs=2e-5)


def test_vertices_from_labels_handle_flat_regions():
    # 깊이가 한 값뿐인 영역도 depth_min <= depth_repr <= depth_max 를 지킨다
    labels = np.array([[0, 0, 1, 1]] * 2, dtype=np.int32)
    depth = np.full(labels.shape, 0.123456789, dtype=np.float32)
    vs = vertices_from_labels(labels, depth)
    assert [(v.area, v.depth_min == v.depth_repr == v.depth_max) for v in vs] == [
        (4, True),
        (4, True),
    ]

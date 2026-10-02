from __future__ import annotations

import copy

import jsonschema
import pytest

from paper_theater.graph import structures
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex, is_in_front
from paper_theater.io import schema


def make_vertex(rid: int, **kw) -> Vertex:
    args = dict(
        region_id=rid, depth_repr=2.0, area=100, depth_min=1.0, depth_max=3.0,
        touches_frame=False,
    )
    args.update(kw)
    return Vertex(**args)


def make_graph() -> RegionGraph:
    g = RegionGraph(1920, 1080, "img_0001")
    for rid, d in [(5, 1.0), (2, 2.0), (9, 3.0)]:
        g.add_vertex(make_vertex(rid, depth_repr=d))
    g.add_edge(Edge(5, 2, 0.87, "adj", 340))
    g.add_edge(Edge(2, 9, 0.5, "adj", 12))
    g.add_edge(Edge(5, 9, 0.3, "nonadj"))
    return g


def test_dict_roundtrip():
    g = make_graph()
    g2 = schema.from_dict(schema.to_dict(g))
    assert g2.vertices == g.vertices
    assert g2.edges == g.edges
    assert (g2.width, g2.height) == (g.width, g.height)


def test_dump_load_roundtrip(tmp_path):
    g = make_graph()
    p = tmp_path / "g.json"
    schema.dump(g, p)
    g2 = schema.load(p)
    assert g2.vertices == g.vertices
    assert g2.edges == g.edges
    assert (g2.width, g2.height) == (g.width, g.height)


@pytest.mark.parametrize(
    "kw",
    [
        dict(region_id=-1),
        dict(area=0),
        dict(depth_min=4.0, depth_max=3.0, depth_repr=3.5),
        dict(depth_repr=3.5),
    ],
)
def test_vertex_validation(kw):
    with pytest.raises(ValueError):
        make_vertex(0, **kw)


@pytest.mark.parametrize(
    "args",
    [
        (1, 1, 0.5, "adj", 10),
        (0, 1, float("nan"), "adj", 10),
        (0, 1, -0.1, "adj", 10),
        (0, 1, 0.5, "adj", None),
        (0, 1, 0.5, "adj", 0),
        (0, 1, 0.5, "nonadj", 10),
    ],
)
def test_edge_validation(args):
    with pytest.raises(ValueError):
        Edge(*args)


def test_edge_w_has_no_upper_bound():
    # w 는 px 단위 순환 해소 비용 (2026-09-30). 경계 340px × 신뢰도 0.87
    assert Edge(0, 1, 340 * 0.87, "adj", 340, confidence=0.87).w == pytest.approx(295.8)


def test_add_vertex_duplicate():
    g = RegionGraph(10, 10)
    g.add_vertex(make_vertex(0))
    with pytest.raises(ValueError):
        g.add_vertex(make_vertex(0))


def test_add_edge_errors():
    g = RegionGraph(10, 10)
    g.add_vertex(make_vertex(0))
    g.add_vertex(make_vertex(1))
    with pytest.raises(ValueError):
        g.add_edge(Edge(0, 7, 0.5, "adj", 1))
    with pytest.raises(ValueError):
        g.add_edge(Edge(7, 0, 0.5, "adj", 1))
    g.add_edge(Edge(0, 1, 0.5, "adj", 1))
    with pytest.raises(ValueError):
        g.add_edge(Edge(0, 1, 0.9, "nonadj"))


def two_vertex_graph() -> RegionGraph:
    g = RegionGraph(10, 10, "img")
    g.add_vertex(make_vertex(0))
    g.add_vertex(make_vertex(1))
    return g


def test_reverse_edge_rejected():
    # 한 쌍에 살아 있는 방향은 하나뿐이다 (길이 2 순환 금지)
    g = two_vertex_graph()
    g.add_edge(Edge(0, 1, 0.5, "adj", 1))
    with pytest.raises(ValueError, match="reverse"):
        g.add_edge(Edge(1, 0, 0.5, "adj", 1))
    with pytest.raises(ValueError, match="reverse"):
        g.add_edge(Edge(1, 0, 0.5, "nonadj"))


def test_deleted_edge_exempt_from_reverse_check():
    g = two_vertex_graph()
    g.add_edge(Edge(0, 1, 0.9, "adj", 1))
    g.add_edge(Edge(1, 0, 0.2, "adj", 1, deleted=True))
    assert [(e.u, e.v, e.deleted) for e in g.edges] == [(0, 1, False), (1, 0, True)]
    # 지운 간선은 nx 에 없어서 bounds / cycles 가 보지 않는다
    assert list(g.nx.edges) == [(0, 1)]


def test_deleted_first_then_live_reverse_allowed():
    g = two_vertex_graph()
    g.add_edge(Edge(1, 0, 0.2, "adj", 1, deleted=True))
    g.add_edge(Edge(0, 1, 0.9, "adj", 1))
    assert list(g.nx.edges) == [(0, 1)]


def test_same_direction_duplicate_rejected_even_if_deleted():
    g = two_vertex_graph()
    g.add_edge(Edge(0, 1, 0.9, "adj", 1, deleted=True))
    with pytest.raises(ValueError, match="duplicate"):
        g.add_edge(Edge(0, 1, 0.9, "adj", 1))


@pytest.mark.parametrize(
    "args",
    [
        (1, 0, "adj", 3, None),  # a < b 여야 한다
        (0, 0, "adj", 3, None),
        (0, 1, "adj", None, None),
        (0, 1, "adj", 0, None),
        (0, 1, "nonadj", 3, None),
        (0, 1, "sideways", None, None),
        (0, 1, "adj", 3, 1.5),
    ],
)
def test_undecided_validation(args):
    with pytest.raises(ValueError):
        Undecided(*args)


def test_undecided_kept_out_of_nx():
    g = two_vertex_graph()
    g.add_undecided(Undecided(0, 1, "adj", 4, None))
    assert g.undecided == [Undecided(0, 1, "adj", 4, None)]
    assert g.nx.number_of_edges() == 0


def test_undecided_conflicts():
    g = two_vertex_graph()
    g.add_undecided(Undecided(0, 1, "adj", 4, None))
    with pytest.raises(ValueError):
        g.add_undecided(Undecided(0, 1, "nonadj"))
    with pytest.raises(ValueError):
        g.add_edge(Edge(1, 0, 0.5, "adj", 4))
    with pytest.raises(ValueError):
        g.add_undecided(Undecided(0, 7, "nonadj"))

    g2 = two_vertex_graph()
    g2.add_edge(Edge(1, 0, 0.5, "adj", 4))
    with pytest.raises(ValueError):
        g2.add_undecided(Undecided(0, 1, "adj", 4))


@pytest.mark.parametrize("u, v", [(0, 1), (1, 0)])
def test_undecided_then_deleted_edge_rejected(u, v):
    g = two_vertex_graph()
    g.add_undecided(Undecided(0, 1, "adj", 4))
    with pytest.raises(ValueError, match="undecided"):
        g.add_edge(Edge(u, v, 0.2, "adj", 4, deleted=True))


@pytest.mark.parametrize("u, v", [(0, 1), (1, 0)])
def test_deleted_edge_then_undecided_rejected(u, v):
    g = two_vertex_graph()
    g.add_edge(Edge(u, v, 0.2, "adj", 4, deleted=True))
    with pytest.raises(ValueError, match="deleted"):
        g.add_undecided(Undecided(0, 1, "adj", 4))


def test_edge_confidence_range():
    Edge(0, 1, 0.5, "adj", 1, confidence=None)
    Edge(0, 1, 0.5, "adj", 1, confidence=1.0)
    with pytest.raises(ValueError):
        Edge(0, 1, 0.5, "adj", 1, confidence=-0.1)


def test_index_mapping():
    g = make_graph()
    assert len(g) == 3
    assert [v.region_id for v in g.vertices] == [2, 5, 9]
    assert sorted(g.to_index(v.region_id) for v in g.vertices) == [0, 1, 2]
    for v in g.vertices:
        assert g.from_index(g.to_index(v.region_id)) == v.region_id
    with pytest.raises(KeyError):
        g.to_index(1234)


def test_index_recomputed_on_add():
    g = make_graph()
    g.add_vertex(make_vertex(0))
    assert g.to_index(0) == 0
    assert g.to_index(9) == 3


def test_edges_sorted():
    g = make_graph()
    assert [(e.u, e.v) for e in g.edges] == [(2, 9), (5, 2), (5, 9)]


def test_validate_rejects_missing_and_extra():
    data = schema.to_dict(make_graph())
    schema.validate(data)

    for mutate in [
        lambda d: d.pop("image"),
        lambda d: d["image"].pop("width"),
        lambda d: d["vertices"][0].pop("area"),
        lambda d: d["edges"][0].pop("boundary_len"),
        lambda d: d.update(extra=1),
        lambda d: d["image"].update(extra=1),
        lambda d: d["vertices"][0].update(extra=1),
        lambda d: d["edges"][0].update(extra=1),
    ]:
        bad = copy.deepcopy(data)
        mutate(bad)
        with pytest.raises(jsonschema.ValidationError):
            schema.validate(bad)


def test_validate_rejects_negative_w_only():
    # w 는 px 단위 순환 해소 비용이라 상한이 없다 (2026-09-30). 음수만 거부한다
    data = schema.to_dict(make_graph())
    data["edges"][0]["w"] = 296.0
    schema.validate(data)
    data["edges"][0]["w"] = -0.1
    with pytest.raises(jsonschema.ValidationError):
        schema.validate(data)


def test_schema_version_mismatch():
    data = schema.to_dict(make_graph())
    data["schema_version"] = "0.9"
    with pytest.raises(ValueError):
        schema.from_dict(data)


def test_is_in_front(monkeypatch):
    monkeypatch.setattr(structures, "DEPTH_LARGER_IS_FARTHER", True)
    assert is_in_front(1.0, 2.0)
    assert not is_in_front(2.0, 1.0)
    assert not is_in_front(1.0, 1.0)

    monkeypatch.setattr(structures, "DEPTH_LARGER_IS_FARTHER", False)
    assert is_in_front(2.0, 1.0)
    assert not is_in_front(1.0, 2.0)
    assert not is_in_front(1.0, 1.0)

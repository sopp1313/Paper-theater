from __future__ import annotations

import copy
import json
from pathlib import Path

import jsonschema
import pytest

from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.io import schema

ROOT = Path(__file__).resolve().parents[2]
SAMPLE = ROOT / "web" / "public" / "dummy" / "graph_v11_sample.json"


def vertex(rid: int, **kw) -> Vertex:
    args = dict(
        region_id=rid, depth_repr=2.0, area=100, depth_min=1.0, depth_max=3.0,
        touches_frame=False,
    )
    args.update(kw)
    return Vertex(**args)


def cyclic_graph() -> RegionGraph:
    """handoff-week2.md 의 example_01 에 지운 간선, 분할 정점, 미정 쌍을 더한 것.

    adj 순환 0→1→2→0, nonadj 가 있어야 닫히는 순환 3→4→5→3, 순환 밖 6.
    지운 6→2 는 살아 있으면 {0,1,2,6} 순환을 만들지만 계산에서 빠져야 한다.
    """
    g = RegionGraph(640, 480, "example_01")
    for rid in range(7):
        g.add_vertex(vertex(rid, split_from=3 if rid == 6 else None))
    g.add_vertex(vertex(7))
    for e in [
        Edge(0, 1, 0.9, "adj", 120, confidence=0.9),
        Edge(1, 2, 0.8, "adj", 60),
        Edge(2, 0, 0.6, "adj", 85),
        Edge(1, 3, 0.65, "adj", 50),
        Edge(3, 4, 0.85, "adj", 70),
        Edge(4, 5, 0.75, "adj", 95),
        Edge(5, 3, 0.0, "nonadj", None, confidence=None),
        Edge(2, 6, 0.7, "adj", 90),
        Edge(6, 2, 0.1, "adj", 90, deleted=True),
    ]:
        g.add_edge(e)
    g.add_undecided(Undecided(6, 7, "adj", 33, 0.02))
    g.add_undecided(Undecided(0, 7, "nonadj", None, None))
    return g


def assert_same_graph(g2: RegionGraph, g: RegionGraph) -> None:
    assert g2.image_id == g.image_id
    assert (g2.width, g2.height) == (g.width, g.height)
    assert g2.vertices == g.vertices
    assert g2.edges == g.edges
    assert g2.undecided == g.undecided
    assert sorted(g2.nx.edges) == sorted(g.nx.edges)


# ---------------------------------------------------------------------------
# 왕복
# ---------------------------------------------------------------------------


def test_v11_dict_roundtrip():
    g = cyclic_graph()
    data = schema.to_dict(g)
    assert data["schema_version"] == "1.1"
    schema.validate(data)
    assert_same_graph(schema.from_dict(data), g)


def test_v11_dump_load_roundtrip(tmp_path):
    g = cyclic_graph()
    p = tmp_path / "graph.json"
    schema.dump(g, p)
    assert_same_graph(schema.load(p), g)
    # 두 번 써도 같은 바이트
    p2 = tmp_path / "graph2.json"
    schema.dump(schema.load(p), p2)
    assert p.read_bytes() == p2.read_bytes()


def test_to_dict_requires_image_id():
    g = RegionGraph(10, 10)
    with pytest.raises(ValueError, match="image_id"):
        schema.to_dict(g)


def test_undecided_written_sorted_with_all_fields():
    data = schema.to_dict(cyclic_graph())
    assert data["undecided"] == [
        {"a": 0, "b": 7, "kind": "nonadj", "boundary_len": None, "confidence": None},
        {"a": 6, "b": 7, "kind": "adj", "boundary_len": 33, "confidence": 0.02},
    ]


# ---------------------------------------------------------------------------
# 파생값 scc_id_* / in_cycle_*
# ---------------------------------------------------------------------------


def test_derived_scc_ids():
    data = schema.to_dict(cyclic_graph())
    adj = {v["region_id"]: v["scc_id_adj"] for v in data["vertices"]}
    all_ = {v["region_id"]: v["scc_id_all"] for v in data["vertices"]}
    assert adj == {0: 0, 1: 0, 2: 0, 3: None, 4: None, 5: None, 6: None, 7: None}
    assert all_ == {0: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: None, 7: None}


def test_derived_in_cycle_flags():
    data = schema.to_dict(cyclic_graph())
    flags = {(e["u"], e["v"]): (e["in_cycle_adj"], e["in_cycle_all"]) for e in data["edges"]}
    assert flags == {
        (0, 1): (True, True),
        (1, 2): (True, True),
        (2, 0): (True, True),
        (1, 3): (False, False),
        (3, 4): (False, True),
        (4, 5): (False, True),
        (5, 3): (False, True),  # nonadj 는 in_cycle_adj 가 항상 false
        (2, 6): (False, False),
        (6, 2): (False, False),  # 지운 간선은 순환 계산에서 빠진다 (안 A)
    }


def test_from_dict_ignores_derived_values():
    data = schema.to_dict(cyclic_graph())
    for v in data["vertices"]:
        v["scc_id_adj"] = 99
    for e in data["edges"]:
        e["in_cycle_all"] = not e["in_cycle_all"]
    assert schema.to_dict(schema.from_dict(data)) == schema.to_dict(cyclic_graph())


def test_optional_fields_may_be_absent():
    data = schema.to_dict(cyclic_graph())
    for v in data["vertices"]:
        for k in ("split_from", "scc_id_adj", "scc_id_all"):
            v.pop(k)
    for e in data["edges"]:
        for k in ("in_cycle_adj", "in_cycle_all", "confidence"):
            e.pop(k)
    data.pop("undecided")
    g = schema.from_dict(data)
    assert all(v.split_from is None for v in g.vertices)
    assert g.undecided == []


# ---------------------------------------------------------------------------
# 검증
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "mutate",
    [
        lambda d: d.pop("image_id"),
        lambda d: d.update(image_id=""),
        lambda d: d["undecided"][0].pop("kind"),
        lambda d: d["undecided"][0].update(extra=1),
        lambda d: d["undecided"][0].update(kind="adjacent"),
        lambda d: d["edges"][0].update(confidence=1.5),
        lambda d: d["edges"][0].update(deleted="no"),
        lambda d: d["vertices"][0].update(split_from=-1),
    ],
)
def test_v11_validation_rejects(mutate):
    bad = copy.deepcopy(schema.to_dict(cyclic_graph()))
    mutate(bad)
    with pytest.raises(jsonschema.ValidationError):
        schema.validate(bad)


@pytest.mark.parametrize("u, v", [(6, 7), (7, 6)])
def test_undecided_with_deleted_edge_rejected_on_read(u, v):
    # (6, 7) 은 cyclic_graph 에서 미정 쌍이다. 같은 쌍에 지운 간선을 넣은 파일
    data = schema.to_dict(cyclic_graph())
    data["edges"].append(
        {"u": u, "v": v, "w": 0.1, "type": "adj", "boundary_len": 33, "deleted": True}
    )
    schema.validate(data)  # 스키마로는 잡히지 않고 RegionGraph 가 거부한다
    with pytest.raises(ValueError, match="deleted"):
        schema.from_dict(data)


def test_unknown_version_rejected():
    data = schema.to_dict(cyclic_graph())
    data["schema_version"] = "2.0"
    with pytest.raises(ValueError, match="not supported"):
        schema.from_dict(data)


def test_image_id_argument_must_match_file():
    data = schema.to_dict(cyclic_graph())
    assert schema.from_dict(data, image_id="example_01").image_id == "example_01"
    with pytest.raises(ValueError, match="image_id"):
        schema.from_dict(data, image_id="other")


# ---------------------------------------------------------------------------
# 1.0 호환
# ---------------------------------------------------------------------------


def v10_dict() -> dict:
    return {
        "schema_version": "1.0",
        "image": {"width": 1920, "height": 1080},
        "vertices": [
            {"region_id": r, "depth_repr": 2.0, "area": 100, "depth_min": 1.0,
             "depth_max": 3.0, "touches_frame": False}
            for r in (2, 5, 9)
        ],
        "edges": [
            {"u": 5, "v": 2, "w": 0.87, "type": "adj", "boundary_len": 340},
            {"u": 5, "v": 9, "w": 0.3, "type": "nonadj", "boundary_len": None},
        ],
    }


def test_v10_needs_image_id_argument():
    with pytest.raises(ValueError, match="image_id"):
        schema.from_dict(v10_dict())


def test_v10_read_with_image_id(tmp_path):
    g = schema.from_dict(v10_dict(), image_id="img_0001")
    assert g.image_id == "img_0001"
    assert [(e.u, e.v, e.deleted, e.confidence) for e in g.edges] == [
        (5, 2, False, None),
        (5, 9, False, None),
    ]
    p = tmp_path / "old.json"
    p.write_text(json.dumps(v10_dict()), encoding="utf-8")
    assert schema.load(p, image_id="img_0001").edges == g.edges


def test_v10_rewritten_as_v11(tmp_path):
    g = schema.from_dict(v10_dict(), image_id="img_0001")
    p = tmp_path / "new.json"
    schema.dump(g, p)
    data = json.loads(p.read_text(encoding="utf-8"))
    assert data["schema_version"] == "1.1"
    assert data["image_id"] == "img_0001"
    assert data["undecided"] == []


def test_v10_rejects_v11_fields():
    data = v10_dict()
    data["image_id"] = "img_0001"
    with pytest.raises(jsonschema.ValidationError):
        schema.validate(data)


# ---------------------------------------------------------------------------
# 웹 샘플 (아람 뷰가 읽는 파일)
# ---------------------------------------------------------------------------


def sample() -> dict:
    return json.loads(SAMPLE.read_text(encoding="utf-8"))


def test_web_sample_passes_python():
    g = schema.load(SAMPLE)
    assert g.image_id == "graph_v11_sample"
    assert len(g) == len(sample()["vertices"])
    assert len(g.edges) == len(sample()["edges"])


def test_web_sample_derived_values_match_python():
    """샘플의 scc_id_* / in_cycle_* 가 Python 계산과 같다.

    다르면 TS(scc.ts) 와 Python 의 순환 성분 규약이 어긋난 것이다.
    """
    expected = sample()
    actual = schema.to_dict(schema.load(SAMPLE))
    for key in ("scc_id_adj", "scc_id_all", "split_from"):
        assert [v[key] for v in actual["vertices"]] == [
            v[key] for v in sorted(expected["vertices"], key=lambda v: v["region_id"])
        ], key
    for key in ("in_cycle_adj", "in_cycle_all", "deleted"):
        assert [e[key] for e in actual["edges"]] == [
            e[key] for e in sorted(expected["edges"], key=lambda e: (e["u"], e["v"]))
        ], key

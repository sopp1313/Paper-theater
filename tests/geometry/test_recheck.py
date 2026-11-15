"""배치 후 비인접 간선 재검사 (geometry/recheck.py, #171) 와 Edge.distance_px 전달."""

from __future__ import annotations

import pytest

from paper_theater.config import CFG
from paper_theater.geometry.recheck import (
    parallax_reach_px,
    redundant_nonadj,
    reviolated,
    without_edges,
)
from paper_theater.graph.from_relation import add_relation_edges
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.io import schema

PER_MM = CFG.viewing.tan_theta / CFG.s_mm_per_px  # 1 mm 간격에서 밀리는 px


def graph() -> RegionGraph:
    """0 →adj 1, 0 →nonadj 2 (거리 5), 1 →nonadj 3 (거리 500), 2 →nonadj 3 (거리 모름),
    0 →nonadj 4 (거리 1), 지운 간선 3 → 4, 미정 쌍 (1, 4)."""
    g = RegionGraph(10, 10, "t")
    for rid in range(5):
        g.add_vertex(Vertex(rid, 0.1 * (rid + 1), 10, 0.1 * rid, 0.1 * (rid + 2), False))
    g.add_edge(Edge(0, 1, 3.0, "adj", 3))
    g.add_edge(Edge(0, 2, 0.001, "nonadj", distance_px=5.0))
    g.add_edge(Edge(1, 3, 0.001, "nonadj", distance_px=500.0))
    g.add_edge(Edge(2, 3, 0.001, "nonadj"))
    g.add_edge(Edge(0, 4, 0.001, "nonadj", distance_px=1.0))
    g.add_edge(Edge(3, 4, 1.0, "adj", 2, deleted=True))
    g.add_undecided(Undecided(1, 4, "adj", 2))
    return g


SHEET = {0: 0, 1: 0, 2: 1, 3: 2, 4: 0}
Z = {0: 0.0, 1: 3.0, 2: 6.0}


def test_reach_is_gap_times_tan_over_scale():
    assert parallax_reach_px(3.0) == pytest.approx(3.0 * PER_MM)
    assert parallax_reach_px(-3.0) == parallax_reach_px(3.0)
    assert parallax_reach_px(0.0) == 0.0
    # 간격 총합이 T_mm 이면 보수적 반경과 같다
    assert parallax_reach_px(CFG.output.T_mm) == pytest.approx(CFG.nonadjacent_radius_px)


def test_redundant_nonadj():
    assert 5.0 < 3.0 * PER_MM < 500.0  # 아래 기대값의 전제
    # 0→2: 거리 5 ≤ 3 mm 밀림 → 남김 / 1→3: 500 > 6 mm 밀림 → 불필요 /
    # 2→3: 거리 모름 → 남김 / 0→4: 같은 시트라 밀림 0 → 불필요 / 0→1: 인접 → 안 봄
    assert redundant_nonadj(SHEET, graph(), Z) == [(0, 4), (1, 3)]


def test_same_merge_group_is_skipped():
    assert redundant_nonadj(SHEET, graph(), Z, groups=[(0, 4)]) == [(1, 3)]


def test_without_edges_keeps_everything_else():
    g = graph()
    out = without_edges(g, [(1, 3)])
    assert sorted(out.nx.edges) == [(0, 1), (0, 2), (0, 4), (2, 3)]
    assert [(e.u, e.v) for e in out.edges if e.deleted] == [(3, 4)]
    assert out.undecided == g.undecided
    assert out.vertices == g.vertices
    assert (1, 3) in g.nx.edges  # 입력은 그대로
    with pytest.raises(ValueError, match="not live"):
        without_edges(g, [(3, 4)])


def test_reviolated_needs_reversed_order_and_within_reach():
    g = graph()
    # 1→3 을 뺀 뒤 3 이 1 보다 앞 시트로 갔다. 6 mm 밀림 < 500 px 라 겹치지 않는다
    assert reviolated({0: 0, 1: 2, 2: 1, 3: 0, 4: 0}, g, Z, [(1, 3)]) == []
    # 0→2 (거리 5) 를 뺐는데 뒤집혔고 3 mm 밀림 안이다
    assert reviolated({0: 1, 1: 1, 2: 0, 3: 2, 4: 1}, g, Z, [(0, 2)]) == [(0, 2)]
    # 순서를 지켰으면 거리와 상관없이 재위반이 아니다
    assert reviolated(SHEET, g, Z, [(0, 2)]) == []


def test_edge_distance_is_validated():
    with pytest.raises(ValueError, match="nonadj"):
        Edge(0, 1, 1.0, "adj", 3, distance_px=2.0)
    with pytest.raises(ValueError, match=">= 0"):
        Edge(0, 1, 1.0, "nonadj", distance_px=-1.0)
    with pytest.raises(ValueError, match=">= 0"):
        Edge(0, 1, 1.0, "nonadj", distance_px=float("nan"))


def test_schema_round_trip_keeps_distance_only_where_known():
    g = graph()
    data = schema.to_dict(g)
    by_pair = {(e["u"], e["v"]): e for e in data["edges"]}
    assert by_pair[(1, 3)]["distance_px"] == 500.0
    assert "distance_px" not in by_pair[(0, 1)] and "distance_px" not in by_pair[(2, 3)]
    assert schema.from_dict(data).edges == g.edges


def test_relation_distance_reaches_the_graph():
    g = RegionGraph(10, 10, "t")
    for rid in range(2):
        g.add_vertex(Vertex(rid, 0.2 + 0.6 * rid, 10, 0.1 + 0.6 * rid, 0.3 + 0.6 * rid, False))
    rel = {
        "a": 0,
        "b": 1,
        "direction": 1,
        "kind": "nonadjacent",
        "confidence": None,
        "band_median_a": 0.2,
        "band_median_b": 0.8,
        "features": {"depth_diff": 0.6, "boundary_len_px": 0},
        "distance_px": 12.5,
    }
    add_relation_edges(g, [rel])
    assert g.nx.edges[0, 1]["edge"].distance_px == 12.5
    # 예전 relation (distance_px 없음) 은 None
    h = RegionGraph(10, 10, "t")
    for v in g.vertices:
        h.add_vertex(v)
    add_relation_edges(h, [{k: x for k, x in rel.items() if k != "distance_px"}])
    assert h.nx.edges[0, 1]["edge"].distance_px is None

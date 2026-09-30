"""Y3-5 가림 분리율 · Y3-6 분절 가시 길이 (docs/metrics.md) — 손으로 만든 그래프와 toy."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph.assign_greedy import greedy_assign
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.graph.structures import Edge, RegionGraph, Undecided, Vertex
from paper_theater.metrics.seam_length import aggregate_seam, seam_length
from paper_theater.metrics.separation import aggregate_separation, separation

FIX = Path(__file__).resolve().parents[1] / "fixtures"
S = 0.5  # 테스트용 mm/px


def graph(n: int, edges=(), undecided=(), split_from=None) -> RegionGraph:
    """정점 n 개, (u, v, L, type, deleted) 간선, (a, b, L) 미정 쌍."""
    split_from = split_from or {}
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        g.add_vertex(Vertex(rid, 0.5, 10, 0.4, 0.6, False, split_from.get(rid)))
    for u, v, length, kind, deleted in edges:
        g.add_edge(Edge(u, v, 1.0, kind, length if kind == "adj" else None, deleted))
    for a, b, length in undecided:
        g.add_undecided(Undecided(a, b, "adj", length))
    return g


# ---------------------------------------------------------------------------
# Y3-5
# ---------------------------------------------------------------------------


def test_separation_counts_kept_same_and_reversed():
    g = graph(
        4,
        edges=[
            (0, 1, 10, "adj", False),  # 지킴
            (1, 2, 20, "adj", False),  # 같은 시트
            (2, 3, 30, "adj", True),  # deleted 도 분모에 — 역순
            (0, 3, 0, "nonadj", False),  # 비인접은 뺀다
        ],
        undecided=[(0, 2, 40)],  # 미정도 뺀다
    )
    r = separation(g, {0: 0, 1: 1, 2: 1, 3: 0})
    assert (r.kept_px, r.same_sheet_px, r.reversed_px, r.total_px) == (10, 20, 30, 60)
    assert r.ratio == pytest.approx(10 / 60)


def test_separation_none_when_no_directed_edges():
    g = graph(2, undecided=[(0, 1, 5)])
    assert separation(g, {0: 0, 1: 1}).ratio is None


def test_separation_missing_sheet_raises():
    g = graph(2, edges=[(0, 1, 5, "adj", False)])
    with pytest.raises(ValueError, match="시트"):
        separation(g, {0: 0})


def test_separation_aggregate_pooled_differs_from_mean():
    a = separation(graph(2, edges=[(0, 1, 90, "adj", False)]), {0: 0, 1: 1})  # 1.0
    b = separation(graph(2, edges=[(0, 1, 10, "adj", False)]), {0: 1, 1: 0})  # 0.0
    agg = aggregate_separation([a, b])
    assert agg.pooled == pytest.approx(0.9)  # 주 값: 90 / 100
    assert agg.image_mean == pytest.approx(0.5)  # 참고
    assert (agg.n_images, agg.n_undefined) == (2, 0)


def test_separation_toy_greedy():
    """toy: 인접 경계 합 246 px (toy_expected.json), 그리디가 버린 5→4 (8 px) 만 어긴다."""
    labels, depth = np.load(FIX / "toy_labels.npy"), np.load(FIX / "toy_depth.npy")
    expected = json.loads((FIX / "toy_expected.json").read_text(encoding="utf-8"))
    g = graph_from_labels(labels, depth, image_id="toy")
    res = greedy_assign(g, "adj")
    r = separation(g, res.sheet)
    assert (
        r.total_px == sum(p["shared_boundary_px"] for p in expected["adjacency"]) == 246
    )
    assert r.kept_px == 246 - 8
    assert r.same_sheet_px + r.reversed_px == 8


# ---------------------------------------------------------------------------
# Y3-6
# ---------------------------------------------------------------------------


def test_seam_counts_undecided_on_different_sheets():
    g = graph(3, edges=[(0, 1, 10, "adj", False)], undecided=[(0, 2, 7), (1, 2, 5)])
    r = seam_length(g, {0: 0, 1: 1, 2: 1}, mm_per_px=S)
    # (0,2) 는 다른 시트라 센다, (1,2) 는 같은 시트라 안 센다, 간선 (0,1) 은 가림이라 안 센다
    assert r.seam_px == 7
    assert r.d_all_px == 10 + 7 + 5
    assert r.ratio == pytest.approx(7 / 22)
    assert r.seam_mm == pytest.approx(7 * S)


def test_seam_counts_split_siblings_any_record_type():
    g = graph(
        4,
        edges=[
            (0, 1, 10, "adj", False),
            (1, 2, 20, "adj", True),
            (2, 3, 40, "adj", False),
        ],
        split_from={0: 9, 1: 9, 2: 9},  # 0·1·2 는 원본 9 의 형제, 3 은 아님
    )
    r = seam_length(g, {0: 0, 1: 1, 2: 2, 3: 3}, mm_per_px=S)
    assert r.seam_px == 10 + 20  # 살아 있는 간선과 deleted 형제 쌍. (2,3) 은 형제 아님
    assert (r.split_px, r.undecided_px) == (30, 0)


def test_seam_overlap_counted_once():
    """미정이면서 형제인 쌍은 분자에 한 번만. 몫 칸에는 양쪽에 다 적힌다."""
    g = graph(2, undecided=[(0, 1, 6)], split_from={0: 5, 1: 5})
    r = seam_length(g, {0: 0, 1: 1}, mm_per_px=S)
    assert r.seam_px == 6
    assert (r.undecided_px, r.split_px) == (6, 6)


def test_seam_split_from_none_is_not_sibling():
    g = graph(2, edges=[(0, 1, 6, "adj", False)])  # 둘 다 split_from None
    assert seam_length(g, {0: 0, 1: 1}, mm_per_px=S).seam_px == 0


def test_seam_aggregate_pooled_and_mean():
    a = seam_length(
        graph(2, undecided=[(0, 1, 30)]), {0: 0, 1: 1}, mm_per_px=S
    )  # 30/30
    b = seam_length(
        graph(2, edges=[(0, 1, 70, "adj", False)]), {0: 0, 1: 1}, mm_per_px=S
    )  # 0/70
    agg = aggregate_seam([a, b])
    assert agg.pooled == pytest.approx(30 / 100)
    assert agg.image_mean == pytest.approx(0.5)


def test_seam_toy_has_no_seam():
    """toy 에는 미정 쌍도 분할 정점도 없다. 분모는 전체 인접 경계 246 px."""
    labels, depth = np.load(FIX / "toy_labels.npy"), np.load(FIX / "toy_depth.npy")
    g = graph_from_labels(labels, depth, image_id="toy")
    r = seam_length(g, greedy_assign(g, "adj").sheet)
    assert (r.seam_px, r.d_all_px) == (0, 246)
    assert r.ratio == 0.0

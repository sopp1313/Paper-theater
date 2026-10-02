"""순환 통계 (Y2-2 ~ Y2-6) — 정답을 아는 두 표본으로 검증한다.

- ``example_01_graph.json`` — docs/handoff-week2.md 의 예시. 기대 CSV 두 줄이 문서에 있다
- toy 장면 (``tests/fixtures/``) — 의도한 순환 ``[3, 4, 5]`` (손이 머그를 감싼 장면)
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph.cycle_stats import (
    CSV_COLUMNS,
    ESTIMATION,
    EXTRA_COLUMNS,
    G1_MIN_PCT,
    MERGE_SWEEP_COLUMNS,
    MIN_SCC,
    REGION_DEPTH_VARIATION,
    CycleInvariantError,
    classify_cycles,
    cycle_row,
    cycle_rows,
    extra_row,
    filter_graph,
    g1_summary,
    merge_comparison,
    merge_sweep_rows,
    scc_size_hist,
)
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.io import schema
from paper_theater.pixel.merge import merge_regions

FIX = Path(__file__).resolve().parents[1] / "fixtures"


@pytest.fixture(scope="module")
def example():
    return schema.load(FIX / "example_01_graph.json")


@pytest.fixture(scope="module")
def toy():
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    expected = json.loads((FIX / "toy_expected.json").read_text(encoding="utf-8"))
    return graph_from_labels(labels, depth, image_id="toy"), expected


def graph(n: int, edges, ranges: dict[int, tuple[float, float]] | None = None) -> RegionGraph:
    """정점 n 개와 adj 간선. ranges 는 region_id → (depth_min, depth_max)."""
    ranges = ranges or {}
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        lo, hi = ranges.get(rid, (0.4, 0.6))
        g.add_vertex(Vertex(rid, (lo + hi) / 2, 10, lo, hi, False))
    for e in edges:
        g.add_edge(e if isinstance(e, Edge) else Edge(*e, 0.5, "adj", 5))
    return g


TRIANGLE = [(0, 1), (1, 2), (2, 0)]


# ---------------------------------------------------------------------------
# 기준 상수 (docs/gates.md G1)
# ---------------------------------------------------------------------------


def test_criteria_are_the_ones_in_gates_md():
    assert MIN_SCC == 3
    assert G1_MIN_PCT == 10.0


# ---------------------------------------------------------------------------
# CSV 한 줄 — handoff 예시를 그대로 재현한다
# ---------------------------------------------------------------------------


def test_handoff_example_rows(example):
    """docs/handoff-week2.md ② 끝의 기대 CSV 두 줄."""
    assert cycle_rows(example) == [
        {
            "image_id": "example_01",
            "edge_scope": "adj",
            "n_vertices": 7,
            "n_edges": 7,
            "n_scc_ge2": 1,
            "n_scc_ge3": 1,
            "max_scc_size": 3,
            "scc_sizes": "3",
            "scc_members": "0,1,2",
            "has_scc_ge3": 1,
            "has_cycle_ge3": 1,
        },
        {
            "image_id": "example_01",
            "edge_scope": "all",
            "n_vertices": 7,
            "n_edges": 8,
            "n_scc_ge2": 2,
            "n_scc_ge3": 2,
            "max_scc_size": 3,
            "scc_sizes": "3;3",
            "scc_members": "0,1,2|3,4,5",
            "has_scc_ge3": 1,
            "has_cycle_ge3": 1,
        },
    ]


def test_row_keys_follow_csv_columns(example):
    assert tuple(cycle_row(example, "adj")) == CSV_COLUMNS
    assert tuple(extra_row(example, "adj", 0.1)) == EXTRA_COLUMNS


def test_members_follow_json_scc_id_order():
    """성분 순서는 크기가 아니라 최솟값 오름차순이다 (JSON scc_id_* 번호와 같게)."""
    # 크기 4 성분 {3,4,5,6} 을 먼저 넣어도 {0,1,2} 가 앞에 온다
    g = graph(7, [(3, 4), (4, 5), (5, 6), (6, 3), *TRIANGLE])
    row = cycle_row(g, "adj")
    assert row["scc_members"] == "0,1,2|3,4,5,6"
    assert row["scc_sizes"] == "3;4"
    assert row["max_scc_size"] == 4


def test_acyclic_graph_row():
    row = cycle_row(graph(3, [(0, 1), (1, 2)]), "adj")
    assert (row["n_scc_ge2"], row["max_scc_size"], row["scc_sizes"], row["scc_members"]) == (
        0,
        1,
        "",
        "",
    )
    assert row["has_scc_ge3"] == row["has_cycle_ge3"] == 0


def test_empty_graph_row():
    row = cycle_row(RegionGraph(4, 4, "empty"), "adj")
    assert (row["n_vertices"], row["n_edges"], row["max_scc_size"]) == (0, 0, 0)


def test_deleted_edge_breaks_the_cycle():
    g = graph(3, [(0, 1), (1, 2), Edge(2, 0, 0.5, "adj", 5, deleted=True)])
    row = cycle_row(g, "adj")
    assert row["has_scc_ge3"] == 0
    assert row["n_edges"] == 2  # scc.ts nEdges 와 같이 deleted 는 세지 않는다


def test_two_cycle_is_reported_as_invariant_error():
    """평행 간선이 스며들면 크기와 길이 판정이 어긋날 수 있다. 조용히 넘기지 않는다."""
    g = graph(2, [(0, 1)])
    g.nx.add_edge(1, 0, edge=Edge(1, 0, 0.5, "adj", 5))  # RegionGraph 검사를 우회해 넣는다
    with pytest.raises(CycleInvariantError):
        cycle_row(g, "adj")


# ---------------------------------------------------------------------------
# toy 장면
# ---------------------------------------------------------------------------


def test_toy_finds_the_intended_cycle(toy):
    g, expected = toy
    adj, both = cycle_rows(g)
    assert adj["scc_members"] == ",".join(map(str, expected["intended_cycle"]))
    assert adj["n_vertices"] == expected["n_regions"]
    # 비인접을 더해도 인접만으로 찾은 순환은 남는다
    assert adj["scc_members"] in both["scc_members"].split("|")
    assert both["n_edges"] >= adj["n_edges"]


def test_toy_min_sheets_counts_the_cycle_as_one_level(toy):
    g, _ = toy
    row = extra_row(g, "adj", None)
    assert row["min_sheets"] == row["longest_path"] + 1
    assert row["min_sheets"] <= len(g) - 2  # 크기 3 성분이 한 수준으로 접힌다


# ---------------------------------------------------------------------------
# 필터 (참고값)
# ---------------------------------------------------------------------------


def test_default_filter_changes_nothing(toy):
    g, _ = toy
    assert cycle_rows(filter_graph(g)) == cycle_rows(g)


def test_range_filter_also_removes_a_genuine_cycle(toy):
    """**깊이 범위 필터는 진짜 순환도 지운다.** 손바닥(3) 범위가 0.505 라서다.

    깨진다면 필터 기준이 바뀐 것이므로 G1 을 어떻게 세는지도 다시 봐야 한다.
    """
    g, expected = toy
    palm = g.nx.nodes[expected["intended_cycle"][0]]["vertex"]
    assert palm.depth_max - palm.depth_min > 0.30
    assert cycle_row(filter_graph(g, max_range=0.30), "adj")["has_scc_ge3"] == 0


def test_area_filter_keeps_the_genuine_cycle(toy):
    g, expected = toy
    row = cycle_row(filter_graph(g, max_area_pct=20.0), "adj")
    assert row["scc_members"] == ",".join(map(str, expected["intended_cycle"]))


def test_area_filter_drops_oversized_regions(toy):
    """표본의 하늘(40.1 %)과 땅(32.6 %)."""
    g, _ = toy
    assert len(g) - len(filter_graph(g, max_area_pct=35.0)) == 1
    assert len(g) - len(filter_graph(g, max_area_pct=30.0)) == 2
    assert len(g) - len(filter_graph(g, max_area_pct=99.0)) == 0


def test_boundary_filter_removes_every_adjacent_edge(toy):
    g, _ = toy
    longest = max(e.boundary_len for e in g.edges if e.type == "adj")
    filtered = filter_graph(g, min_boundary=longest + 1)
    assert cycle_row(filtered, "adj")["n_edges"] == 0
    # nonadj 는 경계가 없어 남는다
    n_nonadj = sum(e.type == "nonadj" for e in g.edges)
    assert cycle_row(filtered, "all")["n_edges"] == n_nonadj


# ---------------------------------------------------------------------------
# 원인 분류 (Y2-5)
# ---------------------------------------------------------------------------


def test_cause_is_region_depth_variation_only_above_tau():
    # 영역 1 의 범위가 0.25, 나머지는 0
    g = graph(3, TRIANGLE, {0: (0.5, 0.5), 1: (0.25, 0.5), 2: (0.5, 0.5)})
    assert classify_cycles(g, "adj", 0.25)[0]["cause"] == ESTIMATION  # 같으면 "이하"
    assert classify_cycles(g, "adj", 0.2)[0]["cause"] == REGION_DEPTH_VARIATION
    assert classify_cycles(g, "adj", 0.2)[0]["max_range"] == 0.25
    # max_range 를 낸 영역 1 은 100 화소 중 10 화소다. 면적으로 분류가 갈리지는 않는다
    assert classify_cycles(g, "adj", 0.2)[0]["max_range_area_pct"] == 10.0
    assert extra_row(g, "adj", 0.2)["scc_max_range_area_pct"] == "10.0"


def test_no_tau_leaves_cause_columns_empty(example):
    assert classify_cycles(example, "adj", None) == []
    row = extra_row(example, "adj", None)
    assert row["n_region_depth_variation"] is None
    assert row["n_estimation"] is None
    assert row["scc_causes"] is None
    assert row["scc_max_range_area_pct"] is None


def test_toy_genuine_cycle_is_classified_as_region_depth_variation(toy):
    """진짜 순환도 영역 내부 깊이 변화 기인으로 분류된다 — 범위 필터와 같은 한계다.

    Y2-5 분류는 "영역 하나에 깊이가 여럿인가" 를 볼 뿐, 순환이 진짜인지는 모른다.
    보고서에 원인 비율을 적을 때 이 한계를 같이 적어야 한다.
    """
    g, _ = toy
    assert [c["cause"] for c in classify_cycles(g, "adj", 0.1)] == [REGION_DEPTH_VARIATION]
    assert extra_row(g, "adj", 0.1)["scc_causes"] == REGION_DEPTH_VARIATION


# ---------------------------------------------------------------------------
# 여러 장 요약 (Y2-2, Y2-3, Y2-4)
# ---------------------------------------------------------------------------


def _rows(n_with_cycle: int, n_total: int) -> list[dict]:
    cyc, dag = graph(3, TRIANGLE), graph(3, [(0, 1), (1, 2)])
    return [r for i in range(n_total) for r in cycle_rows(cyc if i < n_with_cycle else dag)]


def test_summary_uses_adjacent_rows_and_threshold():
    s = g1_summary(_rows(1, 10))
    assert (s["edge_scope"], s["num_images"], s["num_scc_ge3"]) == ("adj", 10, 1)
    assert s["pct_scc_ge3"] == pytest.approx(10.0)
    assert s["pct_cycle_ge3"] == s["pct_scc_ge3"]
    assert s["passed"] is True
    assert g1_summary(_rows(0, 10))["passed"] is False


def test_reference_scope_is_never_judged(example):
    s = g1_summary(cycle_rows(example), "all")
    assert s["pct_scc_ge3"] == 100.0
    assert s["passed"] is None


def test_summary_of_nothing_is_none():
    s = g1_summary([])
    assert s["pct_scc_ge3"] is None
    assert s["passed"] is None


def test_scc_size_hist(example):
    rows = cycle_rows(example) + cycle_rows(example)
    assert scc_size_hist(rows, "adj") == {3: 2}
    assert scc_size_hist(rows, "all") == {3: 4}


@pytest.fixture(scope="module")
def toy_maps():
    return np.load(FIX / "toy_labels.npy"), np.load(FIX / "toy_depth.npy")


def test_merge_comparison_counts_vertices_and_scc_ge3(toy_maps):
    labels, depth = toy_maps
    before = graph_from_labels(labels, depth, image_id="toy")
    # τ=0.5 에서 toy 는 {0,2,5} 와 {1,3,4,6} 두 영역이 된다 → 의도한 순환 [3,4,5] 가 사라진다
    after = graph_from_labels(merge_regions(labels, depth, 0.5).labels, depth, image_id="toy")
    assert merge_comparison(before, after) == {
        "image_id": "toy",
        "edge_scope": "adj",
        "n0": 7,
        "c0": 1,
        "n1": 2,
        "c1": 0,
    }
    # c 는 cycle_row 의 n_scc_ge3 와 같은 값이다 (범위별로)
    for scope in ("adj", "all"):
        cmp = merge_comparison(before, before, scope)
        assert cmp["c0"] == cmp["c1"] == cycle_row(before, scope)["n_scc_ge3"]


def test_merge_comparison_rejects_different_images(example, toy):
    with pytest.raises(ValueError, match="image_id"):
        merge_comparison(example, toy[0])


def test_merge_sweep_rows_on_toy(toy_maps):
    labels, depth = toy_maps
    rows = merge_sweep_rows(labels, depth, image_id="toy", taus=[0.05, 0.5])
    assert all(tuple(r) == MERGE_SWEEP_COLUMNS for r in rows)
    assert [(r["tau"], r["edge_scope"]) for r in rows] == [
        (0.05, "adj"),
        (0.05, "all"),
        (0.5, "adj"),
        (0.5, "all"),
    ]
    adj = {r["tau"]: r for r in rows if r["edge_scope"] == "adj"}
    # 병합 전 값은 τ 와 무관하다
    assert {(r["n0"], r["c0"]) for r in rows} == {(7, 1)}
    # τ=0.05 는 0 과 5 만 합친다. 순환 [3,4,5] 는 남는다
    assert (adj[0.05]["n1"], adj[0.05]["c1"], adj[0.05]["n_merges"]) == (6, 1, 1)
    assert (adj[0.5]["n1"], adj[0.5]["c1"], adj[0.5]["n_merges"]) == (2, 0, 5)
    # n1 = n0 - n_merges (병합 한 번에 정점이 하나 준다)
    assert all(r["n1"] == r["n0"] - r["n_merges"] for r in rows)
    # Y2-8 풀이 시간. t0 는 병합 전 그래프라 범위마다 τ 와 무관하게 같은 값이다
    assert all(r["t0_s"] >= 0.0 and r["t1_s"] >= 0.0 for r in rows)
    for scope in ("adj", "all"):
        assert len({r["t0_s"] for r in rows if r["edge_scope"] == scope}) == 1


def test_merge_sweep_rows_default_taus_from_config(toy_maps):
    from paper_theater.config import CFG

    labels, depth = toy_maps
    rows = merge_sweep_rows(labels, depth, image_id="toy")
    assert [r["tau"] for r in rows[::2]] == list(CFG.pixel.merge_tau_sweep)

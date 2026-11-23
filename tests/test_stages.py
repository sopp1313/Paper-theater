"""paper_theater.stages — 순환 처리 · 배정 · 배치 (+재검사) 단계 함수.

v1 픽스처 2장으로 단계 사이 계약 (``docs/pipeline-interfaces.md`` 2절) 과 결정성을 본다.
한 장에 수십 초가 걸려 (배정이 K 마다 국소 탐색) 장마다 한 번 · 두 번째 실행 한 번만 돈다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.stages import (
    cycle_metrics,
    place_with_recheck,
    resolve_stage,
    solve_assignment,
    solve_assignment_curve,
)

FIX = Path(__file__).resolve().parent / "fixtures" / "v1"
IMAGES = ("p054_portrait_cc0", "p035_object_cc0")


def _run(image_id: str, *, curve: bool) -> dict:
    """``curve`` 면 :func:`solve_assignment_curve`, 아니면 감싼 :func:`solve_assignment` 로."""
    d = FIX / image_id
    labels = np.load(d / "labels.npz")["labels"]
    depth = np.load(d / "depth.npz")["depth"]
    graph = graph_from_labels(labels, depth, image_id=image_id)
    st = resolve_stage(graph, labels, depth, split=False)
    a = None
    if curve:
        a = solve_assignment_curve(st.graph, st.resolved, st.merge_groups, st.labels)
        cost, found, full = a.cost, a.found, a.sheet
    else:
        cost, found, full = solve_assignment(st.graph, st.resolved, st.merge_groups, st.labels)
    pl = place_with_recheck(full, st.resolved, st.merge_groups, st.graph, st.labels, K=cost.K)
    return {
        "before": graph,
        "labels": st.labels,
        "graph": st.graph,
        "st": st,
        "a": a,
        "cost": cost,
        "K": cost.K,
        "total": found.total,
        "first": full,
        "pl": pl,
    }


@pytest.fixture(scope="module", params=IMAGES)
def runs(request):
    # 두 번째는 감싼 solve_assignment — test_deterministic 이 두 경로가 같은 해인지도 본다
    return _run(request.param, curve=True), _run(request.param, curve=False)


def _check_sheet(sheet: dict[int, int], labels: np.ndarray, graph) -> None:
    ids = set(range(int(labels.max()) + 1))
    assert {v.region_id for v in graph.vertices} == ids
    assert set(sheet) == ids  # 배정 id 집합 = 라벨 id (축약 전 id)
    nums = sorted(set(sheet.values()))
    assert nums == list(range(len(nums)))  # 시트 번호 0..n-1 연속


def test_resolve_stage_no_split_keeps_inputs(runs):
    r, _ = runs
    st = r["st"]
    assert not st.split_applied
    assert not st.resolution.has_unresolved
    assert st.merge_groups is st.resolution.merge_groups
    assert len(st.contracted) <= len(st.resolved)
    m = cycle_metrics(r["before"], st)
    assert m["n_deleted_adj"] + m["n_deleted_nonadj"] == len(st.resolution.deleted)
    assert m["has_cycle_adj"] in (0, 1)
    assert m["max_scc_adj"] >= 1


def test_assignment_curve(runs):
    r, _ = runs
    a = r["a"]
    assert [row["K"] for row in a.curve] == list(range(1, CFG.max_sheets_by_thickness + 1))
    best = min(a.curve, key=lambda row: row["total"])  # min 은 동률이면 앞 (작은 K)
    assert best["K"] == a.cost.K
    assert a.chosen is best
    assert best["total"] == a.found.total
    for row in a.curve:
        parts = row["pair_cost"] + row["depth_cost"] + row["seam_cost"]
        assert parts == pytest.approx(row["cost"], rel=1e-9, abs=1e-9)
        assert 1 <= row["n_used"] <= row["K"]
        assert row["seconds"] >= 0
    assert best["cost"] == pytest.approx(a.found.cost, rel=1e-9, abs=1e-9)
    assert best["n_used"] == len(set(r["first"].values()))


def test_assignment_single_k_matches_curve_row(runs):
    # K 하나만 줘도 준비 단계 · K 마다의 절차는 같다 — 곡선의 그 K 행 · 시트 맵과 같아야 한다
    r, _ = runs
    st, a = r["st"], r["a"]
    one = solve_assignment_curve(st.graph, st.resolved, st.merge_groups, st.labels, ks=[r["K"]])
    assert [row["K"] for row in one.curve] == [r["K"]]
    assert one.cost.K == r["K"]
    timing = ("seconds",)
    strip = lambda row: {k: v for k, v in row.items() if k not in timing}  # noqa: E731
    assert strip(one.chosen) == strip(a.chosen)
    assert one.found.total == a.found.total
    assert one.sheet == a.sheet


def test_assignment_rejects_empty_ks(runs):
    r, _ = runs
    st = r["st"]
    with pytest.raises(ValueError, match="ks"):
        solve_assignment_curve(st.graph, st.resolved, st.merge_groups, st.labels, ks=[])


def test_assignment_contract(runs):
    r, _ = runs
    _check_sheet(r["first"], r["labels"], r["graph"])


def test_placement_contract(runs):
    r, _ = runs
    pl = r["pl"]
    _check_sheet(pl.sheet, r["labels"], r["graph"])
    assert set(pl.z) == set(range(max(pl.sheet.values()) + 1))  # z 키 = 시트 번호
    zs = [pl.z[k] for k in sorted(pl.z)]
    assert zs == sorted(zs)
    rec = pl.record
    assert rec["stub"] is pl.stub
    if not pl.stub:
        assert rec["n_redundant"] == len(rec["redundant"])
        assert rec["reassigned"] is pl.reassigned
    if pl.reassigned:
        assert rec["K_after"] == r["K"]  # 재배정은 첫 배정의 K 하나로만 푼다
        assert max(pl.sheet.values()) < r["K"]
        assert rec["n_sheets_after"] == len(set(pl.sheet.values()))
        assert rec["n_reviolated"] == len(rec["reviolated"])
    else:
        assert pl.sheet is r["first"]
    assert "z_mm" not in rec  # 파일 · 반올림은 부르는 쪽 몫
    assert rec["reassign_s"] >= 0
    if not pl.reassigned and "reassign_infeasible" not in rec:
        assert rec["reassign_s"] == 0
    assert rec["z_max_mm"] == round(max(pl.z.values()), 4)


def test_placement_without_redundant_has_zero_reassign_s(runs, monkeypatch):
    # 픽스처 2장은 모두 불필요 간선이 있어 재배정한다. 없는 경우는 재검사가 빈 목록을 내게 해서 본다
    import paper_theater.geometry.recheck as recheck

    r, _ = runs
    st = r["st"]
    monkeypatch.setattr(recheck, "redundant_nonadj", lambda *a, **k: [])
    pl = place_with_recheck(
        r["first"], st.resolved, st.merge_groups, st.graph, st.labels, K=r["K"]
    )
    assert not pl.stub and not pl.reassigned
    assert pl.record["n_redundant"] == 0
    assert pl.record["reassign_s"] == 0
    assert pl.sheet is r["first"]


def test_reassigned_record_is_final_sheet_map(runs):
    # 사전등록 E2 4-2 「기록 시점」: 재배정했으면 배정 지표 (*_after) 는 재배정 배정 = 최종 시트 맵 기준
    from paper_theater.geometry.recheck import without_edges
    from paper_theater.graph.acyclic import contract_merge_groups
    from paper_theater.graph.assign_cost import assign_cost, seam_pairs
    from paper_theater.stages import REASSIGN_METRICS

    r, _ = runs
    st, pl = r["st"], r["pl"]
    rec = pl.record
    if not pl.reassigned:
        assert not any(f"{k}_after" in rec for k in REASSIGN_METRICS)
        pytest.skip(f"{r['before'].image_id}: 재배정이 일어나지 않았다")
    drop = [tuple(e) for e in rec["redundant"]]
    trimmed = without_edges(st.resolved, drop)
    again = solve_assignment_curve(
        st.graph, trimmed, st.merge_groups, st.labels, ks=[r["K"]]
    )
    assert again.sheet == pl.sheet  # 기록한 재배정 = 최종 시트 맵
    for k in REASSIGN_METRICS:
        assert rec[f"{k}_after"] == again.chosen[k]
    assert rec["total_cost_after"] == again.chosen["total"]
    assert rec["n_sheets_after"] == again.chosen["n_used"] == len(set(pl.sheet.values()))

    # pair_cost · seam_cost 는 시트 번호를 바꿔도 같다 — 최종 시트 맵에서 다시 세어 맞춘다.
    # 재배정 비용표는 재검사로 뺀 간선이 없는 그래프 (trimmed) 의 것이다
    g = contract_merge_groups(trimmed, st.merge_groups)
    cost = assign_cost(g, r["K"], seams=seam_pairs(trimmed, st.merge_groups))
    assert not set(drop) & set(cost.same_sheet_penalty)
    assert set(again.cost.same_sheet_penalty) == set(cost.same_sheet_penalty)
    on = {v: pl.sheet[v] for v in g.nx.nodes}
    assert rec["pair_cost_after"] == pytest.approx(cost.pair_cost(on), rel=1e-9, abs=1e-9)
    assert rec["seam_cost_after"] == pytest.approx(cost.seam_cost(on), rel=1e-9, abs=1e-9)


def _inputs(image_id: str):
    d = FIX / image_id
    labels = np.load(d / "labels.npz")["labels"]
    depth = np.load(d / "depth.npz")["depth"]
    return graph_from_labels(labels, depth, image_id=image_id), labels, depth


def test_resolve_stage_ilp_not_worse_than_greedy():
    pytest.importorskip("mip")
    graph, labels, depth = _inputs("p054_portrait_cc0")
    greedy = resolve_stage(graph, labels, depth, split=False).resolution
    ilp = resolve_stage(graph, labels, depth, split=False, method="ilp").resolution
    assert not ilp.has_unresolved
    assert ilp.method == "ilp"
    assert ilp.proven is True
    assert ilp.total_cost <= greedy.total_cost
    assert greedy.method == "greedy"
    assert greedy.proven is None and greedy.lower_bound is None


def test_resolve_stage_rejects_unknown_method():
    graph, labels, depth = _inputs("p054_portrait_cc0")
    with pytest.raises(ValueError, match="method"):
        resolve_stage(graph, labels, depth, split=False, method="exact")


def test_deterministic(runs):
    a, b = runs
    assert a["K"] == b["K"]
    assert a["total"] == b["total"]
    assert a["first"] == b["first"]
    assert a["pl"].z == b["pl"].z
    assert a["pl"].sheet == b["pl"].sheet
    timing = ("reassign_s",)  # 시간은 실행마다 다르다
    ra = {k: v for k, v in a["pl"].record.items() if k not in timing}
    rb = {k: v for k, v in b["pl"].record.items() if k not in timing}
    assert ra == rb
    assert list(a["pl"].record) == list(b["pl"].record)
    assert a["a"].chosen["total"] == b["total"]  # 곡선 경로와 감싼 경로가 같은 해

"""paper_theater.stages — 순환 처리 · 배정 · 배치 (+재검사) 단계 함수.

v1 픽스처 2장으로 단계 사이 계약 (``docs/pipeline-interfaces.md`` 2절) 과 결정성을 본다.
한 장에 수십 초가 걸려 (배정이 K 마다 국소 탐색) 장마다 한 번 · 두 번째 실행 한 번만 돈다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.stages import place_with_recheck, resolve_stage, solve_assignment

FIX = Path(__file__).resolve().parent / "fixtures" / "v1"
IMAGES = ("p054_portrait_cc0", "p035_object_cc0")


def _run(image_id: str) -> dict:
    d = FIX / image_id
    labels = np.load(d / "labels.npz")["labels"]
    depth = np.load(d / "depth.npz")["depth"]
    graph = graph_from_labels(labels, depth, image_id=image_id)
    st = resolve_stage(graph, labels, depth, split=False)
    cost, found, full = solve_assignment(st.graph, st.resolved, st.merge_groups, st.labels)
    pl = place_with_recheck(full, st.resolved, st.merge_groups, st.graph, st.labels)
    return {
        "labels": st.labels,
        "graph": st.graph,
        "st": st,
        "K": cost.K,
        "total": found.total,
        "first": full,
        "pl": pl,
    }


@pytest.fixture(scope="module", params=IMAGES)
def runs(request):
    return _run(request.param), _run(request.param)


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
        assert rec["n_sheets_after"] == len(set(pl.sheet.values()))
        assert rec["n_reviolated"] == len(rec["reviolated"])
    else:
        assert pl.sheet is r["first"]
    assert "z_mm" not in rec  # 파일 · 반올림은 부르는 쪽 몫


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
    assert a["pl"].record == b["pl"].record

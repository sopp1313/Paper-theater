"""scripts/run_assign_batch.py (사전등록 E2, #177) — 요약 계산 · 이어 돌리기 · 한 줄 실행.

결과 (``data/out/assign_batch/``) 는 커밋하지 않는다. 요약 · 이어 돌리기는 손으로 만든 줄로,
한 줄 실행은 ``tests/fixtures/v1`` 한 장으로 본다.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.graph.from_relation import graph_from_labels
from paper_theater.pixel.merge import merge_regions
from paper_theater.stages import (
    REASSIGN_METRICS,
    place_with_recheck,
    resolve_stage,
    solve_assignment_curve,
)

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "v1"
SMALL = "p054_portrait_cc0"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "run_assign_batch", ROOT / "scripts" / "run_assign_batch.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


B = load_script()


def _row(preset, iid, method, *, sample="confirm70", category="indoor", status="ok", **kw):
    """CSV 에서 읽은 것처럼 값이 문자열인 줄."""
    r = {c: "" for c in B.COLUMNS}
    r.update(sam_preset=preset, image_id=iid, method=method, sample=sample, category=category)
    r["status"] = status
    r.update({k: str(v) for k, v in kw.items()})
    return r


# ---------------------------------------------------------------------------
# 요약
# ---------------------------------------------------------------------------


def test_stats_median_quartiles():
    s = B.stats([1.0, 2.0, 3.0, 4.0, 5.0])
    got = (s["n"], s["median"], s["q1"], s["q3"], s["mean"], s["max"])
    assert got == (5, 3.0, 2.0, 4.0, 3.0, 5.0)
    s = B.stats([1.0, 2.0, 3.0, 4.0])  # 선형 보간
    assert (s["median"], s["q1"], s["q3"]) == (2.5, 1.75, 3.25)
    assert B.stats([])["n"] == 0 and B.stats([])["median"] is None


def test_sample_of():
    assert B.sample_of("p054_portrait_cc0") == "judged10"
    assert B.sample_of("p001_landscape_cc0") == "confirm70"


def test_summarize_samples_paired_and_exclusions():
    rows = [
        # 확인용 2장, 판정 1장 — 그리디 · 정확해
        _row("default", "a", "greedy", K=3, total=10.0, place_ok=1, z_max_mm=7.0),
        _row("default", "a", "ilp", K=4, total=8.0, place_ok=1, z_max_mm=7.0, cycle_proven=1),
        _row("default", "b", "greedy", K=5, total=20.0, place_ok=0, category="object"),
        _row("default", "b", "ilp", K=5, total=20.0, place_ok=0, cycle_proven=0,
             category="object"),
        _row("default", "j", "greedy", K=2, total=30.0, place_ok=1, z_max_mm=3.0,
             sample="judged10"),
        _row("default", "j", "ilp", status="failed", failed_stage="cycles", error="boom",
             sample="judged10"),
    ]
    s = B.summarize(rows)
    d = s["presets"]["default"]
    g, e = d["methods"]["greedy"], d["methods"]["ilp"]

    # 표본 구분: confirm70 = a, b · judged10 = j · all80 = 셋
    assert g["samples"]["confirm70"]["n"] == 2
    assert g["samples"]["judged10"]["n"] == 1
    assert g["samples"]["all80"]["n"] == 3
    assert g["samples"]["confirm70"]["metrics"]["K"]["median"] == 4.0
    assert g["samples"]["all80"]["metrics"]["total"]["median"] == 20.0
    assert g["samples"]["all80"]["metrics"]["total"]["q1"] == 15.0
    # 배치 불가는 빼지 않는다 — 배치 지표만 비어 있어 그 열의 개수가 준다
    assert g["samples"]["all80"]["metrics"]["z_max_mm"]["n"] == 2
    assert g["samples"]["all80"]["n_place_not_ok"] == 1
    assert g["samples"]["all80"]["place_not_ok_ids"] == ["b"]
    # 유형별 중앙값
    assert g["samples"]["confirm70"]["by_category"]["indoor"]["total"] == 10.0
    assert g["samples"]["confirm70"]["by_category"]["object"]["total"] == 20.0
    # 실패는 분포에서 빼고 개수 · 단계를 적는다
    assert e["n_failed"] == 1 and e["failed"][0]["failed_stage"] == "cycles"
    assert e["samples"]["judged10"]["n"] == 0
    assert e["samples"]["all80"]["n_cycle_not_proven"] == 1
    assert e["samples"]["all80"]["cycle_not_proven_ids"] == ["b"]
    # 그리디는 증명 열이 비어 있어 0 으로 세지 않는다
    assert g["samples"]["all80"]["n_cycle_not_proven"] == 0

    # 짝 차이 (ilp − greedy): 두 방법 모두 ok 인 a, b 만
    p = d["paired"]["all80"]
    assert p["n_pairs"] == 2
    assert p["metrics"]["total"]["n"] == 2
    assert (p["metrics"]["total"]["median"], p["metrics"]["total"]["max"]) == (-1.0, 0.0)
    assert (p["metrics"]["K"]["n_pos"], p["metrics"]["K"]["n_zero"]) == (1, 1)
    assert d["paired"]["judged10"]["n_pairs"] == 0


def test_summarize_keeps_presets_apart():
    rows = [
        _row("default", "a", "greedy", total=1.0),
        _row("week3", "a", "greedy", total=100.0),
    ]
    s = B.summarize(rows)["presets"]
    assert s["default"]["methods"]["greedy"]["samples"]["all80"]["metrics"]["total"]["max"] == 1.0
    assert s["week3"]["methods"]["greedy"]["samples"]["all80"]["metrics"]["total"]["max"] == 100.0
    assert s["default"]["paired"] == {}  # 정확해 줄이 없으면 짝을 내지 않는다


# ---------------------------------------------------------------------------
# 이어 돌리기
# ---------------------------------------------------------------------------


def test_todo_skips_ok_and_reruns_failed():
    rows = [
        _row("default", "a", "greedy"),
        _row("default", "a", "ilp", status="failed", failed_stage="assign", error="x"),
    ]
    keys = [("default", "a", "greedy"), ("default", "a", "ilp"), ("default", "b", "greedy")]
    assert B.todo(keys, rows) == [("default", "a", "ilp"), ("default", "b", "greedy")]


def test_put_replaces_failed_row_and_drops_its_curve():
    rows = [
        _row("default", "a", "greedy"),
        _row("default", "a", "ilp", status="failed", failed_stage="assign", error="x"),
    ]
    rows = B.put(rows, _row("default", "a", "ilp", total=5.0))
    assert len(rows) == 2
    assert all(r["status"] == "ok" for r in rows)
    rows = B.put(rows, _row("default", "a", "greedy", status="failed", failed_stage="place"))
    curves = [
        {"sam_preset": "default", "image_id": "a", "method": "greedy", "K": "1"},
        {"sam_preset": "default", "image_id": "a", "method": "ilp", "K": "1"},
        {"sam_preset": "default", "image_id": "z", "method": "ilp", "K": "1"},
    ]
    kept = B.keep_curves(curves, rows)
    assert [(c["image_id"], c["method"]) for c in kept] == [("a", "ilp")]


def test_csv_roundtrip_and_column_guard(tmp_path):
    path = tmp_path / "rows.csv"
    rows = [_row("default", "a", "greedy", K=3)]
    B.write_csv(path, B.COLUMNS, rows)
    assert B.read_csv(path, B.COLUMNS) == rows
    assert B.read_csv(tmp_path / "none.csv", B.COLUMNS) == []
    with pytest.raises(SystemExit):
        B.read_csv(path, B.COLUMNS[:-1])


# ---------------------------------------------------------------------------
# 한 줄 실행
# ---------------------------------------------------------------------------


def _inputs():
    d = FIX / SMALL
    return np.load(d / "labels.npz")["labels"], np.load(d / "depth.npz")["depth"]


@pytest.fixture(scope="module")
def direct():
    """stages 를 직접 부른 결과 (run_one 과 같은 병합 · 그래프)."""
    labels, depth = _inputs()
    m = merge_regions(labels, depth, CFG.pixel.merge_depth_range_tau)
    g = graph_from_labels(m.labels, depth, image_id=SMALL)
    st = resolve_stage(g, m.labels, depth, split=False)
    a = solve_assignment_curve(st.graph, st.resolved, st.merge_groups, st.labels)
    pl = place_with_recheck(
        a.sheet, st.resolved, st.merge_groups, st.graph, st.labels, K=a.cost.K
    )
    return g, a, pl


def _final(a, pl) -> dict:
    """최종 시트 맵 기준 배정 지표 (재배정했으면 재배정 배정, 아니면 첫 배정)."""
    if pl.reassigned:
        out = {k: pl.record[f"{k}_after"] for k in REASSIGN_METRICS}
        out.update(total=pl.record["total_cost_after"], n_used=pl.record["n_sheets_after"])
    else:
        out = {k: a.chosen[k] for k in REASSIGN_METRICS}
        out.update(total=a.found.total, n_used=len(set(a.sheet.values())))
    return out


def _check_row(row, curve, direct):
    g, a, pl = direct
    tags = {"category", "sample", "status", "failed_stage", "error", "time_limit_s"}
    missing = set(B.COLUMNS) - set(B.KEY) - tags - set(row)
    assert not missing
    assert row["K"] == a.cost.K
    assert row["reassigned"] == int(pl.reassigned)
    final = _final(a, pl)
    for k in ("total", "n_used", "pair_cost", "depth_cost", "seam_cost"):
        assert row[k] == final[k], k
    for k in ("n_floating", "support_px", "width_px"):
        assert row[k] == ("" if final[k] is None else final[k]), k
    assert row["n_used"] == len(set(pl.sheet.values()))  # 최종 시트 맵
    assert row["n_vertices"] == len(g)
    assert len(curve) == CFG.max_sheets_by_thickness
    assert [c["total"] for c in curve] == [c["total"] for c in a.curve]
    assert row["cycles_s"] >= 0 and row["assign_s"] >= 0 and row["place_s"] >= row["reassign_s"]
    if row["place_ok"]:
        assert row["z_max_mm"] != ""
    # 재배정은 첫 배정의 K 하나로만 푼다 — K_after 는 늘 K, 재배정이 없으면 빈 칸
    if row["reassigned"] == 1:
        assert row["K_after"] == row["K"]
    else:
        assert row["K_after"] == ""


def test_run_one_greedy_matches_stages(direct):
    labels, depth = _inputs()
    row, curve = B.run_one(labels, depth, SMALL, "greedy", 120.0)
    _check_row(row, curve, direct)
    assert row["cycle_proven"] == "" and row["cycle_lower_bound"] == ""


def test_run_one_reassigned_rows_use_final_sheet_map(direct):
    # 사전등록 E2 4-2 「기록 시점」: 재배정한 장의 배정 지표는 재배정 배정 (첫 배정이 아니다).
    # curve.csv 는 첫 배정의 곡선 그대로
    _, a, pl = direct
    if not pl.reassigned:
        pytest.skip(f"{SMALL}: 재배정이 일어나지 않았다")
    labels, depth = _inputs()
    row, curve = B.run_one(labels, depth, SMALL, "greedy", 120.0)
    assert row["reassigned"] == 1 and row["place_ok"] == 1
    assert row["total"] == pl.record["total_cost_after"]
    assert row["n_used"] == pl.record["n_sheets_after"] == len(set(pl.sheet.values()))
    for k in REASSIGN_METRICS:
        v = pl.record[f"{k}_after"]
        assert row[k] == ("" if v is None else v), k
    assert row["z_max_mm"] == pl.record["z_max_mm"]  # 배치 지표와 같은 시트 맵
    assert curve == [{**c, "seconds": curve[i]["seconds"]} for i, c in enumerate(a.curve)]


def test_run_one_ilp(direct):
    pytest.importorskip("mip")
    labels, depth = _inputs()
    row, curve = B.run_one(labels, depth, SMALL, "ilp", 120.0)
    assert len(curve) == CFG.max_sheets_by_thickness
    assert row["cycle_proven"] in (0, 1)
    assert row["cycle_lower_bound"] != ""
    assert row["cycle_lower_bound"] <= row["cycle_cost"] + 1e-6  # 하한 ≤ 찾은 비용
    if row["cycle_proven"] == 1:
        assert row["cycle_lower_bound"] == pytest.approx(row["cycle_cost"])


def test_run_one_wraps_stage_errors():
    labels, depth = _inputs()
    with pytest.raises(B.StageError) as ei:
        B.run_one(labels, depth[:10], SMALL, "greedy", 120.0)  # 크기가 다른 깊이맵
    assert ei.value.stage in B.STAGES

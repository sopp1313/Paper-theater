"""scripts/run_pareto.py (사전등록 E7, #198) — 스모크: 줄 수 · 열 · 이어 돌리기 · 시간 파일럿 출력.

``tests/fixtures/v1`` 한 장을 게이트 배치 산출물 모양 (``<root>/default/<id>/labels.npy`` ·
``<root>/_shared/<id>/depth.npz`` · E2 ``<root>/assign_batch/rows.csv``) 으로 임시 폴더에 놓고
λ_d 2단계 × 연결성 2 × K 1개만 돌린다.
"""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.config import CFG

pytest.importorskip("mip")

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "v1"
SMALL = "p054_portrait_cc0"
M_STAR = 3


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


P = _load("run_pareto")
G1 = _load("run_g1_batch")


@pytest.fixture
def root(tmp_path):
    """임시 data/out — 라벨 · 깊이 · E2 rows.csv (m* = M_STAR)."""
    d = tmp_path / "default" / SMALL
    d.mkdir(parents=True)
    np.save(d / "labels.npy", np.load(FIX / SMALL / "labels.npz")["labels"])
    params = {G1.PRESET_PARAM_KEYS[k]: v for k, v in CFG.pixel.sam_preset("default").items()}
    (d / "regions.json").write_text(json.dumps({"params": params}), encoding="utf-8")
    s = tmp_path / "_shared" / SMALL
    s.mkdir(parents=True)
    np.savez(s / "depth.npz", depth=np.load(FIX / SMALL / "depth.npz")["depth"])
    e2 = tmp_path / "assign_batch"
    e2.mkdir()
    with (e2 / "rows.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["sam_preset", "image_id", "method", "status", "n_used"])
        w.writeheader()
        w.writerow(dict(sam_preset="default", image_id=SMALL, method="greedy", status="ok",
                        n_used=M_STAR))
        w.writerow(dict(sam_preset="default", image_id=SMALL, method="ilp", status="ok",
                        n_used=M_STAR + 5))
        w.writerow(dict(sam_preset="week3", image_id=SMALL, method="greedy", status="ok",
                        n_used=M_STAR + 7))
    return tmp_path


def _args(root, *extra):
    return ["--ids", SMALL, "--lambdas", "0,1", "--k-offsets", "0", "--time-limit", "30",
            "--out-root", str(root), *extra]


def _read(path):
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        return reader.fieldnames, list(reader)


def test_smoke_rows_columns_and_resume(root):
    P.main(_args(root))
    path = root / P.OUT_NAME / "rows.csv"
    cols, rows = _read(path)
    assert cols == P.COLUMNS
    assert (root / P.OUT_NAME / "run.log").exists()

    # λ_d 2 × 연결성 2 × K 1 정수계획 + 구간 DP 1
    assert len(rows) == 2 * 2 * 1 + 1
    ilp = [r for r in rows if r["method"] == "ilp"]
    dp = [r for r in rows if r["method"] == "interval_dp"]
    assert len(ilp) == 4 and len(dp) == 1
    assert {(r["lambda_d"], r["connectivity"]) for r in ilp} == {
        ("0", "0"), ("0", "1"), ("1", "0"), ("1", "1")
    }
    for r in rows:
        assert r["image_id"] == SMALL and r["sample"] == "judged10"
        assert r["m_star"] == str(M_STAR) and r["K"] == str(M_STAR)
        assert r["status"] in ("ok", "timeout_feasible", "timeout_nosol", "infeasible")
        assert r["error"] == "" and int(r["n_vertices"]) > 0
        has_sheet = r["status"] in ("ok", "timeout_feasible")
        for m in P.METRICS:
            assert (r[m] != "") == has_sheet
        if has_sheet:
            assert 1 <= int(r["n_used"]) <= int(r["K"])
            assert float(r["violated_w"]) >= 0 and float(r["depth_var"]) >= 0
    assert dp[0]["lambda_d"] == "" and dp[0]["connectivity"] == "0"
    assert dp[0]["status"] == "ok" and dp[0]["proven"] == ""
    # 구간 DP 의 depth_var 는 DP 비용 그대로 (같은 축약 그래프에서 잰다)
    assert float(dp[0]["depth_var"]) == pytest.approx(float(dp[0]["objective"]))
    # λ_d = 0, 연결성 끔: 목적의 가림 항 = violated_w (분절 항이 더해질 뿐) → objective ≥ violated_w
    r0 = next(r for r in ilp if r["lambda_d"] == "0" and r["connectivity"] == "0")
    if r0["status"] == "ok":
        assert float(r0["objective"]) >= float(r0["violated_w"]) - 1e-6

    # 이어 돌리기 — 두 번째 실행은 새 줄 0, 파일 내용 그대로
    before = path.read_text(encoding="utf-8")
    P.main(_args(root))
    assert path.read_text(encoding="utf-8") == before
    assert "새로 쓴 줄 0" in (root / P.OUT_NAME / "run.log").read_text(encoding="utf-8")


def test_resume_reruns_failed_row(root):
    P.main(_args(root, "--lambdas", "0"))
    path = root / P.OUT_NAME / "rows.csv"
    _, rows = _read(path)
    target = next(r for r in rows if r["method"] == "ilp" and r["connectivity"] == "0")
    target.update(status="failed", error="boom", objective="", violated_w="")
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=P.COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    P.main(_args(root, "--lambdas", "0"))
    _, again = _read(path)
    assert len(again) == len(rows)
    assert all(r["status"] != "failed" for r in again)


def test_missing_m_star_is_a_photo_failure(root):
    e2 = root / "empty.csv"
    e2.write_text("sam_preset,image_id,method,status,n_used\n", encoding="utf-8")
    assert P.main(_args(root, "--e2-rows", str(e2))) == 1
    _, rows = _read(root / P.OUT_NAME / "rows.csv")
    assert len(rows) == 1
    assert rows[0]["status"] == "failed" and rows[0]["method"] == ""
    assert rows[0]["error"].startswith("m* 없음")


def test_time_only_prints_times_not_metrics(root, capsys):
    P.main(_args(root, "--time-only", "--lambdas", "0"))
    out = capsys.readouterr().out
    assert (root / P.PILOT_NAME / "rows.csv").exists()
    assert not (root / P.OUT_NAME).exists()
    assert SMALL in out and "전체 풀이 시간 합" in out and "확인용 70장 예상 시간" in out
    for word in ("violated", "depth_var", "n_floating", "objective", "n_used"):
        assert word not in out

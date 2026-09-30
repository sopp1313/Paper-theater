"""G1 배치 스크립트 — 분할·깊이 산출물을 미리 둔 toy 로 통계 단계와 건너뛰기·실패 처리를 본다.

분할·깊이 모델은 부르지 않는다. 산출물이 있으면 건너뛰는 것이 스크립트 계약이므로,
labels.npy / depth.npz 를 미리 두면 모델 없이 끝까지 돈다.
"""

from __future__ import annotations

import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
FIX = ROOT / "tests" / "fixtures"
SCRIPT = ROOT / "scripts" / "run_g1_batch.py"


def _run(raw: Path, out: Path, *taus: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(raw), "--out", str(out), "--tau", *(taus or ("0.05", "0.5"))],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def _prepare(tmp_path: Path) -> tuple[Path, Path]:
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for name in ("toy", "broken"):
        Image.fromarray((depth * 255).astype(np.uint8)).save(raw / f"{name}.png")
        (out / name).mkdir(parents=True)
        np.save(out / name / "labels.npy", labels)
    np.savez(out / "toy" / "depth.npz", depth=depth)
    # 크기가 다른 깊이맵 → 통계 단계에서 실패해야 한다
    np.savez(out / "broken" / "depth.npz", depth=depth[:32])
    return raw, out


def test_batch_writes_csvs_and_logs_failures(tmp_path):
    raw, out = _prepare(tmp_path)
    proc = _run(raw, out)
    assert proc.returncode == 1, proc.stdout + proc.stderr

    with (out / "cycle_stats.csv").open(encoding="utf-8") as f:
        cycle = list(csv.DictReader(f))
    assert [(r["image_id"], r["edge_scope"]) for r in cycle] == [("toy", "adj"), ("toy", "all")]
    assert cycle[0]["n_scc_ge3"] == "1"

    with (out / "merge_sweep.csv").open(encoding="utf-8") as f:
        sweep = list(csv.DictReader(f))
    assert len(sweep) == 4  # τ 2개 × adj/all
    assert {r["image_id"] for r in sweep} == {"toy"}
    assert all(float(r["t0_s"]) >= 0 and float(r["t1_s"]) >= 0 for r in sweep)

    log = (out / "g1_batch.log").read_text(encoding="utf-8")
    assert "broken" in log and "실패 (stats)" in log
    assert "Traceback" in log
    assert not (out / "broken" / "g1_stats.json").exists()


def test_batch_reuses_existing_stats(tmp_path):
    raw, out = _prepare(tmp_path)
    _run(raw, out)
    stats = out / "toy" / "g1_stats.json"
    before = stats.stat().st_mtime_ns

    _run(raw, out)
    assert stats.stat().st_mtime_ns == before

    # τ 목록이 달라지면 다시 만든다
    _run(raw, out, "0.1")
    assert stats.stat().st_mtime_ns != before


def test_category_column_comes_from_sources_csv(tmp_path):
    """참고값을 유형별로 나눠 보려고 SOURCES.csv 의 type 을 끝 열에 붙인다."""
    raw, out = _prepare(tmp_path)
    (raw / "SOURCES.csv").write_text("image_id,type\ntoy,object\n", encoding="utf-8")
    _run(raw, out)
    with (out / "cycle_stats.csv").open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cycle = list(reader)
    assert reader.fieldnames[-1] == "category"
    assert {r["category"] for r in cycle} == {"object"}
    assert "adj · object: 1/1장" in (out / "g1_batch.log").read_text(encoding="utf-8")

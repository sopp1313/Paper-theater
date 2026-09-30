"""게이트 배치 스크립트 — 분할·깊이 산출물을 미리 둔 toy 로 통계 단계와 건너뛰기·실패 처리를 본다.

분할·깊이 모델은 부르지 않는다. 산출물이 있으면 건너뛰는 것이 스크립트 계약이므로,
<preset>/<id>/labels.npy · depth.npz 를 미리 두면 모델 없이 끝까지 돈다.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
FIX = ROOT / "tests" / "fixtures"
SCRIPT = ROOT / "scripts" / "run_g1_batch.py"
PRESETS = ("default", "week3")


def _run(raw: Path, out: Path, *extra: str, taus=("0.05", "0.5")) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(SCRIPT), str(raw), "--out", str(out), "--tau", *taus, *extra],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
    )


def _place(out: Path, preset: str, name: str, labels, depth) -> None:
    folder = out / preset / name
    folder.mkdir(parents=True)
    np.save(folder / "labels.npy", labels)
    np.savez(folder / "depth.npz", depth=depth)


def _prepare(tmp_path: Path, names=("toy", "broken")) -> tuple[Path, Path]:
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for name in names:
        Image.fromarray((depth * 255).astype(np.uint8)).save(raw / f"{name}.png")
        for preset in PRESETS:
            # 크기가 다른 깊이맵 → 통계 단계에서 실패해야 한다
            _place(out, preset, name, labels, depth[:32] if name == "broken" else depth)
    return raw, out


def _csv(path: Path) -> tuple[list[str], list[dict]]:
    with path.open(encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    return list(reader.fieldnames), rows


def test_batch_writes_csvs_and_logs_failures(tmp_path):
    raw, out = _prepare(tmp_path)
    proc = _run(raw, out)
    assert proc.returncode == 1, proc.stdout + proc.stderr

    _, cycle = _csv(out / "cycle_stats.csv")
    assert [(r["sam_preset"], r["image_id"], r["edge_scope"]) for r in cycle] == [
        (p, "toy", s) for p in PRESETS for s in ("adj", "all")
    ]
    assert cycle[0]["n_scc_ge3"] == "1"

    _, sweep = _csv(out / "merge_sweep.csv")
    assert len(sweep) == 8  # 프리셋 2 × τ 2 × adj/all
    assert all(float(r["t0_s"]) >= 0 and float(r["t1_s"]) >= 0 for r in sweep)

    _, g3 = _csv(out / "g3_stats.csv")
    assert [(r["sam_preset"], r["tau"]) for r in g3] == [
        (p, t) for p in PRESETS for t in ("raw", "0.05")
    ]
    assert g3[0]["d_all_px"] == "246"

    _, free = _csv(out / "freedom.csv")
    assert {r["method"] for r in free} == {"A_adj", "B_all"}
    _, curve = _csv(out / "freedom_curve.csv")
    assert curve and all(int(r["k"]) >= 1 for r in curve)

    log = (out / "g1_batch.log").read_text(encoding="utf-8")
    assert "broken" in log and "실패 (stats)" in log
    assert "Traceback" in log
    assert not (out / "default" / "broken" / "g1_stats.json").exists()

    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["is_judged"] is False  # --sample all 은 참고값이다
    assert set(summary["presets"]) == set(PRESETS)


def test_batch_reuses_existing_stats(tmp_path):
    raw, out = _prepare(tmp_path, ("toy",))
    _run(raw, out)
    stats = out / "default" / "toy" / "g1_stats.json"
    before = stats.stat().st_mtime_ns

    _run(raw, out)
    assert stats.stat().st_mtime_ns == before

    # τ 목록이 달라지면 다시 만든다
    _run(raw, out, taus=("0.1",))
    assert stats.stat().st_mtime_ns != before


def test_single_preset_touches_only_its_folder(tmp_path):
    raw, out = _prepare(tmp_path, ("toy",))
    assert _run(raw, out, "--sam-preset", "week3").returncode == 0
    assert (out / "week3" / "toy" / "g1_stats.json").exists()
    assert not (out / "default" / "toy" / "g1_stats.json").exists()
    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["sam_presets"] == ["week3"] and summary["is_judged"] is False


def test_judged_sample_needs_all_ten_images(tmp_path):
    """판정 표본이 폴더에 다 없으면 판정을 내지 않고 종료 코드 1."""
    raw, out = _prepare(tmp_path, ("p021_indoor_cc0",))
    proc = _run(raw, out, "--sample", "judged")
    assert proc.returncode == 1
    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["is_judged"] is False
    assert len(summary["missing"]) == 9
    assert "참고값 — 판정 조건 미충족" in (out / "g1_batch.log").read_text(encoding="utf-8")


def test_category_column_comes_from_sources_csv(tmp_path):
    """참고값을 유형별로 나눠 보려고 SOURCES.csv 의 type 을 끝 열에 붙인다."""
    raw, out = _prepare(tmp_path, ("toy",))
    (raw / "SOURCES.csv").write_text("image_id,type\ntoy,object\n", encoding="utf-8")
    _run(raw, out)
    fields, cycle = _csv(out / "cycle_stats.csv")
    assert fields[-2:] == ["sam_preset", "category"]
    assert {r["category"] for r in cycle} == {"object"}
    assert "adj · object: 1/1장" in (out / "g1_batch.log").read_text(encoding="utf-8")

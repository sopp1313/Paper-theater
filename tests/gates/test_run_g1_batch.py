"""게이트 배치 스크립트 — 분할·깊이 산출물을 미리 둔 toy 로 통계 단계와 건너뛰기·실패 처리를 본다.

분할·깊이 모델은 부르지 않는다. 산출물이 있으면 건너뛰는 것이 스크립트 계약이므로,
<preset>/<id>/labels.npy 와 _shared/<id>/depth.npz 를 미리 두면 모델 없이 끝까지 돈다.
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


def _place(out: Path, name: str, labels, depth) -> None:
    for preset in PRESETS:
        folder = out / preset / name
        folder.mkdir(parents=True)
        np.save(folder / "labels.npy", labels)
    shared = out / "_shared" / name
    shared.mkdir(parents=True)
    np.savez(shared / "depth.npz", depth=depth)


def _prepare(tmp_path: Path, names=("toy", "broken")) -> tuple[Path, Path]:
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    raw, out = tmp_path / "raw", tmp_path / "out"
    raw.mkdir()
    for name in names:
        Image.fromarray((depth * 255).astype(np.uint8)).save(raw / f"{name}.png")
        # 크기가 다른 깊이맵 → 통계 단계에서 실패해야 한다
        _place(out, name, labels, depth[:32] if name == "broken" else depth)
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
    assert {(r["tau"], r["method"]) for r in free} == {
        (t, m) for t in ("raw", "0.05") for m in ("A_adj", "B_all")
    }
    _, curve = _csv(out / "freedom_curve.csv")
    assert curve and all(int(r["k"]) >= 1 for r in curve)

    log = (out / "g1_batch.log").read_text(encoding="utf-8")
    assert "broken" in log and "실패 (stats)" in log
    assert "Traceback" in log
    assert not (out / "default" / "broken" / "g1_stats.json").exists()

    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["is_judged"] is False  # 판정 표본 10장이 폴더에 없다
    assert set(summary["reference"]["presets"]) == set(PRESETS)
    assert set(summary["reference"]["presets"]["default"]["freedom"]) == {"raw", "0.05"}
    assert summary["judged"]["presets"]["default"]["g1"]["num_images"] == 0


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
    _run(raw, out, "--sam-preset", "week3")
    assert (out / "week3" / "toy" / "g1_stats.json").exists()
    assert not (out / "default" / "toy" / "g1_stats.json").exists()
    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["sam_presets"] == ["week3"] and summary["is_judged"] is False


def test_depth_is_shared_across_presets(tmp_path):
    """깊이는 SAM 프리셋과 무관하다. _shared 한 벌을 두 프리셋이 읽는다."""
    raw, out = _prepare(tmp_path, ("toy",))
    assert _run(raw, out).returncode == 1  # 판정 표본이 없어 1, 실패는 없다
    assert not (out / "default" / "toy" / "depth.npz").exists()
    for preset in PRESETS:
        assert (out / preset / "toy" / "g1_stats.json").exists()
    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["failed"] == []


def test_judged_sample_is_split_from_reference(tmp_path):
    """폴더에 판정 표본이 일부만 있으면 판정은 보류하고, 참고값은 전체로 낸다."""
    raw, out = _prepare(tmp_path, ("p021_indoor_cc0", "toy"))
    proc = _run(raw, out)
    assert proc.returncode == 1
    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["is_judged"] is False
    assert len(summary["missing"]) == 9
    assert summary["judged"]["presets"]["default"]["g1"]["num_images"] == 1
    assert summary["reference"]["presets"]["default"]["g1"]["num_images"] == 2
    _, cycle = _csv(out / "cycle_stats.csv")
    assert {(r["image_id"], r["judged"]) for r in cycle} == {("p021_indoor_cc0", "1"), ("toy", "0")}
    assert "참고값 — 판정 조건 미충족" in (out / "g1_batch.log").read_text(encoding="utf-8")


def test_category_column_comes_from_sources_csv(tmp_path):
    """참고값을 유형별로 나눠 보려고 SOURCES.csv 의 type 을 끝 열에 붙인다."""
    raw, out = _prepare(tmp_path, ("toy",))
    (raw / "SOURCES.csv").write_text("image_id,type\ntoy,object\n", encoding="utf-8")
    _run(raw, out)
    fields, cycle = _csv(out / "cycle_stats.csv")
    assert fields[-3:] == ["sam_preset", "category", "judged"]
    assert {r["category"] for r in cycle} == {"object"}
    assert "adj · object: 1/1장" in (out / "g1_batch.log").read_text(encoding="utf-8")


def test_ids_limits_images_and_withholds_verdict(tmp_path):
    """--ids 는 지정한 사진만 돌리고, 판정은 보류한다 (참고값만)."""
    raw, out = _prepare(tmp_path, ("p021_indoor_cc0", "toy"))
    proc = _run(raw, out, "--ids", "toy")
    assert proc.returncode == 0, proc.stdout + proc.stderr
    summary = json.loads((out / "gate_summary.json").read_text(encoding="utf-8"))
    assert summary["ids"] == ["toy"] and summary["num_images"] == 1
    assert summary["is_judged"] is False and summary["missing"] == []
    assert not (out / "default" / "p021_indoor_cc0" / "g1_stats.json").exists()
    assert "--ids 지정, 판정 보류" in (out / "g1_batch.log").read_text(encoding="utf-8")


def test_ids_rejects_unknown_image(tmp_path):
    raw, out = _prepare(tmp_path, ("toy",))
    proc = _run(raw, out, "--ids", "toy,nope")
    assert proc.returncode == 2
    assert "nope" in proc.stderr

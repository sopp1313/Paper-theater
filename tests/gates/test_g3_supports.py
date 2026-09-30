"""g3_supports.py 단독 확인 스크립트 — 새 폴더 구조를 읽고, 판정은 쓰지 않는다.

정의(층·조각·프레임·분모) 테스트는 tests/graph/test_supports.py 에 있다.
판정은 run_g1_batch.py 한 곳에서만 나온다 (tests/gates/test_run_g1_batch.py).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures"
_spec = importlib.util.spec_from_file_location(
    "g3_supports", ROOT / "scripts" / "gates" / "g3_supports.py"
)
g3 = importlib.util.module_from_spec(_spec)
sys.modules["g3_supports"] = g3
_spec.loader.exec_module(g3)


@pytest.fixture
def out_dir(tmp_path):
    """toy 를 run_g1_batch 구조로 둔다 — <preset>/toy/labels.npy, _shared/toy/depth.npz."""
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    for preset in ("default", "week3"):
        (tmp_path / preset / "toy").mkdir(parents=True)
        np.save(tmp_path / preset / "toy" / "labels.npy", labels)
    (tmp_path / "default" / "toy__sweepC").mkdir()  # --all 이 건너뛰어야 한다
    (tmp_path / "_shared" / "toy").mkdir(parents=True)
    np.savez(tmp_path / "_shared" / "toy" / "depth.npz", depth=depth)
    return tmp_path


def _main(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["g3_supports.py", *argv])
    return g3.main()


def test_reads_new_layout_and_writes_no_verdict(out_dir, monkeypatch, tmp_path, capsys):
    path = tmp_path / "g3.json"
    assert _main(monkeypatch, "--all", "--out", str(out_dir), "--json", str(path)) == 0
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["sam_presets"] == ["default", "week3"]
    assert rec["num_requested"] == 1  # toy__sweepC 는 빠진다
    assert set(rec["summaries"]["default"]) == {"raw", "0.05"}
    assert "verdict" not in rec
    assert all("passed" not in s for t in rec["summaries"].values() for s in t.values())
    out = capsys.readouterr().out
    assert "run_g1_batch.py" in out
    assert "통과" not in out and "미달" not in out


def test_uses_the_same_function_as_the_batch(out_dir):
    """값이 run_g1_batch 와 같은 src 함수(supports.g3_rows)에서 나온다."""
    from paper_theater.graph.supports import g3_rows

    labels = np.load(out_dir / "default" / "toy" / "labels.npy")
    depth = np.load(out_dir / "_shared" / "toy" / "depth.npz")["depth"]
    expected = g3_rows(labels, depth, image_id="toy")
    assert g3.measure(out_dir, "default", "toy") == expected


def test_missing_depth_is_skipped(out_dir, monkeypatch, tmp_path):
    (out_dir / "_shared" / "toy" / "depth.npz").unlink()
    path = tmp_path / "g3.json"
    assert _main(monkeypatch, "toy", "--out", str(out_dir), "--json", str(path)) == 1
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["skipped"] == {"default": ["toy"], "week3": ["toy"]}

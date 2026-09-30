"""g3_supports.py 실행기 테스트 — 산출물 읽기와 판정 기록만 본다.

정의(층·조각·프레임·분모) 테스트는 tests/graph/test_supports.py 에 있다.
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


def test_judged_taus_are_raw_and_005():
    """docs/gates.md G3 — 두 그래프 모두 기준을 넘어야 통과."""
    assert sorted(g3.JUDGED_TAUS) == ["0.05", "raw"]


@pytest.fixture
def out_dir(tmp_path, monkeypatch):
    """toy 를 raw 와 τ=0.05 두 벌로 둔다 (병합은 하지 않고 같은 라벨맵)."""
    labels = np.load(FIX / "toy_labels.npy")
    depth = np.load(FIX / "toy_depth.npy")
    folder = tmp_path / "toy"
    (folder / "tau_0.05").mkdir(parents=True)
    np.save(folder / "labels.npy", labels)
    np.save(folder / "tau_0.05" / "labels.npy", labels)
    np.savez(folder / "depth.npz", depth=depth)
    (tmp_path / "toy__sweepC").mkdir()  # --all 이 건너뛰어야 한다
    monkeypatch.setattr(type(g3.CFG), "data_out_dir", property(lambda self: tmp_path))
    return tmp_path


def _main(monkeypatch, *argv) -> int:
    monkeypatch.setattr(sys, "argv", ["g3_supports.py", *argv])
    return g3.main()


def test_measures_both_taus_and_writes_json(out_dir, monkeypatch, tmp_path):
    path = tmp_path / "g3.json"
    assert _main(monkeypatch, "--all", "--json", str(path)) == 0
    rec = json.loads(path.read_text(encoding="utf-8"))
    assert rec["num_images"] == 1
    assert set(rec["summaries"]) == {"raw", "0.05"}
    assert rec["criteria"]["denominator"] == "D_all"
    assert rec["verdict"] in {"pass", "fail"}


def test_other_taus_are_reference_only(out_dir, monkeypatch, tmp_path):
    path = tmp_path / "g3.json"
    _main(monkeypatch, "toy", "--tau", "raw", "--json", str(path))
    assert json.loads(path.read_text(encoding="utf-8"))["verdict"] == "reference"


def test_missing_tau_withholds_verdict(out_dir, monkeypatch, tmp_path):
    """한 τ 라도 없으면 그 사진은 빠지고, 판정을 내지 않는다."""
    (out_dir / "toy" / "tau_0.05" / "labels.npy").unlink()
    path = tmp_path / "g3.json"
    assert _main(monkeypatch, "toy", "--json", str(path)) == 1
    assert json.loads(path.read_text(encoding="utf-8"))["verdict"] == "no_data"

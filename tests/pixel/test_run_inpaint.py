"""run_inpaint.py 의 띠 폭 선택 (#106) — 아무것도 안 주면 g* 에서 드러나는 폭이다."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import pytest

from paper_theater.config import CFG
from paper_theater.pixel.band import compute_band_width_px

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run_inpaint():
    spec = importlib.util.spec_from_file_location(
        "run_inpaint", ROOT / "scripts" / "run_inpaint.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _args(**over):
    base = {"band_px": None, "gap_mm": None, "pair_gap_json": None}
    base.update(over)
    return argparse.Namespace(**base)


def test_default_band_is_gstar_width(run_inpaint):
    width_px, label = run_inpaint.load_band_spec(_args())
    assert width_px == pytest.approx(compute_band_width_px(CFG.placement.gstar_mm))
    assert width_px < CFG.max_exposure_band_px
    assert "g*" in label


def test_explicit_options_still_win(run_inpaint, tmp_path):
    assert run_inpaint.load_band_spec(_args(band_px=30.0))[0] == 30.0
    width_px, _ = run_inpaint.load_band_spec(_args(gap_mm=3.0))
    assert width_px == pytest.approx(compute_band_width_px(3.0))
    pairs = tmp_path / "gaps.json"
    pairs.write_text(json.dumps({"0>1": 3.0, "2>1": 5.0}), encoding="utf-8")
    widths, _ = run_inpaint.load_band_spec(_args(pair_gap_json=str(pairs)))
    assert widths == {
        (0, 1): pytest.approx(compute_band_width_px(3.0)),
        (2, 1): pytest.approx(compute_band_width_px(5.0)),
    }

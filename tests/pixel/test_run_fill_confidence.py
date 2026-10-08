"""run_fill_confidence.py 가 쓰는 표시용 PNG 와 c_pairs.json 형식 (#81)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from paper_theater.config import CFG
from paper_theater.pixel.band import compute_band_width_px

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run_fc():
    spec = importlib.util.spec_from_file_location(
        "run_fill_confidence", ROOT / "scripts" / "run_fill_confidence.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_display_png_gray_is_c_and_alpha_marks_band(run_fc, tmp_path):
    c = np.array([[0.0, 0.5, 1.0, np.nan]], np.float32)
    arr = run_fc.encode_display_png(c)
    assert arr.dtype == np.uint8 and arr.shape == (1, 4, 2)
    assert arr[0, :, 0].tolist() == [0, 128, 255, 0]
    assert arr[0, :, 1].tolist() == [255, 255, 255, 0]  # 띠 바깥만 투명

    path = tmp_path / "c_map.png"
    Image.fromarray(arr).save(path)
    with Image.open(path) as im:
        assert im.mode == "LA"
        assert np.array_equal(np.asarray(im), arr)


def test_pairs_doc_uses_gstar_band_and_rounds(run_fc):
    labels = np.zeros((40, 40), np.int32)
    labels[:, 20:] = 1
    c = np.full((40, 40), 1 / 3, np.float32)
    doc = run_fc.build_pairs_doc(c, labels)
    band_px = compute_band_width_px(CFG.placement.gstar_mm)
    assert doc["gstar_mm"] == CFG.placement.gstar_mm
    assert doc["band_px"] == pytest.approx(band_px)
    assert set(doc["pairs"]) == {"0-1", "1-0"}
    pair = doc["pairs"]["0-1"]
    assert set(pair) == {"mean", "min", "n_px", "deficit_mm2"}
    assert pair["mean"] == pair["min"] == 0.3333
    # 경계에서 거리 0..floor(band) 인 열 수 × 높이
    assert pair["n_px"] == 40 * (int(np.floor(band_px)) + 1)
    expected_mm2 = pair["n_px"] * (2 / 3) * CFG.s_mm_per_px**2
    assert pair["deficit_mm2"] == pytest.approx(expected_mm2, abs=1e-4)

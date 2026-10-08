"""tests/fixtures/v2 의 쌍별 채움 신뢰도 검증 (L4-5, #81).

만드는 쪽은 scripts/build_fixtures_v2_c_pairs.py.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.io.sources import JUDGED_SAMPLE

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
FIX = FIXTURES / "v2"
MANIFEST = json.loads((FIX / "manifest_c_pairs.json").read_text(encoding="utf-8"))
KEY = re.compile(r"^(\d+)-(\d+)$")


def sha256_of(path: Path) -> str:
    """JSON 은 줄바꿈을 LF 로 보고 계산한다 (build_fixtures_v1.py 와 같은 규칙)."""
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def _doc(image_id: str) -> dict:
    return json.loads((FIX / image_id / "c_pairs.json").read_text(encoding="utf-8"))


def test_manifest_covers_judged_sample_only():
    assert tuple(MANIFEST["images"]) == JUDGED_SAMPLE
    assert MANIFEST["pairs"]["gstar_mm"] == CFG.placement.gstar_mm


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_file_hashes_match_manifest(image_id):
    files = MANIFEST["images"][image_id]["files"]
    assert set(files) == {"c_pairs.json"}
    for name, rec in files.items():
        path = FIX / image_id / name
        assert sha256_of(path) == rec["sha256"], name


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_pairs_are_valid(image_id):
    doc = _doc(image_id)
    rec = MANIFEST["images"][image_id]
    assert doc["gstar_mm"] == MANIFEST["pairs"]["gstar_mm"]
    assert doc["band_px"] == pytest.approx(MANIFEST["pairs"]["band_px"])
    assert len(doc["pairs"]) == rec["n_pairs"] > 0
    for key, value in doc["pairs"].items():
        m = KEY.match(key)
        assert m, key
        a, b = int(m.group(1)), int(m.group(2))
        assert a != b and 0 <= a < rec["n_regions"] and 0 <= b < rec["n_regions"], key
        assert set(value) == {"mean", "min", "n_px", "deficit_mm2"}, key
        assert 0.0 <= value["min"] <= value["mean"] <= 1.0, key
        assert isinstance(value["n_px"], int) and value["n_px"] > 0, key
        # 결함 면적은 화소 수 × (1 − 평균) × s² 와 같다 (반올림 오차만큼)
        expected = value["n_px"] * (1.0 - value["mean"]) * doc["s_mm_per_px"] ** 2
        assert value["deficit_mm2"] == pytest.approx(expected, rel=1e-3, abs=1e-3), key


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_labels_match_v1_when_present(image_id):
    """v1 이 저장소에 있으면 같은 라벨맵으로 만든 것인지 대조한다."""
    v1_labels = FIXTURES / "v1" / image_id / "labels.npz"
    if not v1_labels.exists():
        pytest.skip("tests/fixtures/v1 데이터가 아직 저장소에 없다")
    with np.load(v1_labels) as z:
        labels = np.ascontiguousarray(z["labels"].astype(np.int32))
    digest = hashlib.sha256(labels.tobytes()).hexdigest()
    assert digest == MANIFEST["images"][image_id]["labels_array_sha256"]
    assert list(labels.shape) == MANIFEST["images"][image_id]["size_hw"]

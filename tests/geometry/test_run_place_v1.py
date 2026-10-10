"""run_place_v1.py 의 c_map 불러오기 (J4-4) — 라벨맵이 fixture 와 같을 때만 쓴다."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run_place_v1():
    spec = importlib.util.spec_from_file_location(
        "run_place_v1", ROOT / "scripts" / "run_place_v1.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write(root: Path, image_id: str, c_map=None, labels=None) -> None:
    d = root / image_id
    d.mkdir(parents=True)
    if c_map is not None:
        np.save(d / "c_map.npy", c_map)
    if labels is not None:
        np.save(d / "labels.npy", labels)


def test_missing_c_map_is_dummy(run_place_v1, tmp_path):
    labels = np.zeros((2, 3), np.int32)
    assert run_place_v1.load_c_map("p000", labels, root=tmp_path) is None


def test_loads_c_map_when_labels_match(run_place_v1, tmp_path):
    labels = np.array([[0, 0, 1], [0, 1, 1]], np.int32)
    c = np.array([[0.5, np.nan, 1.0], [0.2, 0.3, np.nan]], np.float32)
    _write(tmp_path, "p000", c_map=c, labels=labels)
    got = run_place_v1.load_c_map("p000", labels, root=tmp_path)
    np.testing.assert_array_equal(got, c)


def test_rejects_c_map_from_other_labels(run_place_v1, tmp_path):
    labels = np.array([[0, 0, 1], [0, 1, 1]], np.int32)
    _write(tmp_path, "p000", c_map=np.ones((2, 3), np.float32), labels=1 - labels)
    with pytest.raises(ValueError, match="라벨맵"):
        run_place_v1.load_c_map("p000", labels, root=tmp_path)


def test_rejects_c_map_without_labels(run_place_v1, tmp_path):
    _write(tmp_path, "p000", c_map=np.ones((2, 3), np.float32))
    with pytest.raises(ValueError, match="labels.npy"):
        run_place_v1.load_c_map("p000", np.zeros((2, 3), np.int32), root=tmp_path)

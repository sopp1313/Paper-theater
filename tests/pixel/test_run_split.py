"""run_split.py — 판정 표본 분할 결과 표 (L6-6)."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def run_split():
    spec = importlib.util.spec_from_file_location("run_split", ROOT / "scripts" / "run_split.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _scene():
    """영역 0 (왼쪽) 안에 깊이 계단 (0.2 | 0.8), 영역 1 (오른쪽) 은 고르다."""
    labels = np.zeros((64, 64), np.int32)
    labels[:, 44:] = 1
    depth = np.full(labels.shape, 0.2, np.float32)
    depth[:, 28:44] = 0.8
    depth[:, 44:] = 0.5
    return labels, depth


def test_split_rows_records_the_cut(run_split):
    labels, depth = _scene()
    rows = run_split.split_rows("toy", labels, depth, cyclic={0})
    assert [r["region_id"] for r in rows] == [0]  # 고른 영역 1 은 후보가 아니다
    row = rows[0]
    assert row["in_cycle"] is True and row["split"] is True
    assert row["piece_ids"] == "0;2"
    assert sum(int(a) for a in row["piece_areas"].split(";")) == row["area_px"] == 64 * 44
    assert row["cut_visible_len"] == 64  # 세로 절단선 하나
    assert row["depth_gap"] == pytest.approx(0.6, abs=1e-4)
    assert 0 <= row["new_thin_px"] < 30  # 두 조각 다 넓다 — 절단선 끝 모서리만


def test_rows_not_split_leave_the_cut_columns_empty(run_split, monkeypatch):
    labels, depth = _scene()
    monkeypatch.setattr(run_split, "split_region", lambda *a, **k: None)
    rows = run_split.split_rows("toy", labels, depth, cyclic=set())
    assert len(rows) == 1 and rows[0]["split"] is False and rows[0]["in_cycle"] is False
    assert all(rows[0][c] == "" for c in ("piece_ids", "cut_visible_len", "new_thin_px"))


def test_new_thin_px_counts_only_pixels_the_cut_made_thin(run_split):
    mask = np.zeros((40, 40), bool)
    mask[5:35, 5:35] = True
    labels = np.zeros(mask.shape, np.int32)
    # 넓게 둘로 — 절단선 양 끝의 새 모서리 몇 화소만 가늘어진다
    wide = labels.copy()
    wide[5:35, 20:35] = 1
    assert 0 < run_split.new_thin_px(mask, wide, [0, 1]) < 30
    # 오른쪽 끝 2 px 띠를 떼어 냄 — 그 띠는 통째로 가늘다
    thin = labels.copy()
    thin[5:35, 33:35] = 1
    assert run_split.new_thin_px(mask, thin, [0, 1]) >= 2 * 30


def test_main_rewrites_only_the_requested_image(run_split, tmp_path, monkeypatch):
    monkeypatch.setattr(run_split, "OUT_DIR", tmp_path)
    monkeypatch.setattr(run_split, "ROOT", tmp_path)
    first, second = run_split.JUDGED_SAMPLE[:2]

    def fake_build(image_id, tag="a"):
        row = dict.fromkeys(run_split.COLUMNS, "")
        row |= {"image_id": image_id, "region_id": 3, "split": False, "area_px": tag}
        summary = {
            "n_regions": 1,
            "n_candidates": 1,
            "n_split": 0,
            "n_candidates_in_cycle": 0,
            "n_split_in_cycle": 0,
            "timeSec": 0.0,
        }
        return [row], summary

    monkeypatch.setattr(run_split, "build_image", fake_build)
    assert run_split.main([second, first]) == 0
    monkeypatch.setattr(run_split, "build_image", lambda i: fake_build(i, "b"))
    assert run_split.main([second]) == 0

    with (tmp_path / "split.csv").open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["image_id"], r["area_px"]) for r in rows] == [(first, "a"), (second, "b")]
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest["images"]) == [first, second]


def test_main_rejects_ids_outside_the_sample(run_split):
    with pytest.raises(SystemExit, match="표본에 없는"):
        run_split.main(["p999_nope"])

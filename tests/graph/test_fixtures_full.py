"""tests/fixtures/full 검증 (L6-3) — manifest 는 늘, 장별 파일은 받아 둔 컴퓨터에서만.

만드는 쪽은 scripts/build_fixtures_full.py. 장별 파일은 드라이브에서 받는다 (README.md).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.io import schema
from paper_theater.io.sources import JUDGED_SAMPLE

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "full"
V1 = FIX.parent / "v1"
MANIFEST = json.loads((FIX / "manifest.json").read_text(encoding="utf-8"))
IDS = tuple(MANIFEST["images"])
FILES = {"depth.npz", "labels.npz", "graph.json", "assignment.json"}


def sha256_of(path: Path) -> str:
    """JSON 은 줄바꿈을 LF 로 보고 계산한다 (build_fixtures_v1.py 와 같은 규칙)."""
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def need(image_id: str) -> Path:
    out = FIX / image_id
    if not (out / "graph.json").exists():
        pytest.skip("장별 파일이 없다 — 드라이브의 fixtures_full 을 받아야 한다")
    return out


def test_manifest_covers_80_images_including_judged_sample():
    assert MANIFEST["fixture"] == "full" and MANIFEST["n_images"] == 80 == len(IDS)
    assert MANIFEST["missing"] == []
    assert set(JUDGED_SAMPLE) <= set(IDS)
    sources = {i: r["labels_source"] for i, r in MANIFEST["images"].items()}
    assert {i for i, s in sources.items() if s == "c_map"} == set(JUDGED_SAMPLE)
    assert MANIFEST["summary"]["all"]["n_images"] == 80


def test_manifest_records_are_complete():
    for image_id, r in MANIFEST["images"].items():
        assert set(r["files"]) == FILES, image_id
        assert r["depth_keys"] == ["depth", "raw", "uncertainty"], image_id
        assert r["n_regions"] > 0 and r["size_hw"][0] > 0, image_id


@pytest.mark.parametrize("image_id", IDS)
def test_file_hashes_match_manifest(image_id):
    out = need(image_id)
    for name, rec in MANIFEST["images"][image_id]["files"].items():
        assert sha256_of(out / name) == rec["sha256"], name


@pytest.mark.parametrize("image_id", IDS[:3] + JUDGED_SAMPLE[:2])
def test_graph_matches_label_map_and_schema(image_id):
    out = need(image_id)
    labels = np.load(out / "labels.npz")["labels"]
    assert labels.dtype == np.int32
    g = schema.load(out / "graph.json")
    assert len(g) == int(labels.max()) + 1 == MANIFEST["images"][image_id]["n_regions"]
    with np.load(out / "depth.npz") as z:
        assert z["depth"].shape == labels.shape == z["uncertainty"].shape


@pytest.mark.parametrize("image_id", ["p001_landscape_cc0", "p054_portrait_cc0"])
def test_v1_loader_reads_full_with_root(image_id):
    """README 의 읽는 법 — load_fixture_v1(..., root=fixtures/full) 이 그대로 된다."""
    from paper_theater.io.fixtures import load_fixture_v1

    need(image_id)
    fx = load_fixture_v1(image_id, "all", root=FIX)
    assert len(fx.graph) == MANIFEST["images"][image_id]["n_regions"]
    assert fx.n_sheets == MANIFEST["images"][image_id]["n_sheets"]["all"]


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_judged_labels_equal_fixture_v1(image_id):
    """판정 표본은 v1 과 같은 라벨맵 (주석이 이 라벨맵에 붙어 있다)."""
    out = need(image_id)
    full = np.load(out / "labels.npz")["labels"]
    assert np.array_equal(full, np.load(V1 / image_id / "labels.npz")["labels"])


def test_builder_skips_unchanged_images(tmp_path):
    """이미 만든 장 (manifest 해시 그대로) 은 다시 만들지 않는다. 입력이 있는 컴퓨터에서만."""
    import importlib.util

    root = FIX.parents[2]
    spec = importlib.util.spec_from_file_location(
        "build_fixtures_full", root / "scripts" / "build_fixtures_full.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    image_id = "p054_portrait_cc0"
    if not all(p.exists() for p in mod.sources(image_id)[:2]):
        pytest.skip("data/out 배치 산출물이 없는 컴퓨터")
    record = mod.build_image(image_id, tmp_path)
    saved = MANIFEST["images"][image_id]
    assert record["n_regions"] == saved["n_regions"] and record["n_edges"] == saved["n_edges"]
    assert record["files"]["graph.json"] == saved["files"]["graph.json"], "같은 입력 → 같은 그래프"
    assert mod.is_built(image_id, record, tmp_path)
    (tmp_path / image_id / "graph.json").write_text("{}", encoding="utf-8")
    assert not mod.is_built(image_id, record, tmp_path)
    assert not mod.is_built(image_id, None, tmp_path)

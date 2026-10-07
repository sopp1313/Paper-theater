"""tests/fixtures/v1 검증 (C-1) — 파일 해시 · 스키마 · 정점 수 · 배정.

만드는 쪽은 scripts/build_fixtures_v1.py.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph.cycles import scope_graph
from paper_theater.io import schema
from paper_theater.io.sources import JUDGED_SAMPLE

FIX = Path(__file__).resolve().parents[1] / "fixtures" / "v1"
MANIFEST = json.loads((FIX / "manifest.json").read_text(encoding="utf-8"))
SCOPES = ("adj", "all")


def sha256_of(path: Path) -> str:
    """JSON 은 줄바꿈을 LF 로 보고 계산한다 (build_fixtures_v1.py 와 같은 규칙)."""
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def test_manifest_covers_judged_sample_only():
    assert tuple(MANIFEST["images"]) == JUDGED_SAMPLE
    assert "p052_portrait_cc0" not in MANIFEST["images"]


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_file_hashes_match_manifest(image_id):
    files = MANIFEST["images"][image_id]["files"]
    assert set(files) == {"depth.npz", "labels.npz", "graph.json", "assignment.json"}
    for name, rec in files.items():
        path = FIX / image_id / name
        assert sha256_of(path) == rec["sha256"], name
        assert path.stat().st_size == rec["bytes"], name


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_graph_passes_schema_and_matches_label_map(image_id):
    labels = np.load(FIX / image_id / "labels.npz")["labels"]
    assert labels.dtype == np.int32

    data = json.loads((FIX / image_id / "graph.json").read_text(encoding="utf-8"))
    schema.validate(data)
    assert data["schema_version"] == "1.1"
    assert data["image_id"] == image_id
    assert data["image"] == {"width": labels.shape[1], "height": labels.shape[0]}
    assert len(data["vertices"]) == len(np.unique(labels))
    assert {v["region_id"] for v in data["vertices"]} == set(np.unique(labels).tolist())

    g = schema.load(FIX / image_id / "graph.json")
    assert len(g) == len(data["vertices"])


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_assignment_covers_vertices_and_respects_edges(image_id):
    g = schema.load(FIX / image_id / "graph.json")
    doc = json.loads((FIX / image_id / "assignment.json").read_text(encoding="utf-8"))
    assert doc["imageId"] == image_id
    assert set(doc["scopes"]) == set(SCOPES)

    ids = {v.region_id for v in g.vertices}
    for scope in SCOPES:
        entry = doc["scopes"][scope]
        assert entry["imageId"] == image_id
        assert entry["scope"] == scope
        sheet = {int(k): s for k, s in entry["regionToSheet"].items()}
        assert set(sheet) == ids
        assert min(sheet.values()) == 0
        assert entry["nSheets"] == max(sheet.values()) + 1
        assert entry["nSheets"] == MANIFEST["images"][image_id]["n_sheets"][scope]
        for u, v in scope_graph(g, scope).edges:
            assert sheet[u] <= sheet[v], (scope, u, v)

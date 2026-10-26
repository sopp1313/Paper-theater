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
        assert set(r["inputs"]) == {"depth", "labels"}, image_id
        assert all(x["sha256"] for x in r["inputs"].values()), image_id
        assert set(r["built_with"]) == {"python", "numpy", "scipy"}, image_id
        assert r["depth_upsample"] == "guided_filter", image_id
    assert MANIFEST["config"]["merge_hist_bins"] > 0
    assert MANIFEST["failed"] == {}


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


def load_builder():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "build_fixtures_full", FIX.parents[2] / "scripts" / "build_fixtures_full.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def graph_shape(path: Path) -> tuple:
    """그래프의 구조 (정점 · 간선 · 방향 미정 쌍). 소수점 값은 numpy · scipy 버전에 따라
    끝자리가 달라질 수 있어 뺀다 — 해시로 비교하면 만든 사람의 환경을 검사하게 된다."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    return (
        sorted(v["region_id"] for v in doc["vertices"]),
        sorted((e["u"], e["v"], e["type"], e["deleted"]) for e in doc["edges"]),
        sorted((u["a"], u["b"], u["kind"]) for u in doc["undecided"]),
    )


def test_builder_rebuilds_the_same_graph_and_skips_unchanged(tmp_path):
    """같은 입력으로 다시 만들면 같은 구조의 그래프가 나오고, 입력 · 출력이 그대로면 건너뛴다."""
    mod = load_builder()
    image_id = "p054_portrait_cc0"
    if not all(p.exists() for p in mod.sources(image_id)[:2]):
        pytest.skip("data/out 배치 산출물이 없는 컴퓨터")
    record = mod.build_image(image_id, tmp_path)
    saved = MANIFEST["images"][image_id]
    assert record["n_regions"] == saved["n_regions"] and record["n_edges"] == saved["n_edges"]
    assert record["inputs"] == saved["inputs"], "같은 입력 파일"
    if (FIX / image_id / "graph.json").exists():
        assert graph_shape(tmp_path / image_id / "graph.json") == graph_shape(
            FIX / image_id / "graph.json"
        )
    assert mod.is_built(image_id, record, tmp_path)
    (tmp_path / image_id / "graph.json").write_text("{}", encoding="utf-8")
    assert not mod.is_built(image_id, record, tmp_path), "출력이 바뀌면 다시 만든다"
    assert not mod.is_built(image_id, None, tmp_path)


def test_changed_input_triggers_rebuild(tmp_path):
    """입력 해시가 manifest 와 다르면 출력이 그대로여도 다시 만든다."""
    mod = load_builder()
    image_id = "p054_portrait_cc0"
    if not all(p.exists() for p in mod.sources(image_id)[:2]):
        pytest.skip("data/out 배치 산출물이 없는 컴퓨터")
    record = mod.build_image(image_id, tmp_path)
    stale = json.loads(json.dumps(record))
    stale["inputs"]["depth"]["sha256"] = "0" * 64
    assert not mod.is_built(image_id, stale, tmp_path)


def test_missing_input_is_recorded_and_the_rest_continue(tmp_path, monkeypatch):
    """입력이 없는 장은 failed 에 이유를 남기고 넘어가며, 끝에서 실패(1)로 끝난다."""
    mod = load_builder()
    ids = sorted(MANIFEST["images"])[:2]
    real = mod.sources

    def sources(image_id):
        depth, labels, origin = real(image_id)
        if image_id == ids[0]:
            return tmp_path / "없음.npz", labels, origin
        return depth, labels, origin

    monkeypatch.setattr(mod, "sources", sources)
    if not all(p.exists() for p in real(ids[1])[:2]):
        pytest.skip("data/out 배치 산출물이 없는 컴퓨터")
    out = tmp_path / "full"
    assert mod.main([*ids, "--out", str(out)]) == 1
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert list(manifest["failed"]) == [ids[0]] and "입력이 없다" in manifest["failed"][ids[0]]
    assert ids[1] in manifest["images"], "실패한 장 뒤의 장도 만들어진다"


def test_failed_rebuild_drops_the_old_record(tmp_path, monkeypatch):
    """다시 만들다 실패한 장은 옛 기록이 남지 않고 missing 으로 잡힌다 (PR #134 리뷰).

    옛 기록이 남으면 디스크는 새 파일 일부인데 manifest 가 옛 해시를 보증하게 된다.
    """
    mod = load_builder()
    image_id = "p054_portrait_cc0"
    if not all(p.exists() for p in mod.sources(image_id)[:2]):
        pytest.skip("data/out 배치 산출물이 없는 컴퓨터")
    out = tmp_path / "full"
    mod.main([image_id, "--out", str(out)])  # 나머지 79 장이 빠져 있어 종료 코드는 1 이다
    first = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert image_id in first["images"] and image_id not in first["missing"]

    def broken(*_a, **_k):
        raise mod.ImageError("일부러 실패")

    monkeypatch.setattr(mod, "build_image", broken)
    assert mod.main([image_id, "--out", str(out)]) == 1
    second = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert image_id not in second["images"], "옛 기록을 보증하지 않는다"
    assert image_id in second["missing"] and image_id in second["failed"]
    assert not (out / "manifest.json.tmp").exists()


def test_unexpected_exception_still_writes_the_manifest(tmp_path, monkeypatch):
    """ImageError 가 아닌 예외로 끊겨도 그때까지의 manifest 가 남고, 만들다 만 장은 빠진다."""
    mod = load_builder()
    ids = sorted(MANIFEST["images"])[:2]
    if not all(p.exists() for p in mod.sources(ids[0])[:2]):
        pytest.skip("data/out 배치 산출물이 없는 컴퓨터")
    real = mod.build_image
    calls = []

    def build_image(image_id, fixture_dir):
        calls.append(image_id)
        if len(calls) == 2:
            raise RuntimeError("두 번째 장에서 끊김")
        return real(image_id, fixture_dir)

    monkeypatch.setattr(mod, "build_image", build_image)
    out = tmp_path / "full"
    with pytest.raises(RuntimeError):
        mod.main([*ids, "--out", str(out)])
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert ids[0] in manifest["images"] and ids[1] not in manifest["images"]
    assert ids[1] in manifest["missing"]

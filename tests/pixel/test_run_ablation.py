"""scripts/run_ablation.py (L6-1) — 설정 검사는 늘, 실제 실행은 입력이 있는 컴퓨터에서만.

입력은 data/raw 사진, data/out/<id>__unc/depth.npz, data/annot 주석이다 (커밋하지 않는다).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
SMALL = "p054_portrait_cc0"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "run_ablation", ROOT / "scripts" / "run_ablation.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass 가 모듈을 sys.modules 에서 찾는다
    spec.loader.exec_module(mod)
    return mod


MOD = load_script()


def has_inputs(image_id: str = SMALL, *, annotated: bool = True) -> bool:
    depth, labels, _source = MOD.input_paths(image_id)
    paths = [depth, labels, MOD.CFG.data_raw_dir / f"{image_id}.jpg"]
    if annotated:
        paths.append(MOD.CFG.data_annot_dir / f"{image_id}.pairs.json")
    return all(p.exists() for p in paths)


needs_inputs = pytest.mark.skipif(not has_inputs(), reason="사진 · 깊이 · 주석이 없는 컴퓨터")


def write_config(tmp_path: Path, doc: dict) -> Path:
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(doc, ensure_ascii=False), encoding="utf-8")
    return path


def test_settings_take_defaults_then_base_then_variant():
    got = MOD.settings_of({"depth.upsample": "naive_blur"}, {"relation.uncertainty_abstain": 0.1})
    assert got == {
        "depth.upsample": "naive_blur",
        "relation.uncertainty_abstain": 0.1,
        "cycles.method": "greedy",
        "cycles.split": False,
    }
    assert MOD.settings_of({}, {}) == {n: e.default for n, e in MOD.ELEMENTS.items()}


@pytest.mark.parametrize(
    "overrides",
    [
        {"depth.nope": 1},
        {"depth.upsample": "bicubic"},
        {"relation.uncertainty_abstain": -0.1},
        {"relation.uncertainty_abstain": True},
        {"cycles.method": "nope"},
        {"cycles.split": 1},
        {"cycles.method": "merge_all", "cycles.split": True},
    ],
)
def test_settings_reject_unknown_elements_and_bad_values(overrides):
    with pytest.raises(ValueError):
        MOD.settings_of({}, overrides)


def test_config_errors_are_caught_before_running(tmp_path):
    """돌리기 전에 설정 오류를 다 잡는다 — 9 장을 돌린 뒤에 터지지 않게."""
    base = {"name": "t", "variants": [{"name": "a", "set": {}}]}
    assert MOD.load_config(write_config(tmp_path, base))["name"] == "t"
    bad = [
        {"variants": []},
        base | {"metrics": ["nope"]},
        base | {"variants": [{"name": "a"}, {"name": "a"}]},
        base | {"variants": [{"name": "a", "set": {"depth.upsample": "x"}}]},
    ]
    for doc in bad:
        with pytest.raises(SystemExit):
            MOD.load_config(write_config(tmp_path, doc))


def test_empty_lists_are_rejected_up_front(tmp_path):
    """빈 variants · metrics · images, 이름 없는 변형은 돌리기 전에 막는다 (IndexError 대신)."""
    for doc in (
        {"name": "t", "variants": []},
        {"name": "t", "variants": [{"name": "a"}], "metrics": []},
        {"name": "t", "variants": [{"set": {}}]},
    ):
        with pytest.raises(SystemExit):
            MOD.load_config(write_config(tmp_path, doc))
    with pytest.raises(SystemExit):
        MOD.image_ids({"images": []}, None)


def fake_inputs(annotators, uncertainty=True):
    return SimpleNamespace(
        annotations={w: {(0, 1): 1} for w in annotators},
        uncertainty=np.zeros((2, 2)) if uncertainty else None,
    )


def test_preflight_stops_before_running_when_annotators_differ(monkeypatch):
    """사진마다 주석자가 다르면 돌리기 전에 이유를 말하고 멈춘다 (aggregate 에서 터지기 전에)."""
    fakes = {"a": fake_inputs(["yungyo"]), "b": fake_inputs(["yungyo", "yeeun"])}
    monkeypatch.setattr(MOD, "load_inputs", lambda image_id: fakes[image_id])
    cfg = {"name": "t", "variants": [{"name": "기준", "set": {}}]}
    with pytest.raises(SystemExit, match="주석자가 다르다"):
        MOD.preflight(cfg, ("a", "b"))
    assert MOD.preflight(cfg | {"metrics": ["edges"]}, ("a", "b")), "direction 이 없으면 괜찮다"


def test_preflight_needs_uncertainty_only_when_abstaining(monkeypatch):
    fakes = {"a": fake_inputs(["yungyo"], uncertainty=False)}
    monkeypatch.setattr(MOD, "load_inputs", lambda image_id: fakes[image_id])
    base = {"name": "t", "variants": [{"name": "기준", "set": {}}]}
    assert MOD.preflight(base, ("a",))
    abstain = base | {
        "variants": [{"name": "보류", "set": {"relation.uncertainty_abstain": 0.1}}]
    }
    with pytest.raises(SystemExit, match="불확실도"):
        MOD.preflight(abstain, ("a",))


def test_results_are_saved_after_each_variant(tmp_path, monkeypatch):
    """뒤 변형에서 멈춰도 앞 변형의 표는 남는다."""
    monkeypatch.setattr(MOD, "load_inputs", lambda image_id: fake_inputs(["yungyo"]))
    calls = []

    def run_image(inputs, settings):
        calls.append(settings["depth.upsample"])
        if settings["depth.upsample"] == "naive_blur":
            raise RuntimeError("두 번째 변형에서 멈춤")
        return SimpleNamespace(edges=[{"direction": 1}, {"direction": 0}])

    monkeypatch.setattr(MOD, "run_image", run_image)
    doc = {
        "name": "t",
        "images": ["a"],
        "metrics": ["edges"],
        "variants": [
            {"name": "기준", "set": {}},
            {"name": "블러", "set": {"depth.upsample": "naive_blur"}},
        ],
    }
    cfg = write_config(tmp_path, doc)
    with pytest.raises(RuntimeError):
        MOD.main([str(cfg), "--out", str(tmp_path / "out")])
    out = tmp_path / "out" / "t"
    rows = (out / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert len(rows) == 2 and rows[1].startswith("기준,1,2,1")
    assert (out / "manifest.json").exists(), "manifest 는 사전 검사를 통과하면 바로 쓴다"


def test_preflight_rejects_tuning_images_for_direction(monkeypatch):
    """튜닝 사진이 섞이면 첫 변형 도중이 아니라 돌리기 전에 멈춘다 (PR #135 리뷰)."""
    monkeypatch.setattr(MOD, "load_inputs", lambda image_id: fake_inputs(["yungyo"]))
    cfg = {"name": "t", "variants": [{"name": "기준", "set": {}}]}
    tuning = MOD.TUNING_SAMPLE[0]
    with pytest.raises(SystemExit, match="튜닝 사진"):
        MOD.preflight(cfg, ("a", tuning))
    assert MOD.preflight(cfg | {"metrics": ["edges"]}, ("a", tuning)), "direction 이 없으면 괜찮다"


def test_nothing_is_written_when_preflight_stops(tmp_path, monkeypatch):
    """사전 검사에서 멈추면 산출 폴더에 manifest 도 남지 않는다."""
    fakes = {"a": fake_inputs(["yungyo"]), "b": fake_inputs(["yeeun"])}
    monkeypatch.setattr(MOD, "load_inputs", lambda image_id: fakes[image_id])
    doc = {"name": "t", "images": ["a", "b"], "variants": [{"name": "기준", "set": {}}]}
    cfg = write_config(tmp_path, doc)
    with pytest.raises(SystemExit, match="주석자가 다르다"):
        MOD.main([str(cfg), "--out", str(tmp_path / "out")])
    assert not (tmp_path / "out").exists()


def test_image_sets():
    assert MOD.image_ids({"images": "direction_eval"}, None) == MOD.DIRECTION_EVAL_SAMPLE
    assert MOD.image_ids({"images": "judged"}, None) == MOD.JUDGED_SAMPLE
    assert "p041_object_cc0" not in MOD.image_ids({}, None)  # 튜닝 표본은 기본에서 빠진다
    assert MOD.image_ids({"images": ["x"]}, None) == ("x",)
    assert MOD.image_ids({"images": "judged"}, ["y"]) == ("y",)
    with pytest.raises(SystemExit):
        MOD.image_ids({"images": "nope"}, None)


def test_committed_config_is_valid():
    cfg = MOD.load_config(ROOT / "scripts" / "ablation" / "pixel.json")
    assert cfg["variants"][0]["set"] == {}, "첫 변형이 기준이다"


def test_inputs_prefer_fixture_full(tmp_path, monkeypatch):
    """fixtures/full → fixtures/v1 → data/out 순으로 있는 것을 읽는다."""
    monkeypatch.setattr(MOD, "FIXTURE_FULL_DIR", tmp_path)
    monkeypatch.setattr(MOD, "FIXTURE_V1_DIR", tmp_path / "v1")
    assert MOD.input_paths("pX")[2] == "data/out"
    (tmp_path / "v1" / "pX").mkdir(parents=True)
    for name in ("depth.npz", "labels.npz"):
        (tmp_path / "v1" / "pX" / name).write_bytes(b"")
    assert MOD.input_paths("pX")[2] == "fixtures/v1"
    (tmp_path / "pX").mkdir()
    for name in ("depth.npz", "labels.npz"):
        (tmp_path / "pX" / name).write_bytes(b"")
    depth, labels, source = MOD.input_paths("pX")
    assert source == "fixtures/full" and depth.parent == labels.parent == tmp_path / "pX"


@needs_inputs
def test_guided_filter_rebuilds_the_saved_depth():
    """기준 변형은 저장된 깊이와 화소 단위로 같다 — 다시 업샘플해도 기준이 흔들리지 않는다."""
    inputs = MOD.load_inputs(SMALL)
    state = MOD.run_image(inputs, MOD.settings_of({}, {}))
    with np.load(MOD.input_paths(SMALL)[0]) as z:
        assert np.array_equal(state.depth, z["depth"])
    assert state.inputs.annotations, "주석이 읽혀야 한다"


@needs_inputs
def test_abstain_zero_leaves_no_direction_where_uncertainty_is_measured():
    inputs = MOD.load_inputs(SMALL)
    state = MOD.run_image(inputs, MOD.settings_of({}, {"relation.uncertainty_abstain": 0.0}))
    measured = [e for e in state.edges if e["features"]["depth_uncertainty"]]
    assert measured and all(e["direction"] == 0 for e in measured)


@needs_inputs
def test_main_writes_tables(tmp_path):
    doc = {
        "name": "t",
        "metrics": ["direction", "edges"],
        "variants": [
            {"name": "기준", "set": {}},
            {"name": "블러", "set": {"depth.upsample": "naive_blur"}},
        ],
    }
    cfg = write_config(tmp_path, doc)
    assert MOD.main([str(cfg), "--images", SMALL, "--out", str(tmp_path / "out")]) == 0
    out = tmp_path / "out" / "t"
    summary = (out / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert len(summary) == 3 and summary[0].startswith("variant,n_images,direction.judged_acc")
    assert len((out / "per_image.csv").read_text(encoding="utf-8").splitlines()) == 3
    assert (out / "summary.md").read_text(encoding="utf-8").startswith("| variant |")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["images"] == [SMALL] and set(manifest["settings"]) == {"기준", "블러"}


@needs_inputs
def test_state_graph_matches_graph_from_labels():
    """요소를 안 바꾼 기준 변형의 그래프는 graph_from_labels 그대로다 (예은 · 아람 지표의 입력)."""
    from paper_theater.graph.from_relation import graph_from_labels

    inputs = MOD.load_inputs(SMALL)
    state = MOD.run_image(inputs, MOD.settings_of({}, {}))
    want = graph_from_labels(inputs.labels, state.depth, image_id=SMALL)
    got = state.graph
    assert len(got) == len(want)
    key = lambda g: sorted((e.u, e.v, e.type, e.deleted) for e in g.edges)
    assert key(got) == key(want)
    assert MOD.METRICS["cycles"].per_image(state)["n_cyclic_all"] >= 0


@pytest.mark.skipif(
    not has_inputs("p001_landscape_cc0", annotated=False)
    or has_inputs("p001_landscape_cc0"),
    reason="주석 없는 장(p001)의 입력이 없는 컴퓨터",
)
def test_unannotated_image_runs_without_direction():
    """주석이 없는 장은 edges · cycles 지표만 쓸 수 있다. direction 은 이유를 말하고 멈춘다."""
    inputs = MOD.load_inputs("p001_landscape_cc0")
    assert inputs.annotations == {}
    state = MOD.run_image(inputs, MOD.settings_of({}, {}))
    assert MOD.METRICS["edges"].per_image(state)["n_adjacent"] > 0
    with pytest.raises(SystemExit, match="주석이 없다"):
        MOD.METRICS["direction"].per_image(state)

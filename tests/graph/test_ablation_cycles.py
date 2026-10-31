"""scripts/run_ablation.py 의 순환 처리 요소 · 배정 지표 (Y6, 예은).

사진 없이 tests/fixtures/v1 의 그래프 · 라벨맵 · 깊이로 상태를 만들어 검사한다. 배정은 K 를 줄여 쓴다.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from paper_theater.graph.cycles import cyclic_components, scope_graph
from paper_theater.io.fixtures import FIXTURE_V1_DIR, load_fixture_v1

ROOT = Path(__file__).resolve().parents[2]
SMALL = "p054_portrait_cc0"
SPLITS = "p049_object_cc0"  # 분할 선택지가 영역을 자른다


def load_script():
    spec = importlib.util.spec_from_file_location(
        "run_ablation", ROOT / "scripts" / "run_ablation.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod  # dataclass 가 모듈을 sys.modules 에서 찾는다
    spec.loader.exec_module(mod)
    return mod


MOD = load_script()


@pytest.fixture(autouse=True)
def few_sheets(monkeypatch):
    monkeypatch.setattr(MOD, "ASSIGN_KS", (2, 3))


def state_of(image_id: str, **overrides):
    """그래프를 v1 것으로 바꿔 끼운 상태 (깊이 · 간선을 다시 만들지 않는다)."""
    fx = load_fixture_v1(image_id, "all")
    with np.load(FIXTURE_V1_DIR / image_id / "depth.npz") as z:
        depth = z["depth"]
    inputs = SimpleNamespace(
        image_id=image_id, labels=fx.labels, annotations={}, uncertainty=None
    )
    state = MOD.State(inputs, MOD.settings_of({}, overrides), depth, [])
    state.__dict__["graph"] = fx.graph
    return state


def check_sheet(state) -> None:
    r = state.resolved
    ids = {v.region_id for v in r.graph.vertices}
    assert set(state.sheet) == ids == {int(x) for x in np.unique(r.labels)}
    inside = {(a, b) for g in r.groups for a in g for b in g}
    for u, v in scope_graph(r.graph, "all").edges:
        assert (u, v) in inside or state.sheet[u] <= state.sheet[v], (u, v)
    for g in r.groups:
        assert len({state.sheet[x] for x in g}) == 1


def test_merge_all_groups_every_cyclic_component():
    state = state_of(SMALL, **{"cycles.method": "merge_all"})
    r = state.resolved
    want = tuple(tuple(c) for c in cyclic_components(scope_graph(state.graph, "all")))
    assert r.groups == want and r.graph is state.graph
    assert r.n_deleted == 0 and r.n_splits == 0
    check_sheet(state)


@pytest.mark.parametrize("method", ["greedy", "ilp"])
def test_cycle_methods_share_the_same_assignment_rule(method):
    state = state_of(SMALL, **{"cycles.method": method})
    assert state.resolved.n_splits == 0
    check_sheet(state)
    row = MOD.METRICS["resolution"].per_image(state)
    assert row["n_sheets"] <= max(MOD.ASSIGN_KS)
    assert row["n_regions"] == len(state.graph)


def test_separation_has_the_same_denominator_across_methods():
    """지운 간선도 분모에 든다 — 순환 처리 방법이 달라도 분리율의 분모는 같다."""
    rows = {}
    for method in ("greedy", "ilp", "merge_all"):
        state = state_of(SMALL, **{"cycles.method": method})
        rows[method] = MOD.METRICS["separation"].per_image(state)
    assert len({r.total_px for r in rows.values()}) == 1
    for r in rows.values():
        assert 0 <= r.kept_px <= r.total_px


def test_split_is_measured_on_the_split_graph():
    base = state_of(SPLITS)
    split = state_of(SPLITS, **{"cycles.split": True})
    assert split.resolved.n_splits >= 1 and base.resolved.n_splits == 0
    assert len(split.resolved.graph) > len(base.resolved.graph)
    check_sheet(split)
    # 절단선이 인접 경계로 더해진다
    seam = MOD.METRICS["seam"].per_image(split)
    assert seam.d_all_px > MOD.METRICS["seam"].per_image(base).d_all_px
    cells = MOD.METRICS["seam"].row(seam)
    assert set(cells) == {"seam_px", "d_all_px", "ratio", "undecided_px", "split_px"}


def test_committed_cycles_config_runs(monkeypatch):
    """커밋한 설정 파일이 맞고, 사진 한 장으로 끝까지 돈다 (사진 없이 v1 상태로)."""
    cfg = MOD.load_config(ROOT / "scripts" / "ablation" / "cycles.json")
    assert cfg["variants"][0]["set"] == {}, "첫 변형이 기준이다"
    monkeypatch.setattr(
        MOD,
        "load_inputs",
        lambda image_id: SimpleNamespace(annotations={}, uncertainty=None),
    )
    monkeypatch.setattr(
        MOD,
        "run_image",
        lambda inputs, settings: state_of(
            SMALL, **{k: v for k, v in settings.items() if k.startswith("cycles.")}
        ),
    )
    per_image, summary = MOD.run(cfg, (SMALL,), log=lambda *_: None)
    assert [s["variant"] for s in summary] == [v["name"] for v in cfg["variants"]]
    for s in summary:
        assert 0 <= s["separation.pooled"] <= 1
        assert s["seam.pooled"] is None or 0 <= s["seam.pooled"] <= 1
        assert s["resolution.n_sheets"] >= 1
    merged = next(s for s in summary if "병합" in s["variant"])
    assert merged["resolution.n_deleted"] == 0
    assert len(per_image) == len(cfg["variants"])

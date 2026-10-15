"""scripts/run_compare.py (#131) — 시트 배정 방법별 배정 파일.

결과 (``data/out/compare/``) 는 커밋하지 않는다. 여기서는 가장 작은 장을 임시 폴더에 만들어 검사한다.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from paper_theater.graph.acyclic import contract_merge_groups
from paper_theater.graph.acyclic_ilp import resolve_cycles_with
from paper_theater.graph.cycles import scope_graph
from paper_theater.io.fixtures import load_fixture_v1

ROOT = Path(__file__).resolve().parents[2]
SMALL = "p054_portrait_cc0"
META = (
    "status",
    "bound",
    "timeSec",
    "lambdaD",
    "connectivity",
    "objective",
    "cost",
    "K",
)


def load_script(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """파이프라인 (run_assign, K = 2, 3) 을 임시 폴더에 만들고 그 위에서 방법별 배정을 만든다."""
    pipe = tmp_path_factory.mktemp("assign_ilp")
    load_script("run_assign").build_image(SMALL, pipe, ks=(2, 3), cycles="ilp")
    out = tmp_path_factory.mktemp("compare")
    rec = load_script("run_compare").build_image(SMALL, out, pipe)
    return out, rec


def entry(out: Path, method: str) -> dict:
    doc = json.loads(
        (out / SMALL / f"assignment_{method}.json").read_text(encoding="utf-8")
    )
    assert doc["imageId"] == SMALL and doc["method"] == method
    return doc["scopes"]["all"]


def test_every_method_writes_a_sheet_map_with_meta(built):
    out, rec = built
    fx = load_fixture_v1(SMALL, "all")
    resolved, res = resolve_cycles_with("ilp", fx.graph, "all")
    ids = {v.region_id for v in fx.graph.vertices}
    for method in ("greedy", "local", "exact", "exact_conn"):
        e = entry(out, method)
        assert all(k in e for k in META), method
        assert e["cycleMethod"] == "ilp"
        sheet = {int(k): s for k, s in e["regionToSheet"].items()}
        assert set(sheet) == ids
        assert sorted(set(sheet.values())) == list(range(e["nSheets"]))
        assert e["nSheets"] <= e["K"]
        for group in res.merge_groups:
            assert len({sheet[r] for r in group}) == 1
        # 순환 처리 뒤 그래프의 순서를 지킨다
        for u, v in scope_graph(resolved, "all").edges:
            assert sheet[u] <= sheet[v], (method, u, v)
        assert rec[method]["status"] == e["status"]


def test_same_k_and_objective_for_greedy_and_exact(built):
    out, rec = built
    greedy, exact, conn = (entry(out, m) for m in ("greedy", "exact", "exact_conn"))
    K = rec["K"]
    for e in (greedy, exact, conn):
        assert e["K"] == K and e["objective"] == "violated_w" and e["lambdaD"] == 0.0
    assert greedy["status"] == "feasible" and greedy["bound"] is None
    assert exact["status"] == "optimal" and not exact["connectivity"]
    assert conn["status"] == "optimal" and conn["connectivity"]
    # 그리디 해는 정수계획 (연결성 없음) 의 실행 가능 영역 안이라 최적값이 그 이하다
    assert exact["bound"] == pytest.approx(exact["cost"])
    assert exact["cost"] <= greedy["cost"] + 1e-6
    # 연결성은 제약을 더한 문제라 최적값이 같거나 크다
    assert conn["cost"] >= exact["cost"] - 1e-6
    gap = rec["gap_greedy_vs_exact"]["main_b"]
    assert gap == pytest.approx(1 - exact["cost"] / greedy["cost"])


def test_local_matches_the_pipeline(built):
    out, rec = built
    local = entry(out, "local")
    assert local["objective"] == "full" and local["status"] == "feasible"
    assert local["lambdaD"] > 0
    # 다른 방법이 쓰는 K 는 파이프라인 (국소 탐색) 이 실제로 쓴 시트 수다
    assert local["nSheets"] == rec["K"]


def test_greedy_cost_is_violated_w_on_the_contracted_graph(built):
    out, _ = built
    fx = load_fixture_v1(SMALL, "all")
    resolved, res = resolve_cycles_with("ilp", fx.graph, "all")
    g = contract_merge_groups(resolved, res.merge_groups)
    e = entry(out, "greedy")
    sheet = {int(k): s for k, s in e["regionToSheet"].items()}
    w = sum(
        g.nx.edges[u, v]["edge"].w
        for u, v in scope_graph(g, "all").edges
        if sheet[u] == sheet[v]
    )
    assert e["cost"] == pytest.approx(w)


def test_missing_pipeline_output_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_assign"):
        load_script("run_compare").build_image(SMALL, tmp_path / "out", tmp_path)

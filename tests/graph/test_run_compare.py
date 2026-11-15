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
    "maxGap",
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
    for method in load_script("run_compare").METHODS:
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


def _violated_w(g, sheet) -> float:
    return sum(
        g.nx.edges[u, v]["edge"].w
        for u, v in scope_graph(g, "all").edges
        if sheet[u] == sheet[v]
    )


def test_max_gap_flag_is_false_for_the_original_four(built):
    out, _ = built
    for method in ("greedy", "local", "exact", "exact_conn"):
        assert entry(out, method)["maxGap"] is False, method
    for method in ("exact_gap", "exact_conn_gap", "local_vw"):
        assert entry(out, method)["maxGap"] is True, method


def test_gap_limited_methods_share_k_objective_and_constraints(built):
    from paper_theater.graph.assign_ilp import gap_limits
    from paper_theater.graph.connectivity import (
        contract_connectivity,
        find_unanchored,
        frame_connectivity,
    )

    out, rec = built
    exact, conn = entry(out, "exact"), entry(out, "exact_conn")
    eg, ecg, lvw = (entry(out, m) for m in ("exact_gap", "exact_conn_gap", "local_vw"))
    K = rec["K"]
    for e in (eg, ecg, lvw):
        assert e["K"] == K and e["objective"] == "violated_w" and e["lambdaD"] == 0.0
    assert not eg["connectivity"] and ecg["connectivity"] and lvw["connectivity"]
    assert eg["status"] == "optimal" and ecg["status"] == "optimal"
    assert lvw["bound"] is None
    n_floating = rec["local_vw"]["n_floating"]
    assert lvw["nFloating"] == n_floating
    assert lvw["status"] == ("infeasible" if n_floating > 0 else "feasible")
    for method in ("greedy", "local", "exact", "exact_conn", "exact_gap", "exact_conn_gap"):
        assert "nFloating" not in entry(out, method), method  # local_vw 만

    fx = load_fixture_v1(SMALL, "all")
    resolved, res = resolve_cycles_with("ilp", fx.graph, "all")
    g = contract_merge_groups(resolved, res.merge_groups)
    limits = gap_limits(g)
    cconn = contract_connectivity(frame_connectivity(fx.graph, fx.labels), res.merge_groups)
    for method, e in (("exact_gap", eg), ("exact_conn_gap", ecg), ("local_vw", lvw)):
        full = {int(k): s for k, s in e["regionToSheet"].items()}
        sheet = {v.region_id: full[v.region_id] for v in g.vertices}
        assert e["cost"] == pytest.approx(_violated_w(g, sheet)), method  # cost 는 violated_w
        for (u, v), G in limits.items():  # 간격 상한 (빈 시트를 당긴 맵이라 줄기만 한다)
            assert sheet[v] - sheet[u] <= G, (method, u, v)
        if method == "exact_conn_gap":
            assert not find_unanchored(sheet, cconn)
        if method == "local_vw":  # 국소 탐색은 떠 있는 조각을 못 없앨 수 있다 — 기록 · status 와 맞는지
            assert bool(find_unanchored(sheet, cconn)) == (lvw["status"] == "infeasible")

    # 제약을 더하면 최적값은 같거나 크다
    assert eg["cost"] >= exact["cost"] - 1e-6
    assert ecg["cost"] >= conn["cost"] - 1e-6
    assert ecg["cost"] >= eg["cost"] - 1e-6
    # local_vw 는 exact_conn_gap 과 같은 문제 — 연결된 해면 그 최적값 이상
    gap = rec["gap_local_vw_vs_exact_conn_gap"]
    if n_floating == 0:
        assert lvw["cost"] >= ecg["cost"] - 1e-6
        assert gap["main_b"] == pytest.approx(
            0.0 if lvw["cost"] == 0 else 1 - ecg["cost"] / lvw["cost"]
        )
    else:  # 실행 가능 영역 밖의 해 — 갭을 내지 않는다
        assert gap["main_b"] is None and gap["ref_a"] is None and "infeasible" in gap["error"]


def test_local_vw_infeasible_when_pieces_float(tmp_path, monkeypatch):
    # 떠 있는 조각이 남는 경우를 흉내 낸다 (p054 는 K = 2, 3 에서 연결된 해가 나와 그대로는 볼 수 없다)
    import dataclasses

    rc = load_script("run_compare")
    real = rc.solve_local_vw

    def floating(cost, conn):
        found, t = real(cost, conn)
        return dataclasses.replace(found, n_floating=2), t

    monkeypatch.setattr(rc, "solve_local_vw", floating)
    pipe = tmp_path / "assign_ilp"
    load_script("run_assign").build_image(SMALL, pipe, ks=(2,), cycles="ilp")
    rec = rc.build_image(SMALL, tmp_path / "compare", pipe)
    e = entry(tmp_path / "compare", "local_vw")
    assert e["status"] == "infeasible" and e["nFloating"] == 2
    assert e["regionToSheet"]  # 시트 맵은 그대로 싣는다
    assert rec["local_vw"]["status"] == "infeasible" and rec["local_vw"]["n_floating"] == 2
    gap = rec["gap_local_vw_vs_exact_conn_gap"]
    assert gap["main_b"] is None and "infeasible" in gap["error"]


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

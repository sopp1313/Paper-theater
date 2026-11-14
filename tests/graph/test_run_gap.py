"""scripts/run_gap.py (사전등록 E1, #181) — 같은 입력의 근사 · 정수계획, 한 장 처리, 요약 · 이어 돌리기.

결과 (``data/out/gap/``) 는 커밋하지 않는다. 풀이는 작은 합성 그래프로, 한 장 처리는
``data/out/fixtures_v3`` 가 있을 때만 (없으면 건너뛴다) 본다.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

from paper_theater.graph import synth
from paper_theater.graph.assign_cost import assign_cost
from paper_theater.graph.connectivity import Connectivity
from paper_theater.graph.structures import Edge, RegionGraph, Vertex
from paper_theater.io.fixtures import FIXTURE_V3_DIR

pytest.importorskip("mip")

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location("run_gap", ROOT / "scripts" / "run_gap.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


G = load_script()


def build(n: int, seed: int) -> RegionGraph:
    """랜덤 DAG (``test_assign_ilp.random_graph`` 와 같은 방식, 순환 없음 · 모두 인접 간선)."""
    dag = synth.random_dag(n, 0.5, seed)
    rng = np.random.default_rng(seed + 1000)
    g = RegionGraph(10, 10, "t")
    for rid in range(n):
        d = float(rng.random())
        g.add_vertex(Vertex(rid, d, 10, max(0.0, d - 0.05), min(1.0, d + 0.05), False))
    for u, v in sorted(dag.edges):
        w = float(rng.integers(1, 40)) / 4
        g.add_edge(Edge(u, v, w, "adj", max(1, round(w))))
    return g


def chain_conn(n: int, anchored=None) -> Connectivity:
    """0 − 1 − … − n-1 사슬. 기본은 짝수 영역만 프레임에 닿아 홀수 영역에 연결성이 걸린다.

    (0 만 고정이면 사슬 전체가 관문 덩어리 하나라 정수계획이 변수 1 개로 줄어 시험이 싱겁다.)
    """
    if anchored is None:
        anchored = range(0, n, 2)
    return Connectivity(
        frozenset(range(n)),
        frozenset((i, i + 1) for i in range(n - 1)),
        frozenset(anchored),
    )


# ---------------------------------------------------------------------------
# 같은 입력의 근사와 정수계획
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
@pytest.mark.parametrize("K", [2, 3])
def test_same_input_gives_lb_below_approx_and_consistent_cost(seed, K):
    from paper_theater.graph.assign_ilp import solve_assign
    from paper_theater.graph.assign_local import local_search
    from paper_theater.graph.ishikawa import solve_ishikawa

    n = 6
    g = build(n, seed)
    conn = chain_conn(n)
    cost = assign_cost(g, K, "all")
    row = G.solve_pair(g, cost, conn, image_id=f"s{seed}", time_limit_s=60.0)

    # 같은 입력을 직접 풀어 대조한다
    start = solve_ishikawa(
        cost.unary, cost.order, same_sheet_penalty=cost.same_sheet_penalty, max_gap=cost.max_gap
    )
    found = local_search(cost, start.sheet, mode="connected", connectivity=conn)
    exact = solve_assign(
        g,
        K,
        "all",
        unary=cost.unary,
        max_gap=cost.max_gap,
        seam=cost.seam_penalty,
        connectivity=conn,
        time_limit_s=60.0,
    )
    assert exact.proven and exact.sheet is not None
    assert exact.n_vertices > 1  # 정수계획이 한 변수로 줄지 않은 문제
    assert cost.total(exact.sheet) == pytest.approx(exact.cost, rel=1e-9, abs=1e-9)
    assert exact.lower_bound <= found.cost + 1e-9  # LB ≤ C_g

    assert row["C_g"] == found.cost
    assert row["LB"] == exact.lower_bound and row["ilp_cost"] == exact.cost
    assert row["proven"] == 1 and row["C_star"] == exact.cost
    assert row["consistent"] == 1 and row["excluded"] == ""
    assert all(row[c] == 1 for c in G.CHECKS)
    assert 0.0 <= row["gap_B"] <= 1.0
    assert row["ref_status"] in ("ok", "zero_optimum")


def test_solve_pair_returns_every_column_but_status():
    g = build(5, 7)
    row = G.solve_pair(g, assign_cost(g, 3, "all"), chain_conn(5), image_id="x", time_limit_s=30.0)
    assert set(row) == set(G.COLUMNS) - {"status"}
    assert row["n_vertices"] == len(g) and row["K"] == 3
    assert row["time_limit_s"] == 30.0


def test_over_cap_is_excluded_without_gap():
    # 모두 고정이면 정수계획이 영역을 합치지 않아 정점 6 개 그대로 상한 2 를 넘는다
    # (0 만 고정인 사슬은 관문 덩어리로 하나가 된다)
    g = build(6, 0)
    conn = chain_conn(6, anchored=range(6))
    row = G.solve_pair(g, assign_cost(g, 3, "all"), conn, time_limit_s=30.0, max_vertices=2)
    assert row["ilp_n_vertices"] > 2
    assert row["excluded"] == "over_cap"
    assert math.isinf(row["ilp_cost"]) and row["LB"] == 0.0
    assert row["gap_B"] == "" and row["gap_A"] == ""
    assert row["check_ilp_cost"] == ""  # 해가 없어 정수계획 쪽 확인은 하지 않았다


# ---------------------------------------------------------------------------
# 한 장 처리 (fixtures v3 가 있을 때만)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (FIXTURE_V3_DIR / "manifest.json").exists(),
    reason="data/out/fixtures_v3 가 없다 (scripts/build_fixtures_v3.py)",
)
def test_run_image_returns_required_keys():
    iid = "p054_portrait_cc0"
    row = G.run_image(iid, time_limit_s=120.0)
    assert set(row) == set(G.COLUMNS) - {"status"}
    assert row["image_id"] == iid
    assert row["K"] == G.manifest_k(iid)
    assert row["ls_s"] >= 0 and row["ilp_s"] >= 0
    for c in G.CHECKS:
        assert row[c] in (0, 1, "")


# ---------------------------------------------------------------------------
# 요약 · 이어 돌리기 (손으로 만든 줄 — CSV 에서 읽은 것처럼 문자열)
# ---------------------------------------------------------------------------


def _row(iid, *, status="ok", excluded="", C_g="10", LB="8", ilp_cost="9", proven="0", **kw):
    r = {c: "" for c in G.COLUMNS}
    r.update(
        image_id=iid,
        K="3",
        n_vertices="5",
        ilp_n_vertices="5",
        C_g=C_g,
        LB=LB,
        ilp_cost=ilp_cost,
        proven=proven,
        time_limit_s="600.0",
        max_vertices="60",
        status=status,
        excluded=excluded,
        **{c: "1" for c in G.CHECKS},
    )
    r.update(kw)
    return r


@pytest.mark.parametrize(
    "kw, want",
    [
        ({}, ""),
        ({"check_ls_connected": "0"}, "ls_infeasible"),  # 연결성만 어김
        ({"check_ls_connected": "0", "check_ls_cost": "0"}, "inconsistent"),  # 다른 것도 어김
        ({"check_ls_order_gap": "0"}, "inconsistent"),
        ({"check_ilp_connected": "0"}, "inconsistent"),
        ({"check_ilp_cost": "0"}, "inconsistent"),
        ({"C_g": "7"}, "inconsistent"),  # LB 8 > C_g 7, 근사 해는 연결성을 지켰다
        ({"C_g": "7", "check_ls_connected": "0"}, "ls_infeasible"),  # 연결성만 어김 — LB > C_g 무관
        ({"C_g": "7", "check_ls_connected": "0", "check_ilp_cost": "0"}, "inconsistent"),
        ({"C_g": "7", "check_ls_order_gap": "0"}, "inconsistent"),
        ({"ilp_n_vertices": "61", "LB": "0", "ilp_cost": "inf"}, "over_cap"),
        ({"ilp_n_vertices": "61", "check_ls_connected": "0", "LB": "0", "ilp_cost": "inf"}, "over_cap"),
        ({"check_ilp_cost": "", "check_ilp_order_gap": "", "check_ilp_connected": "",
          "ilp_cost": "inf", "LB": "3"}, ""),  # 정수계획 해 없음 — 하지 않은 확인은 실패가 아니다
    ],
)
def test_exclusion_reasons(kw, want):
    assert G.exclusion(_row("a", **kw)) == want


def test_solve_pair_marks_ls_infeasible_when_only_connectivity_fails(monkeypatch):
    # 근사가 떠 있는 조각을 남긴 경우를 흉내 낸다: 근사 해만 연결성 검사에 걸리게 한다
    import paper_theater.graph.connectivity as connectivity

    # solve_pair 는 근사 해 → 정수계획 해 순으로 find_unanchored 를 부른다 (정수계획 내부는 자기 이름을 쓴다)
    real = connectivity.find_unanchored
    calls = []

    def fake(sheet, c):
        calls.append(sheet)
        return [(1,)] if len(calls) == 1 else real(sheet, c)

    monkeypatch.setattr(connectivity, "find_unanchored", fake)
    g = build(6, 0)
    row = G.solve_pair(g, assign_cost(g, 3, "all"), chain_conn(6), time_limit_s=30.0)
    assert len(calls) == 2
    assert G.failed_checks(row) == ["check_ls_connected"]
    assert row["excluded"] == "ls_infeasible"
    assert row["gap_B"] != ""  # 갭 값은 남기되 요약에서 뺀다


def test_reclassify_updates_old_rows():
    old = [
        _row("a", excluded="inconsistent", check_ls_connected="0"),  # 옛 규칙
        _row("b", excluded=""),
        _row("c", status="failed"),
    ]
    with pytest.raises(ValueError, match="excluded"):
        G.summarize(old)
    new, changed = G.reclassify(old)
    assert changed == ["a"]
    assert [r["excluded"] for r in new] == ["ls_infeasible", "", ""]
    assert old[0]["excluded"] == "inconsistent"  # 입력은 그대로
    assert G.reclassify(new)[1] == []


def test_summarize_uses_only_ok_rows_without_exclusion():
    rows = [
        _row("a", C_g="10", LB="8", ilp_cost="9"),  # 미증명
        _row("b", C_g="5", LB="4", ilp_cost="4", proven="1"),  # 증명
        _row("c", excluded="over_cap", LB="0", ilp_cost="inf", ilp_n_vertices="99"),
        _row("d", excluded="inconsistent", check_ls_cost="0"),
        _row("e", C_g="6", LB="3", ilp_cost="inf"),  # 상한 이내인데 해 없음 — B 에 남는다
        _row("f", status="failed", error="RuntimeError: x"),
        _row("g", excluded="ls_infeasible", check_ls_connected="0"),
        _row("h", excluded="inconsistent", C_g="7"),  # LB 8 > C_g 7
    ]
    s = G.summarize(rows)
    assert s["n_rows"] == 8 and s["n_ok"] == 7 and s["n_used"] == 3
    a = s["aggregate"]
    assert a["n_images"] == 3
    assert a["main_b"] == pytest.approx((21 - 15) / 21)
    assert a["ref_a"] == pytest.approx((5 - 4) / 4)  # 증명된 b 만
    assert s["unproven_ids"] == ["a", "e"]
    assert s["no_solution_ids"] == ["e"]
    assert s["over_cap"] == [{"image_id": "c", "ilp_n_vertices": 99}]
    assert s["n_ls_infeasible"] == 1 and s["ls_infeasible_ids"] == ["g"]
    assert s["inconsistent"] == [
        {"image_id": "d", "failed_checks": ["check_ls_cost"], "error": ""},
        {"image_id": "h", "failed_checks": [], "error": ""},
    ]
    assert s["failed"] == [{"image_id": "f", "error": "RuntimeError: x"}]
    assert s["time_limit_s"] == [600.0] and s["max_vertices"] == [60]


def test_todo_skips_ok_rows_with_same_limits(tmp_path):
    rows = [
        _row("p054_portrait_cc0"),
        _row("p035_object_cc0", status="failed"),
        _row("p001", time_limit_s="60.0"),
    ]
    ids = ["p054_portrait_cc0", "p035_object_cc0", "p001", "p002"]
    assert G.todo(ids, rows, 600.0, 60) == ["p035_object_cc0", "p001", "p002"]
    assert G.todo(ids, rows, 600, 60) == ["p035_object_cc0", "p001", "p002"]

    path = tmp_path / "gap.csv"
    G.write_csv(path, rows)
    back = {r["image_id"]: r for r in G.read_csv(path)}
    assert back == {r["image_id"]: r for r in rows}
    path.write_text("image_id\nx\n", encoding="utf-8")
    with pytest.raises(SystemExit):
        G.read_csv(path)


def test_main_resumes_and_writes_summary(tmp_path, monkeypatch):
    calls = []

    def fake(iid, *, time_limit_s, max_vertices):
        calls.append(iid)
        r = _row(iid, C_g=10.0, LB=8.0, ilp_cost=9.0, proven=0, gap_B=0.2, ls_s=0.1, ilp_s=0.2)
        r.update(K=3, n_vertices=5, ilp_n_vertices=5, consistent=1, time_limit_s=600.0, max_vertices=60)
        r.pop("status")
        return r

    monkeypatch.setattr(G, "run_image", fake)
    ids = "p054_portrait_cc0,p035_object_cc0"
    assert G.main(["--ids", ids, "--out", str(tmp_path)]) == 0
    assert calls == ["p054_portrait_cc0", "p035_object_cc0"]
    assert len(G.read_csv(tmp_path / "gap.csv")) == 2
    assert (tmp_path / "summary.json").exists()
    assert G.main(["--ids", ids, "--out", str(tmp_path)]) == 0
    assert calls == ["p054_portrait_cc0", "p035_object_cc0"]  # 다시 치면 건너뛴다
    with pytest.raises(SystemExit):
        G.main(["--ids", "nope", "--out", str(tmp_path)])

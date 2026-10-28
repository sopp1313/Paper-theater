"""scripts/run_ishikawa.py (L6-4, L6-5) — 판정 표본의 Ishikawa 정확해 비용표.

결과 (``data/out/ishikawa/``) 는 커밋하지 않는다. 가장 작은 장을 임시 폴더에 만들어 검사한다.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.assign_cost import assign_cost
from paper_theater.graph.ishikawa import total_cost
from paper_theater.io.fixtures import load_fixture_v1

ROOT = Path(__file__).resolve().parents[2]
SMALL = "p054_portrait_cc0"
SCOPE = "all"
KS = (1, 2, 3)


def load_script():
    spec = importlib.util.spec_from_file_location(
        "run_ishikawa", ROOT / "scripts" / "run_ishikawa.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """가장 작은 장을 K = 1, 2, 3 만, 정수계획 대조까지 돌려 임시 폴더에 만든다."""
    out = tmp_path_factory.mktemp("ishikawa")
    record = load_script().build_image(SMALL, KS, True, 60.0, out)
    return out, record


def test_matches_the_integer_program(built):
    """연결성 없는 정수계획이 최적을 증명했으면 비용이 같다. 이 표의 존재 이유다.

    입력은 가장 작은 장 (p054, 정점 24) 과 K = 1, 2, 3 이라 보통 1 초 안에 증명된다. 그래도
    증명 여부는 컴퓨터 속도에 달린 것이라 (PR #133 리뷰), 시간 안에 증명하지 못한 K 는
    실패가 아니라 건너뛴다. 증명된 K 에서는 비용이 같아야 한다.
    """
    _out, record = built
    assert [row["K"] for row in record["byK"]] == list(KS)
    unproven = [row["K"] for row in record["byK"] if not row["ilp"]["proven"]]
    for row in record["byK"]:
        if row["ilp"]["proven"]:
            assert row["cost"] == pytest.approx(row["ilp"]["cost"], rel=1e-6)
    assert load_script().mismatches({SMALL: record}) == []
    if unproven:
        pytest.skip(f"K={unproven} 정수계획이 60 초 안에 증명하지 못했다 — 느린 환경, 비교 생략")


def test_sheet_maps_are_feasible_and_recount_to_the_cost(built):
    """저장한 시트 맵이 순서 · 간격 상한을 지키고, 비용표로 다시 세면 표의 비용이 나온다."""
    out, record = built
    doc = json.loads((out / SMALL / "ishikawa.json").read_text(encoding="utf-8"))
    assert doc["ids"] == "contracted"
    fx = load_fixture_v1(SMALL, SCOPE)
    resolved, res = resolve_cycles(fx.graph, SCOPE)
    g = contract_merge_groups(resolved, res.merge_groups)
    for row in record["byK"]:
        K = row["K"]
        sheet = {int(v): k for v, k in doc["sheetByK"][str(K)].items()}
        cost = assign_cost(g, K, SCOPE)
        assert set(sheet) == set(cost.unary)
        assert all(0 <= k < K for k in sheet.values())
        assert all(sheet[u] <= sheet[v] for u, v in cost.order)
        assert all(sheet[v] - sheet[u] <= gap for (u, v), gap in cost.max_gap.items())
        recount = total_cost(cost.unary, sheet, cost.same_sheet_penalty)
        assert recount == pytest.approx(row["cost"], rel=1e-9)
        assert row["n_sheets"] == len(set(sheet.values()))


def test_mismatches_only_counts_proven_rows():
    """증명된 정수계획과 다를 때만 실패로 센다. 시간 제한으로 못 푼 K 는 대조에서 뺀다."""
    mismatches = load_script().mismatches
    row = {"K": 2, "cost": 10.0}
    assert mismatches({"x": {"byK": [row | {"ilp": {"cost": 10.0, "proven": True}}]}}) == []
    assert mismatches({"x": {"byK": [row | {"ilp": {"cost": 11.0, "proven": True}}]}})
    assert mismatches({"x": {"byK": [row | {"ilp": {"cost": 11.0, "proven": False}}]}}) == []
    assert mismatches({"x": {"byK": [row]}}) == []  # --no-check


def test_main_writes_the_manifest(tmp_path):
    """한 장만, 대조 없이 돌려도 manifest 와 시트 맵이 생긴다."""
    assert load_script().main([SMALL, "--no-check", "--out", str(tmp_path)]) == 0
    manifest = json.loads((tmp_path / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["check"] is None and list(manifest["images"]) == [SMALL]
    assert (tmp_path / SMALL / "ishikawa.json").exists()


def test_rejects_unknown_ids(tmp_path):
    with pytest.raises(SystemExit):
        load_script().main(["nope", "--out", str(tmp_path)])

"""scripts/run_assign.py 와 io/assign_out.py (Y5-6, Y5-7).

결과 (``data/out/assign/``) 는 커밋하지 않는다. 여기서는 한 장을 임시 폴더에 만들어 검사하고,
전체를 돌려 둔 컴퓨터에서는 그 결과도 같은 검사를 한다.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from paper_theater.geometry.place import place
from paper_theater.graph.acyclic import contract_merge_groups
from paper_theater.graph.acyclic_ilp import resolve_cycles_with
from paper_theater.graph.assign_cost import assign_cost
from paper_theater.graph.assign_local import violations
from paper_theater.graph.connectivity import (
    contract_connectivity,
    find_unanchored,
    frame_connectivity,
)
from paper_theater.graph.cycles import scope_graph
from paper_theater.graph.ishikawa import solve_ishikawa
from paper_theater.io.assign_out import ASSIGN_OUT_DIR, load_assign, load_assign_cost
from paper_theater.io.sources import JUDGED_SAMPLE

ROOT = Path(__file__).resolve().parents[2]
SMALL = "p054_portrait_cc0"
SCOPE = "all"


def load_script():
    spec = importlib.util.spec_from_file_location(
        "run_assign", ROOT / "scripts" / "run_assign.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """가장 작은 장을 K = 2, 3 만 돌려 임시 폴더에 만든다."""
    out = tmp_path_factory.mktemp("assign")
    record = load_script().build_image(SMALL, out, ks=(2, 3))
    return out, record


@pytest.fixture(scope="module")
def built_ilp(tmp_path_factory):
    """같은 장을 순환 해소 정확해 (``--cycles ilp``) 로."""
    out = tmp_path_factory.mktemp("assign_ilp")
    record = load_script().build_image(SMALL, out, ks=(2, 3), cycles="ilp")
    return out, record


def cost_sheet(fx, merge_groups) -> dict[int, int]:
    """펼친 배정 → 비용표의 id (축약 후) 와 열 번호."""
    inside = {r for g in merge_groups for r in g[1:]}
    return {v: fx.cost_columns[k] for v, k in fx.sheet.items() if v not in inside}


def check_image(image_id: str, root: Path, record: dict) -> None:
    cost, groups = load_assign_cost(image_id, root)
    for exact in (False, True):
        if exact and "assignment_exact.json" not in record["files"]:
            continue
        fx = load_assign(image_id, exact=exact, root=root)
        assert set(fx.sheet) == {v.region_id for v in fx.graph.vertices}
        assert sorted(set(fx.sheet.values())) == list(
            range(fx.n_sheets)
        )  # 빈 시트 없음
        assert fx.K == record["K"] == cost.K and fx.n_sheets <= fx.K
        assert len(fx.cost_columns) == fx.n_sheets
        assert list(fx.cost_columns) == sorted(set(fx.cost_columns))

        assert fx.cycle_method == record["cycles"]["method"]
        resolved, res = resolve_cycles_with(fx.cycle_method, fx.graph, SCOPE)
        assert groups == res.merge_groups
        for u, v in scope_graph(resolved, SCOPE).edges:
            assert fx.sheet[u] <= fx.sheet[v], (u, v)
        for group in groups:
            assert len({fx.sheet[r] for r in group}) == 1
        z = place(
            fx.sheet, resolved, scope=SCOPE
        )  # 간격 상한을 지켜 불가능 판정이 없다
        assert sorted(z) == list(range(fx.n_sheets))

        sheet = cost_sheet(fx, groups)
        assert violations(cost, sheet) == []
        key = "exact" if exact else "local_search"
        assert cost.total(sheet) == pytest.approx(record[key]["cost"])
        assert record[key]["place_feasible"] is True
        if exact:
            conn = contract_connectivity(
                frame_connectivity(fx.graph, fx.labels), groups
            )
            assert find_unanchored(sheet, conn) == []

    # 비용 입력은 정의 (assign_cost) 그대로이고 Ishikawa 에 바로 들어간다
    want = assign_cost(contract_merge_groups(resolved, groups), cost.K, SCOPE)
    assert cost.order == want.order and cost.max_gap == want.max_gap
    assert cost.same_sheet_penalty == pytest.approx(want.same_sheet_penalty)
    for v in want.unary:
        assert cost.unary[v] == pytest.approx(want.unary[v])
    got = solve_ishikawa(
        cost.unary,
        cost.order,
        same_sheet_penalty=cost.same_sheet_penalty,
        max_gap=cost.max_gap,
    )
    assert got.cost == pytest.approx(record["ishikawa"]["cost"])
    assert got.cost <= record["local_search"]["cost"] + 1e-6  # 완화한 문제의 최적값
    if record["exact"]["proven"]:
        assert got.cost <= record["exact"]["cost"] + 1e-6


def test_build_one_image(built):
    out, record = built
    assert set(record["files"]) == {
        "assignment.json",
        "assignment_exact.json",
        "assign_cost.json",
    }
    assert [row["K"] for row in record["curve"]] == [2, 3]
    assert record["K"] == min(record["curve"], key=lambda r: (r["total"], r["K"]))["K"]
    assert record["exact"]["proven"]
    check_image(SMALL, out, record)


def test_build_with_exact_cycle_resolution(built, built_ilp):
    out, record = built_ilp
    cy, cy_greedy = record["cycles"], built[1]["cycles"]
    assert cy["method"] == "ilp" and cy["proven"] is True
    assert cy["lower_bound"] == pytest.approx(cy["cost"])
    assert cy["cost"] <= cy_greedy["cost"] + 1e-9
    assert cy_greedy["method"] == "greedy" and cy_greedy["proven"] is None
    assert record["exact"]["proven"]
    check_image(SMALL, out, record)


SPLITS = "p049_object_cc0"  # 분할을 고르는 성분이 있다


@pytest.fixture(scope="module")
def built_split(tmp_path_factory):
    """분할 선택지를 켜고 (``--split``) K = 3, 4 만."""
    out = tmp_path_factory.mktemp("assign_split")
    record = load_script().build_image(SPLITS, out, ks=(3, 4), split=True)
    return out, record


def test_build_with_split(built_split):
    out, record = built_split
    assert {"labels_split.npz", "graph_split.json"} <= set(record["files"])
    cy = record["cycles"]
    assert cy["n_splits"] >= 1 and len(cy["splits"]) == cy["n_splits"]
    assert record["n_regions_after_split"] > record["n_regions"]
    cost, groups = load_assign_cost(SPLITS, out)
    for exact in (False, True):
        fx = load_assign(SPLITS, exact=exact, root=out)
        assert fx.split
        # 배정 · 그래프 · 라벨맵이 모두 자른 뒤 기준이다
        ids = {v.region_id for v in fx.graph.vertices}
        assert set(fx.sheet) == ids == {int(x) for x in np.unique(fx.labels)}
        for s in cy["splits"]:
            for p in s["pieces"]:
                assert fx.graph.nx.nodes[p]["vertex"].split_from == s["region"]
        # graph_split.json 은 순환을 푼 그래프다 — 그대로 순서 제약 · 배치에 쓴다
        for u, v in scope_graph(fx.graph, SCOPE).edges:
            same_group = any(u in g and v in g for g in groups)
            assert same_group or fx.sheet[u] <= fx.sheet[v], (u, v)
        for group in groups:
            assert len({fx.sheet[r] for r in group}) == 1
        assert sorted(place(fx.sheet, fx.graph, scope=SCOPE)) == list(
            range(fx.n_sheets)
        )
        sheet = cost_sheet(fx, groups)
        assert violations(cost, sheet) == []
        key = "exact" if exact else "local_search"
        assert cost.total(sheet) == pytest.approx(record[key]["cost"])
    # 분할 형제 쌍이 분절 항에 들어 있다
    assert cost.seam_weight > 0 and cost.seam_penalty


def test_split_folders_do_not_mix():
    mod = load_script()
    assert mod.out_dir_for("greedy").name == "assign"
    assert mod.out_dir_for("ilp", split=True).name == "assign_ilp_split"
    assert mod.out_dir_for("greedy", True, 0.5).name == "assign_split_ls0.5"
    with pytest.raises(ValueError):
        mod.out_dir_for("nope")


def test_unknown_cycle_method_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        load_script().build_image(SMALL, tmp_path, ks=(2,), cycles="nope")


def test_build_is_deterministic(built):
    out, record = built
    again = load_script().build_image(SMALL, out.parent / "again", ks=(record["K"],))
    for name in ("assignment.json", "assign_cost.json"):
        assert again["files"][name]["sha256"] == record["files"][name]["sha256"]


def test_default_folder_is_used_when_root_is_omitted(built, monkeypatch):
    """root 를 안 주면 ``ASSIGN_OUT_DIR`` 을 읽는다 (root=None 으로 Path(None) 을 만들지 않는다)."""
    from paper_theater.io import assign_out

    out, record = built
    monkeypatch.setattr(assign_out, "ASSIGN_OUT_DIR", out)
    for exact in (False, True):
        fx = load_assign(SMALL, exact=exact)
        assert fx.K == record["K"]
    cost, _ = load_assign_cost(SMALL)
    assert cost.K == record["K"]


def test_missing_default_output_says_how_to_make_it(tmp_path, monkeypatch):
    from paper_theater.io import assign_out

    monkeypatch.setattr(assign_out, "ASSIGN_OUT_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="run_assign"):
        load_assign(SMALL)
    with pytest.raises(FileNotFoundError, match="run_assign"):
        load_assign_cost(SMALL)


def test_missing_output_says_how_to_make_it(tmp_path):
    with pytest.raises(FileNotFoundError, match="run_assign"):
        load_assign(SMALL, root=tmp_path)
    with pytest.raises(FileNotFoundError, match="run_assign"):
        load_assign_cost(SMALL, root=tmp_path)


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_outputs_on_this_machine(image_id):
    """``python scripts/run_assign.py`` 를 돌려 둔 컴퓨터에서만 돈다."""
    manifest = ASSIGN_OUT_DIR / "manifest.json"
    if not manifest.exists():
        pytest.skip("data/out/assign 이 없다 (scripts/run_assign.py)")
    images = json.loads(manifest.read_text(encoding="utf-8"))["images"]
    if image_id not in images:
        pytest.skip("이 장은 만들지 않았다")
    check_image(image_id, ASSIGN_OUT_DIR, images[image_id])

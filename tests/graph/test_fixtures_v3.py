"""fixtures v3 (#132) — 순환 처리를 거친 최종 배정. 만드는 쪽은 scripts/build_fixtures_v3.py.

결과 (``data/out/fixtures_v3/``) 는 커밋하지 않는다. 여기서는 한 장을 임시 폴더에 만들어 검사하고,
전체를 돌려 둔 컴퓨터에서는 그 결과도 같은 검사를 한다.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

from paper_theater.geometry.place import place
from paper_theater.graph.acyclic_ilp import resolve_cycles_with
from paper_theater.graph.cycles import cyclic_components, scope_graph
from paper_theater.io import fixtures, schema
from paper_theater.io.fixtures import FIXTURE_V1_DIR, FIXTURE_V3_DIR, load_fixture_v3
from paper_theater.io.sources import JUDGED_SAMPLE

ROOT = Path(__file__).resolve().parents[2]
SMALL = "p054_portrait_cc0"
V1_MANIFEST = json.loads((FIXTURE_V1_DIR / "manifest.json").read_text(encoding="utf-8"))


def load_script():
    spec = importlib.util.spec_from_file_location(
        "build_fixtures_v3", ROOT / "scripts" / "build_fixtures_v3.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: Path) -> str:
    """JSON 은 줄바꿈을 LF 로 보고 계산한다 (build_fixtures_v3.py 와 같은 규칙)."""
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def snapshot(g):
    return g.vertices, g.edges, g.undecided


def check_image(image_id: str, root: Path, rec: dict, method: str) -> None:
    """한 장의 파일 · 순환 처리 기록 · 최종 배정 · 깊이 배치를 검사한다."""
    assert set(rec["files"]) == {
        "assignment.json",
        "graph_resolved.json",
        "cycles.json",
    }
    for name, want in rec["files"].items():
        path = root / image_id / name
        assert sha256_of(path) == want["sha256"], name
        assert path.stat().st_size == want["bytes"], name
    # 그래프 · 라벨맵 · 깊이는 v1 을 그대로 쓴다 — v1 이 바뀌면 다시 만들어야 한다
    for name, want in rec["v1_files"].items():
        assert V1_MANIFEST["images"][image_id]["files"][name] == want, name

    fx = load_fixture_v3(image_id, root)
    schema.validate(
        json.loads(
            (root / image_id / "graph_resolved.json").read_text(encoding="utf-8")
        )
    )
    assert fx.cycle_method == method == rec["cycles"]["method"]

    # 순환 처리 기록이 새로 돌린 것과 같고, 기록과 그래프가 서로 맞는다
    resolved, res = resolve_cycles_with(fx.cycle_method, fx.graph, fx.scope)
    assert snapshot(fx.resolved) == snapshot(resolved)
    assert fx.merge_groups == res.merge_groups and fx.deleted == res.deleted
    assert fx.cycles["total_cost"] == pytest.approx(res.total_cost)
    assert {(e.u, e.v) for e in fx.resolved.edges if e.deleted} == set(fx.deleted)
    remaining = [
        tuple(c) for c in cyclic_components(scope_graph(fx.resolved, fx.scope))
    ]
    assert remaining == list(fx.merge_groups)
    assert rec["cycles"]["n_deleted"] == len(fx.deleted)
    assert rec["cycles"]["n_merge_groups"] == len(fx.merge_groups)
    if method == "ilp":
        assert fx.cycles["proven"] is True
    # 뷰어 (정아람) 의 CyclesFile · CycleComponent 타입이 읽는 필드
    assert {"image_id", "scope", "components"} <= set(fx.cycles)
    for c in fx.cycles["components"]:
        assert {"members", "choice", "deleted", "forced_delete"} <= set(c)
        assert {"delete_cost", "merge_cost"} <= set(c)
        assert c["choice"] in ("delete", "merge")
        assert (c["deleted"] == []) == (c["choice"] == "merge")

    # 최종 배정 — 빈 시트 없음, 병합 그룹은 같은 시트, 순서를 지키고 깊이 배치가 된다
    assert set(fx.sheet) == {v.region_id for v in fx.graph.vertices}
    assert sorted(set(fx.sheet.values())) == list(range(fx.n_sheets))
    assert fx.n_sheets == rec["n_sheets"] <= rec["K"]
    for group in fx.merge_groups:
        assert len({fx.sheet[r] for r in group}) == 1
    for u, v in scope_graph(fx.resolved, fx.scope).edges:
        assert fx.sheet[u] <= fx.sheet[v], (u, v)
    z = place(fx.sheet, fx.resolved, scope=fx.scope)
    assert sorted(z) == list(range(fx.n_sheets))
    assert rec["local_search"]["place_feasible"] is True


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """가장 작은 장을 K = 2, 3 만 돌려 임시 폴더에 만든다."""
    out = tmp_path_factory.mktemp("fixtures_v3")
    rec = load_script().build_image(SMALL, "ilp", out, ks=(2, 3))
    return out, rec


def test_build_one_image(built):
    out, rec = built
    check_image(SMALL, out, rec, "ilp")


def test_build_is_deterministic(built):
    out, rec = built
    again = load_script().build_image(SMALL, "ilp", out.parent / "again", ks=(2, 3))
    assert again == rec


def test_output_is_not_in_the_repository():
    """v3 는 커밋하지 않는 산출물이라 data/out 아래에 만든다."""
    assert FIXTURE_V3_DIR.parent.name == "out"
    assert "tests" not in FIXTURE_V3_DIR.parts


def test_missing_output_says_how_to_make_it(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError, match="build_fixtures_v3"):
        load_fixture_v3(SMALL, tmp_path)
    monkeypatch.setattr(fixtures, "FIXTURE_V3_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="build_fixtures_v3"):
        load_fixture_v3(SMALL)


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
def test_outputs_on_this_machine(image_id):
    """``python scripts/build_fixtures_v3.py`` 를 돌려 둔 컴퓨터에서만 돈다."""
    path = FIXTURE_V3_DIR / "manifest.json"
    if not path.exists():
        pytest.skip("data/out/fixtures_v3 가 없다 (scripts/build_fixtures_v3.py)")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if image_id not in manifest["images"]:
        pytest.skip("이 장은 만들지 않았다")
    check_image(
        image_id,
        FIXTURE_V3_DIR,
        manifest["images"][image_id],
        manifest["cycles"]["method"],
    )

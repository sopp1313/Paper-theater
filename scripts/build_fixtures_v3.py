#!/usr/bin/env python
"""fixtures v3 — 순환 처리를 거친 최종 시트 배정 (깊이 배치 · 뷰어 입력).

    python scripts/build_fixtures_v3.py                    # 10 장, 순환 처리 정확해 (20 분쯤)
    python scripts/build_fixtures_v3.py p054_portrait_cc0  # 그 장만 (1~2 분)
    python scripts/build_fixtures_v3.py --cycles greedy

**커밋하지 않는다 — 각자 돌려서 만든다.** 결과는 ``data/out/fixtures_v3/`` (``.gitignore`` 의
``data/out/*``) 에 쓴다. 같은 컴퓨터에서는 같은 파일이 나오고, manifest 의 해시로 서로 같은 것을
만들었는지 맞춰 볼 수 있다. 읽는 쪽은 ``io.fixtures.load_fixture_v3``.

입력
    tests/fixtures/v1/<id>/graph.json · labels.npz (그래프 · 라벨맵은 v1 그대로, 복사하지 않는다).
    대상은 ``io.sources.JUDGED_SAMPLE`` 10 장.

절차 (장마다, scope = all)
    ``scripts/run_assign.py`` 의 ``build_image`` 와 같다 — 순환 처리 → 병합 그룹 축약 →
    K 마다 (비용표 → Ishikawa → 국소 탐색) → 총비용이 가장 낮은 K. 그 국소 탐색 배정이 최종 배정이다.

산출: ``data/out/fixtures_v3/``

    manifest.json
    <id>/assignment.json      최종 배정. v1 · run_assign 과 같은 형식 (``scopes.all``).
                              ``regionToSheet`` 의 id 는 축약 전 (라벨맵 · v1 graph.json 과 같다).
                              병합 그룹의 영역들은 같은 시트다
    <id>/graph_resolved.json  순환 처리를 마친 그래프 (스키마 1.1). 지운 간선은 ``deleted: true``,
                              병합 그룹은 살아 있는 순환으로 남아 ``scc_id_all`` 이 같다.
                              ``web/src/types/schema.d.ts`` 의 GraphFile 그대로라 뷰어가 바로 읽는다.
                              뷰어에서 지운 간선 · 병합 정점을 색으로 나누려면 이 파일만 읽으면 된다
                              (``edges[].deleted``, ``vertices[].scc_id_all``)
    <id>/cycles.json          성분마다 고른 처리와 비용 (아래)

    깊이 · 라벨맵은 v1 (``tests/fixtures/v1/<id>/depth.npz · labels.npz``) 을 그대로 쓴다.
    manifest 의 ``images.<id>.v1_files`` 가 그 해시다 — v1 이 바뀌면 다시 만든다.

cycles.json (``CycleResolution`` 의 필드 이름 그대로, snake_case)
    image_id, scope, method (greedy | ilp), scale (λ), total_cost, lower_bound, proven,
    merge_groups [[region_id, ...]], deleted [[u, v], ...],
    components [{members, choice (delete | merge), deleted, forced_delete, delete_cost,
                 merge_cost, depth_range, boundary_len, undecided_boundary_len,
                 proven, lower_bound}]
    members · deleted 의 id 는 축약 전 region_id. merge 를 고른 성분은 deleted 가 [].
    그리디로 만들면 proven · lowerBound 는 null 이다 (증명을 시도하지 않았다).

난수를 쓰지 않아 같은 컴퓨터에서는 같은 파일이 나온다. 정확해는 시간 제한에 걸리지 않는 한 결정적이다.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
import tempfile
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.graph.acyclic_ilp import resolve_cycles_with
from paper_theater.io import schema
from paper_theater.io.fixtures import FIXTURE_V1_DIR, FIXTURE_V3_DIR, load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE

FIXTURE_DIR = FIXTURE_V3_DIR
SCOPE = "all"
FILES = ("assignment.json", "graph_resolved.json", "cycles.json")
V1_FILES = ("graph.json", "labels.npz", "depth.npz")
ENV_PACKAGES = ("numpy", "scipy", "networkx", "mip", "PyMaxflow")


def load_run_assign():
    spec = importlib.util.spec_from_file_location(
        "run_assign", ROOT / "scripts" / "run_assign.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256_of(path: Path) -> str:
    """파일 해시. JSON 은 줄바꿈을 LF 로 보고 계산한다 (build_fixtures_v1.py 와 같은 규칙)."""
    data = path.read_bytes()
    if path.suffix == ".json":
        data = data.replace(b"\r\n", b"\n")
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, doc: dict) -> None:
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def file_record(path: Path) -> dict:
    return {"sha256": sha256_of(path), "bytes": path.stat().st_size}


def cycles_doc(image_id: str, res) -> dict:
    """``CycleResolution`` → cycles.json. 필드 이름은 파이썬 필드 그대로 (snake_case) 다.

    뷰어 (정아람) 의 ``CyclesFile`` · ``CycleComponent`` 타입과 맞춘 것이다.
    """
    return {
        "image_id": image_id,
        "scope": res.scope,
        "method": res.method,
        "scale": res.scale,
        "total_cost": res.total_cost,
        "lower_bound": res.lower_bound,
        "proven": res.proven,
        "merge_groups": [list(g) for g in res.merge_groups],
        "deleted": [list(e) for e in res.deleted],
        "components": [
            {
                "members": list(c.members),
                "choice": c.choice,
                "deleted": [list(e) for e in c.deleted],
                "forced_delete": c.forced_delete,
                "delete_cost": c.delete_cost,
                "merge_cost": c.merge_cost,
                "depth_range": c.depth_range,
                "boundary_len": c.boundary_len,
                "undecided_boundary_len": c.undecided_boundary_len,
                "proven": c.proven,
                "lower_bound": c.lower_bound,
            }
            for c in res.components
        ],
    }


def build_image(
    image_id: str, cycles: str, out_root: Path = FIXTURE_DIR, ks=None, v1_images=None
) -> dict:
    """한 장을 만들어 ``out_root/<id>/`` 에 쓰고 manifest 에 넣을 기록을 돌려준다."""
    run_assign = load_run_assign()
    with tempfile.TemporaryDirectory() as tmp:
        rec = run_assign.build_image(image_id, Path(tmp), ks=ks, cycles=cycles)
        assignment = json.loads(
            (Path(tmp) / image_id / "assignment.json").read_text(encoding="utf-8")
        )

    fx = load_fixture_v1(image_id, SCOPE)
    resolved, res = resolve_cycles_with(cycles, fx.graph, SCOPE)
    if res.has_unresolved:
        raise SystemExit(f"{image_id}: 해소되지 않은 순환 {res.unresolved}")

    out = Path(out_root) / image_id
    out.mkdir(parents=True, exist_ok=True)
    write_json(out / "assignment.json", assignment)
    write_json(out / "graph_resolved.json", schema.to_dict(resolved))
    write_json(out / "cycles.json", cycles_doc(image_id, res))
    # 왕복 확인 — 스키마 통과와 load 가 되는 파일만 남긴다
    schema.validate(
        json.loads((out / "graph_resolved.json").read_text(encoding="utf-8"))
    )
    schema.load(out / "graph_resolved.json")

    if v1_images is None:
        v1_images = json.loads(
            (FIXTURE_V1_DIR / "manifest.json").read_text(encoding="utf-8")
        )["images"]
    entry = assignment["scopes"][SCOPE]
    # 풀이 시간은 돌릴 때마다 달라 커밋하는 manifest 에는 넣지 않는다
    cycles_rec = {k: v for k, v in rec["cycles"].items() if k != "seconds"}
    ls = rec["local_search"]
    return {
        "files": {name: file_record(out / name) for name in FILES},
        "v1_files": {name: v1_images[image_id]["files"][name] for name in V1_FILES},
        "n_regions": rec["n_regions"],
        "n_vertices_contracted": rec["n_vertices"],
        "K": entry["K"],
        "n_sheets": entry["nSheets"],
        "cycles": cycles_rec,
        "local_search": {
            "total": ls["total"],
            "cost": ls["cost"],
            "n_floating": ls["n_floating"],
            "support_px": ls["support_px"],
            "width_px": ls["width_px"],
            "place_feasible": ls["place_feasible"],
        },
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="fixtures v3 — 최종 시트 배정")
    parser.add_argument("ids", nargs="*", help="이 장들만 (기본: 판정 표본 10 장)")
    parser.add_argument(
        "--cycles",
        choices=("ilp", "greedy"),
        default="ilp",
        help="순환 처리 방법 (기본 ilp — 정확해)",
    )
    args = parser.parse_args(argv)
    unknown = [i for i in args.ids if i not in JUDGED_SAMPLE]
    if unknown:
        raise SystemExit(f"표본에 없는 id: {unknown}")

    FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = FIXTURE_DIR / "manifest.json"
    old = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.exists()
        else None
    )
    v1 = json.loads((FIXTURE_V1_DIR / "manifest.json").read_text(encoding="utf-8"))
    images = {}
    if args.ids and old is not None:  # 일부만 다시 만들 때는 나머지를 그대로 둔다
        if old["cycles"]["method"] != args.cycles:
            raise SystemExit(
                f"이미 있는 결과는 --cycles {old['cycles']['method']} 로 만든 것이다. "
                "방법을 바꾸려면 장을 지정하지 말고 전부 다시 만든다"
            )
        images = old["images"]
    for image_id in args.ids or JUDGED_SAMPLE:
        r = images[image_id] = build_image(
            image_id, args.cycles, v1_images=v1["images"]
        )
        cy = r["cycles"]
        print(
            f"{image_id}: 순환 {cy['method']} {cy['cost']:.3f} (삭제 {cy['n_deleted']}, "
            f"병합 {cy['n_merge_groups']}, proven={cy['proven']}) · K {r['K']} · "
            f"시트 {r['n_sheets']} · 깊이 배치 {r['local_search']['place_feasible']}",
            flush=True,
        )

    images = {i: images[i] for i in JUDGED_SAMPLE if i in images}
    created = date.today().isoformat()
    if old is not None and old.get("images") == images:
        created = old.get("created", created)

    o = CFG.optimization
    manifest = {
        "fixture": "v3",
        "issue": "#132",
        "created": created,
        "schema_version": schema.SCHEMA_VERSION,
        "source": {
            "fixture": "v1",
            "dir": "tests/fixtures/v1/<id>/",
            "note": "graph.json · labels.npz · depth.npz 는 v1 을 그대로 쓴다 "
            "(images.<id>.v1_files 는 v1 manifest 의 해시)",
            "depth": v1["depth"]["source"],
            "sam_preset": v1["sam_preset"],
            "tau": v1["tau"],
        },
        "scope": SCOPE,
        "cycles": {
            "method": args.cycles,
            "merge_loss_scale": o.merge_loss_scale,
            "time_limit_s": o.exact_solve_timeout_s,
        },
        "assignment": {
            "method": load_run_assign().METHOD,
            "ids": "축약 전 region_id (라벨맵 · v1 graph.json 과 같다). 병합 그룹은 같은 시트",
            "how": "scripts/run_assign.py build_image 의 국소 탐색 해 (총비용이 가장 낮은 K)",
        },
        "config": {
            "depth_distortion_weight": o.depth_distortion_weight,
            "support_weight": o.support_weight,
            "min_width_weight": o.min_width_weight,
            "min_sheet_width_mm": o.min_sheet_width_mm,
            "gstar_mm": CFG.placement.gstar_mm,
            "g_min_mm": CFG.output.g_min_mm,
            "w_f_mm": CFG.output.w_f_mm,
            "max_sheets_by_thickness": CFG.max_sheets_by_thickness,
        },
        "width_rule": "geometry.width.provisional_rule (J3-12 확정 전 임시)",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            **{name: metadata.version(name) for name in ENV_PACKAGES},
        },
        "images": images,
    }
    write_json(manifest_path, manifest)
    print(f"→ {manifest_path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

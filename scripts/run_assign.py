#!/usr/bin/env python
"""판정 표본의 배정과 배정 비용 입력을 만든다 (Y5-6, Y5-7).

    python scripts/run_assign.py                    # 10 장 (20 분쯤)
    python scripts/run_assign.py p054_portrait_cc0  # 그 장만 (1~4 분)
    python scripts/run_assign.py --cycles ilp       # 순환 해소를 정확해로 (data/out/assign_ilp/)

입력
    tests/fixtures/v1/<id>/graph.json · labels.npz (C-1). 대상은 ``io.sources.JUDGED_SAMPLE``.

산출: ``data/out/assign/`` (커밋하지 않는다 — 각자 돌려서 만든다). ``--cycles ilp`` 면
``data/out/assign_ilp/`` 에 따로 쓴다 — 두 방법의 결과가 한 manifest 에 섞이지 않게 한다.

    manifest.json
    <id>/assignment.json        만들 배정 — Ishikawa 해에서 출발한 국소 탐색 (full 모드, Y5-3)
    <id>/assignment_exact.json  비교용 — 연결성을 넣은 정수계획 (Y5-1 · Y5-4), 같은 K · 같은 비용표
    <id>/assign_cost.json       배정 비용 입력 (Y5-7) — ``solve_ishikawa`` (#105) 의 인자 그대로

읽는 쪽은 ``io/assign_out.py`` (``load_assign`` · ``load_assign_cost``).

두 배정 파일은 fixtures/v1 의 assignment.json 과 형식이 같다 (``scopes`` 아래 scope 하나).
``regionToSheet`` 의 id 는 **축약 전** (라벨맵 · v1 graph.json 과 같은 region_id) 이고, 빈 시트를
지워 번호가 ``0..nSheets-1`` 이다. ``costColumns[k]`` 는 시트 k 가 비용표의 몇 번째 열이었는지다.

``assign_cost.json`` 의 id 는 **축약 후** (병합 그룹마다 대표 = 최솟값 id) 다. 그룹은 그 파일의
``mergeGroups`` 에 있다.

순환 해소 (``--cycles``)
    greedy (기본) — ``acyclic.resolve_cycles``. ilp — ``acyclic_ilp.resolve_cycles_ilp`` (성분마다
    최소 삭제를 정수계획으로 구한다). 배정 파일의 ``cycleMethod`` 와 manifest 의 ``cycles`` 에 적는다.

절차 (장마다, scope = all)
    순환 해소 → contract_merge_groups → K = 1 .. 두께 상한 마다
    (assign_cost → solve_ishikawa → local_search full) → 총비용이 가장 낮은 K (같으면 작은 K)
    → 그 K 로 정수계획 (연결성 · 간격 상한 · 같은 비용표) → expand_sheet → place 확인.

난수를 쓰지 않아 같은 컴퓨터에서는 같은 결과가 나온다. 컴퓨터가 다르면 부동소수 끝자리
차이로 비용이 소수점 아래에서 다를 수 있다. manifest 의 풀이 시간은 돌릴 때마다 달라진다.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.geometry.place import PlacementInfeasible, place
from paper_theater.graph.acyclic import contract_merge_groups
from paper_theater.graph.acyclic_ilp import resolve_cycles_with
from paper_theater.graph.assign_cost import assign_cost, compact_sheets, seam_pairs
from paper_theater.graph.assign_ilp import expand_sheet, timed_solve_assign
from paper_theater.graph.assign_local import SupportLength, local_search
from paper_theater.graph.assign_penalty import WidthPenalty
from paper_theater.graph.connectivity import contract_connectivity, frame_connectivity
from paper_theater.graph.ishikawa import solve_ishikawa
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE

OUT_DIR = CFG.data_out_dir / "assign"
OUT_DIRS = {"greedy": OUT_DIR, "ilp": CFG.data_out_dir / "assign_ilp"}
CYCLE_METHODS = tuple(OUT_DIRS)
MANIFEST_NAME = "manifest.json"
SCOPE = "all"
METHOD = "ishikawa_local_search_full"
EXACT_METHOD = "ilp_connectivity"
ENV_PACKAGES = ("numpy", "scipy", "mip", "PyMaxflow", "cvxpy")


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


def assignment_doc(
    image_id, method, K, sheet, resolved, merge_groups, extra=None, cycles="greedy"
):
    """축약 그래프의 시트 맵 → v1 형식 문서와 펼친 배정."""
    columns = sorted(set(sheet.values()))
    full = expand_sheet(resolved, merge_groups, compact_sheets(sheet))
    entry = {
        "imageId": image_id,
        "method": method,
        "scope": SCOPE,
        "nSheets": len(columns),
        "K": K,
        "costColumns": columns,
        "cycleMethod": cycles,
        **(extra or {}),
        "regionToSheet": {str(v): full[v] for v in sorted(full)},
    }
    doc = {"imageId": image_id, "method": method, "scopes": {SCOPE: entry}}
    return doc, full


def cost_doc(image_id, cost, merge_groups) -> dict:
    return {
        "imageId": image_id,
        "scope": cost.scope,
        "K": cost.K,
        "ids": "contracted",
        "mergeGroups": [list(g) for g in merge_groups],
        "depthDistortionWeight": cost.weight,
        "centers": list(cost.centers),
        "unary": {str(v): cost.unary[v] for v in sorted(cost.unary)},
        "order": [[u, v] for u, v in cost.order],
        "same_sheet_penalty": [
            [u, v, cost.same_sheet_penalty[u, v]] for u, v in cost.order
        ],
        "max_gap": [[u, v, g] for (u, v), g in sorted(cost.max_gap.items())],
        "seamWeight": cost.seam_weight,
        "seam_penalty": [[a, b, p] for (a, b), p in sorted(cost.seam_penalty.items())],
    }


def place_ok(full, resolved) -> bool:
    try:
        place(full, resolved, scope=SCOPE)
    except PlacementInfeasible:
        return False
    return True


def cycles_record(res, seconds: float) -> dict:
    return {
        "method": res.method,
        "cost": res.total_cost,
        "lower_bound": res.lower_bound,
        "proven": res.proven,
        "n_components": len(res.components),
        "n_deleted": len(res.deleted),
        "n_merge_groups": len(res.merge_groups),
        "seconds": seconds,
    }


def build_image(
    image_id: str, out_dir: Path | None = None, ks=None, cycles: str = "greedy"
) -> dict:
    """한 장을 만들어 ``out_dir/<id>/`` 에 쓰고 manifest 에 넣을 기록을 돌려준다.

    ``ks`` 는 돌려 볼 K 들. 기본은 1 .. 두께 상한. ``cycles`` 는 순환 해소 방법
    (``greedy`` · ``ilp``), ``out_dir`` 기본은 그 방법의 폴더 (``OUT_DIRS``).
    """
    if cycles not in OUT_DIRS:
        raise ValueError(f"cycles must be one of {CYCLE_METHODS}, got {cycles!r}")
    out_dir = OUT_DIRS[cycles] if out_dir is None else out_dir
    fx = load_fixture_v1(image_id, SCOPE)
    t_cycles = time.perf_counter()
    resolved, res = resolve_cycles_with(cycles, fx.graph, SCOPE)
    t_cycles = time.perf_counter() - t_cycles
    if res.has_unresolved:
        raise RuntimeError(f"{image_id}: 해소되지 않은 순환 {res.unresolved}")
    groups = res.merge_groups
    g = contract_merge_groups(resolved, groups)
    conn = contract_connectivity(frame_connectivity(fx.graph, fx.labels), groups)
    support = SupportLength(fx.labels, conn, groups)
    width = WidthPenalty(fx.labels, groups)
    # 분절 쌍은 축약 전 그래프에서 센다 — 축약하면 병합 정점의 split_from 과 겹치는 미정 쌍을 잃는다
    seams = seam_pairs(resolved, groups)

    def measured(sheet) -> dict:
        return {
            "n_floating": support.n_floating(sheet),
            "support_px": support.total_px(sheet),
            "width_px": width.total_px(sheet),
        }

    t0 = time.perf_counter()
    curve, best = [], None
    for K in ks or range(1, CFG.max_sheets_by_thickness + 1):
        cost = assign_cost(g, K, SCOPE, seams=seams)
        start = solve_ishikawa(
            cost.unary,
            cost.order,
            same_sheet_penalty=cost.same_sheet_penalty,
            max_gap=cost.max_gap,
        )
        found = local_search(
            cost, start.sheet, mode="full", support=support, width=width
        )
        curve.append({"K": K, "total": found.total, "ishikawa_cost": start.cost})
        if best is None or found.total < best[2].total:
            best = (cost, start, found)
    curve_s = time.perf_counter() - t0
    cost, start, found = best

    exact, t1, t2 = timed_solve_assign(
        g,
        cost.K,
        SCOPE,
        unary=cost.unary,
        max_gap=cost.max_gap,
        seam=cost.seam_penalty,
        connectivity=conn,
    )

    out = Path(out_dir) / image_id
    out.mkdir(parents=True, exist_ok=True)
    doc, full = assignment_doc(
        image_id, METHOD, cost.K, found.sheet, resolved, groups, cycles=cycles
    )
    write_json(out / "assignment.json", doc)
    write_json(out / "assign_cost.json", cost_doc(image_id, cost, groups))
    files = ["assignment.json", "assign_cost.json"]
    record_exact = {
        "method": EXACT_METHOD,
        "cost": exact.cost if exact.sheet is not None else None,
        "lower_bound": exact.lower_bound,
        "proven": exact.proven,
        "seconds_stage1": t1,
        "seconds_stage2": t2,
        "n_cuts": exact.n_cuts,
        "n_rounds": exact.n_rounds,
        "n_vertices_reduced": exact.n_vertices,
    }
    exact_path = out / "assignment_exact.json"
    if exact.sheet is not None:
        exact_doc, exact_full = assignment_doc(
            image_id,
            EXACT_METHOD,
            cost.K,
            exact.sheet,
            resolved,
            groups,
            {"proven": exact.proven},
            cycles=cycles,
        )
        write_json(exact_path, exact_doc)
        files.append("assignment_exact.json")
        record_exact |= {
            "n_sheets": len(set(exact.sheet.values())),
            **measured(exact.sheet),
            "place_feasible": place_ok(exact_full, resolved),
        }
    elif exact_path.exists():
        exact_path.unlink()

    return {
        "files": {name: file_record(out / name) for name in files},
        "labels_array_sha256": hashlib.sha256(
            np.ascontiguousarray(fx.labels).tobytes()
        ).hexdigest(),
        "n_regions": len(fx.graph),
        "n_vertices": len(g),
        "n_merge_groups": len(groups),
        "cycles": cycles_record(res, t_cycles),
        "K": cost.K,
        "n_sheets": len(set(found.sheet.values())),
        "ishikawa": {"cost": start.cost, **measured(start.sheet)},
        "local_search": {
            "method": METHOD,
            "total": found.total,
            "cost": found.cost,
            "n_floating": found.n_floating,
            "support_px": found.support_px,
            "width_px": found.width_px,
            "n_moves": found.n_moves,
            "n_swaps": found.n_swaps,
            "converged": found.converged,
            "place_feasible": place_ok(full, resolved),
            "seconds_all_K": curve_s,
        },
        "exact": record_exact,
        "curve": curve,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="판정 표본의 배정과 배정 비용 입력")
    parser.add_argument("ids", nargs="*", help="이 장들만 (기본: 판정 표본 전부)")
    parser.add_argument(
        "--cycles",
        choices=CYCLE_METHODS,
        default="greedy",
        help="순환 해소 방법 (기본 greedy)",
    )
    args = parser.parse_args(argv)
    only, cycles = args.ids, args.cycles
    unknown = [i for i in only if i not in JUDGED_SAMPLE]
    if unknown:
        raise SystemExit(f"표본에 없는 id: {unknown}")
    out_dir = OUT_DIRS[cycles]
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    images = {}
    if only and manifest_path.exists():  # 일부만 다시 만들 때는 나머지를 그대로 둔다
        images = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    for image_id in only or JUDGED_SAMPLE:
        rec = images[image_id] = build_image(image_id, out_dir, cycles=cycles)
        ls, ex, cy = rec["local_search"], rec["exact"], rec["cycles"]
        print(
            f"{image_id}: 순환 {cy['method']} {cy['cost']:.1f} (삭제 {cy['n_deleted']}, "
            f"병합 {cy['n_merge_groups']}, proven={cy['proven']}) · "
            f"K {rec['K']} · 시트 {rec['n_sheets']} · 국소 탐색 {ls['total']:.1f} "
            f"(조각 {ls['n_floating']}) · 정확해 {ex['cost']} proven={ex['proven']} "
            f"{ex['seconds_stage1'] + ex['seconds_stage2']:.1f}s",
            flush=True,
        )
    o, p, c = CFG.optimization, CFG.placement, CFG.output
    manifest = {
        "work_item": "Y5-6, Y5-7",
        "created": date.today().isoformat(),
        "source": "tests/fixtures/v1/<id>/graph.json · labels.npz",
        "scope": SCOPE,
        "cycle_method": cycles,
        "ids": {
            "assignment": "축약 전 region_id (라벨맵과 같다)",
            "assign_cost": "축약 후 — 병합 그룹의 대표 = 최솟값 id (mergeGroups)",
        },
        "cost": "docs/assign-cost.md",
        "config": {
            "depth_distortion_weight": o.depth_distortion_weight,
            "support_weight": o.support_weight,
            "min_width_weight": o.min_width_weight,
            "min_sheet_width_mm": o.min_sheet_width_mm,
            "gstar_mm": p.gstar_mm,
            "g_min_mm": c.g_min_mm,
            "w_f_mm": c.w_f_mm,
            "max_sheets_by_thickness": CFG.max_sheets_by_thickness,
            "exact_solve_timeout_s": o.exact_solve_timeout_s,
            "exact_solve_max_vertices": o.exact_solve_max_vertices,
        },
        "width_rule": "geometry.width.provisional_rule (J3-12 확정 전 임시)",
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            **{name: metadata.version(name) for name in ENV_PACKAGES},
        },
        "images": {i: images[i] for i in JUDGED_SAMPLE if i in images},
    }
    write_json(manifest_path, manifest)
    print(f"→ {manifest_path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

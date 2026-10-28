#!/usr/bin/env python
"""판정 표본 10장의 Ishikawa 정확해 비용표를 만든다 (L6-4, L6-5).

    python scripts/run_ishikawa.py                     # 10 장, 정수계획 대조 포함 (10 분 안쪽)
    python scripts/run_ishikawa.py --no-check          # Ishikawa 만 (몇 초)
    python scripts/run_ishikawa.py p054_portrait_cc0   # 그 장만

입력
    tests/fixtures/v1/<id>/graph.json · labels.npz (C-1). 대상은 ``io.sources.JUDGED_SAMPLE``.
    비용은 예은 Y5-7 비용표 (``graph.assign_cost``, docs/assign-cost.md) 그대로다.

산출: ``data/out/ishikawa/`` (커밋하지 않는다 — 각자 돌려서 만든다)

    manifest.json        장마다 · K 마다 정확해 비용, 쓴 시트 수, 풀이 시간, 정수계획 대조
    <id>/ishikawa.json   K 마다 시트 맵 (축약 후 id — 병합 그룹 대표 = 최솟값 id, ``mergeGroups``)

무엇의 정확해인가
    ``assign_cost`` 의 비용 (같은 시트 가림 쌍 w 합 + λ_d 깊이 왜곡) 을 순서 · 간격 상한 아래서
    최소화한 값이다. 연결성 (시트마다 프레임까지 이어짐) 은 **없다**. 그래서 같은 K 에서 연결성을
    넣은 정수계획 (run_assign.py 의 assignment_exact) 이나 국소 탐색의 비용보다 크지 않다 —
    최적성 갭을 잴 때 아래 경계로 쓴다.

대조 (``--no-check`` 가 아니면)
    같은 비용표로 연결성 없이 푼 정수계획 (``timed_solve_assign``) 과 비용을 비교한다. 정수계획이
    최적을 증명했으면 두 값이 같아야 한다 (부동소수 1e-6 상대 오차까지). 다르면 끝에서 실패한다.
    정수계획 시간 제한은 ``--time-limit`` (기본 60 초) — 증명 못 한 K 는 대조에서 뺀다.

절차 (장마다, scope = all)
    resolve_cycles → contract_merge_groups → K = 1 .. 두께 상한 마다 assign_cost → solve_ishikawa.
    run_assign.py 와 같은 순서라 그쪽 manifest 의 ``curve[].ishikawa_cost`` 와 값이 같다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.graph.acyclic import contract_merge_groups, resolve_cycles
from paper_theater.graph.assign_cost import assign_cost
from paper_theater.graph.assign_ilp import timed_solve_assign
from paper_theater.graph.ishikawa import solve_ishikawa
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE

OUT_DIR = CFG.data_out_dir / "ishikawa"
MANIFEST_NAME = "manifest.json"
SCOPE = "all"
REL_TOL = 1e-6


def write_json(path: Path, doc: dict) -> None:
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def same_cost(a: float, b: float) -> bool:
    return abs(a - b) <= REL_TOL * max(1.0, abs(a), abs(b))


def build_image(image_id: str, ks, check: bool, time_limit_s: float, out_dir: Path) -> dict:
    """한 장의 K 별 정확해. ``out_dir/<id>/ishikawa.json`` 을 쓰고 manifest 기록을 돌려준다."""
    fx = load_fixture_v1(image_id, SCOPE)
    resolved, res = resolve_cycles(fx.graph, SCOPE)
    groups = res.merge_groups
    g = contract_merge_groups(resolved, groups)

    rows, sheets = [], {}
    for K in ks:
        cost = assign_cost(g, K, SCOPE)
        t0 = time.perf_counter()
        found = solve_ishikawa(
            cost.unary,
            cost.order,
            same_sheet_penalty=cost.same_sheet_penalty,
            max_gap=cost.max_gap,
        )
        row = {
            "K": K,
            "cost": found.cost,
            "n_sheets": len(set(found.sheet.values())),
            "seconds": time.perf_counter() - t0,
        }
        if check:
            exact, t1, t2 = timed_solve_assign(
                g,
                K,
                SCOPE,
                unary=cost.unary,
                max_gap=cost.max_gap,
                time_limit_s=time_limit_s,
                max_vertices=len(g),
            )
            row["ilp"] = {
                "cost": exact.cost if exact.sheet is not None else None,
                "proven": exact.proven,
                "seconds": t1 + t2,
            }
        rows.append(row)
        sheets[str(K)] = {str(v): found.sheet[v] for v in sorted(found.sheet)}

    out = Path(out_dir) / image_id
    out.mkdir(parents=True, exist_ok=True)
    write_json(
        out / "ishikawa.json",
        {
            "imageId": image_id,
            "scope": SCOPE,
            "ids": "contracted",
            "mergeGroups": [list(grp) for grp in groups],
            "sheetByK": sheets,
        },
    )
    return {"n_regions": len(fx.graph), "n_vertices": len(g), "byK": rows}


def mismatches(images: dict) -> list[str]:
    """정수계획이 최적을 증명했는데 비용이 다른 (장, K)."""
    bad = []
    for image_id, rec in images.items():
        for row in rec["byK"]:
            ilp = row.get("ilp")
            if (
                ilp
                and ilp["proven"]
                and ilp["cost"] is not None
                and not same_cost(row["cost"], ilp["cost"])
            ):
                bad.append(f"{image_id} K={row['K']}: {row['cost']} vs {ilp['cost']}")
    return bad


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", help="표본 id (없으면 10 장 전부)")
    parser.add_argument("--no-check", action="store_true", help="정수계획 대조를 하지 않는다")
    parser.add_argument("--time-limit", type=float, default=60.0, help="정수계획 K 당 제한 [s]")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)
    unknown = [i for i in args.ids if i not in JUDGED_SAMPLE]
    if unknown:
        raise SystemExit(f"표본에 없는 id: {unknown}")

    out_dir = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / MANIFEST_NAME
    images = {}
    if args.ids and manifest_path.exists():  # 일부만 다시 만들 때는 나머지를 그대로 둔다
        images = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    ks = range(1, CFG.max_sheets_by_thickness + 1)
    for image_id in args.ids or JUDGED_SAMPLE:
        rec = images[image_id] = build_image(
            image_id, ks, not args.no_check, args.time_limit, out_dir
        )
        best = min(rec["byK"], key=lambda r: r["cost"])
        secs = sum(r["seconds"] for r in rec["byK"])
        print(
            f"{image_id}: 정점 {rec['n_vertices']} · 최소 비용 {best['cost']:.1f} (K {best['K']}, "
            f"시트 {best['n_sheets']}) · Ishikawa {secs:.2f}s (K {len(rec['byK'])}개)",
            flush=True,
        )

    manifest = {
        "work_item": "L6-4, L6-5",
        "created": date.today().isoformat(),
        "source": "tests/fixtures/v1/<id>/graph.json",
        "scope": SCOPE,
        "cost": "docs/assign-cost.md (Y5-7), 연결성 없음",
        "ids": "ishikawa.json 은 축약 후 id (mergeGroups)",
        "config": {
            "depth_distortion_weight": CFG.optimization.depth_distortion_weight,
            "max_sheets_by_thickness": CFG.max_sheets_by_thickness,
        },
        "check": None if args.no_check else {"time_limit_s": args.time_limit},
        "images": {i: images[i] for i in JUDGED_SAMPLE if i in images},
    }
    write_json(manifest_path, manifest)
    print(f"→ {manifest_path}")

    bad = mismatches(manifest["images"])
    if bad:
        print("정수계획과 다른 정확해:", *bad, sep="\n  ")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

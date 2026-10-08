#!/usr/bin/env python
"""fixtures/v1 레벨링 배정으로 z 배치 (J4-2) + 최악 노출 결함 면적 (J4-4).

    python scripts/run_place_v1.py

정수계획 배정(예은)을 기다리지 않고 ``tests/fixtures/v1`` 의 최장 경로 레벨링 배정을
``place`` 에 넣는다. 판정 표본 10장 × scope (adj, all).

배치가 되면 ``metrics.worst_exposure`` 로 노출 · 결함 면적을 낸다. c 는 아직 c ≡ 1
더미라 결함 면적은 0 이다 (금요일에 L4-5 c_map 으로 교체).
배치가 안 되면 ``PlacementInfeasible`` 의 원인을 그대로 적는다.

산출: ``data/out/place_v1/results.json``
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.geometry.place import PlacementInfeasible, place
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.metrics.worst_exposure import worst_exposure

SCOPES = ("adj", "all")
OUT_DIR = CFG.data_out_dir / "place_v1"


def run_one(image_id: str, scope: str) -> dict:
    fx = load_fixture_v1(image_id, scope)
    rec = {
        "imageId": image_id,
        "scope": scope,
        "method": fx.method,
        "nSheets": fx.n_sheets,
    }
    try:
        z = place(fx.sheet, fx.graph, scope=scope)
    except PlacementInfeasible as e:
        return rec | {"feasible": False, "reason": e.reason}
    ex = worst_exposure(fx.labels, fx.graph, fx.sheet, z)
    worst = ex.worst_pair
    return rec | {
        "feasible": True,
        "sheetZ": {str(k): v for k, v in z.items()},
        "exposure": {
            "cIsDummy": ex.c_is_dummy,
            "exposedMm2": ex.exposed_mm2,
            "defectMm2": ex.defect_mm2,
            "worstPair": None if worst is None else [worst.front, worst.back],
            "nPairs": len(ex.pairs),
        },
    }


def main() -> int:
    o, p = CFG.output, CFG.placement
    print(f"g* = {p.gstar_mm:g} mm · g_min = {o.g_min_mm:g} mm · T = {o.T_mm:g} mm")
    results = []
    for image_id in JUDGED_SAMPLE:
        for scope in SCOPES:
            r = run_one(image_id, scope)
            results.append(r)
            tail = (
                f"z_max {max(map(float, r['sheetZ'].values())):.2f} mm · "
                f"노출 {r['exposure']['exposedMm2']:.1f} mm²"
                if r["feasible"]
                else f"불가능 — {r['reason']}"
            )
            print(f"{image_id} {scope:3s} K={r['nSheets']:2d}  {tail}")

    n_inf = sum(not r["feasible"] for r in results)
    print(f"불가능 {n_inf} / {len(results)}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    doc = {
        "workItem": "J4-2",
        "fixture": "v1",
        "config": {"gstar_mm": p.gstar_mm, "g_min_mm": o.g_min_mm, "T_mm": o.T_mm},
        "results": results,
    }
    path = OUT_DIR / "results.json"
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

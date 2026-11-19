#!/usr/bin/env python
"""E4 촬영 계획표 — 72장 (g 6 × θ 4 × 3회) 의 무작위 순서와 파일 이름.

    python scripts/r4/geom_plan.py                  # (회차, θ) 블록 12개, 블록 안에서 g 무작위 (사전등록 E4)
    python scripts/r4/geom_plan.py --no-block-theta # 72장 전체 무작위

산출: ``data/out/r4/geom_plan.csv`` (order, g_mm, theta_deg, rep, filename, predicted_band_mm, placement, done).
``placement`` 가 바뀌는 줄마다 카메라를 치웠다가 다시 놓는다 (같은 θ 가 이어져도).
촬영하면서 ``done`` 칸에 표시하고, 사진은 ``filename`` 이름으로 ``data/raw/r4_geom/`` 에 둔다.
시드를 바꾸지 않는다 — 사전등록 E4 가 시드 20261115 로 고정했다.
"""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.measure.geom_specimen import geom_plan


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--out", type=Path, default=CFG.data_out_dir / "r4" / "geom_plan.csv"
    )
    ap.add_argument("--seed", type=int, default=20261115)
    ap.add_argument("--no-block-theta", action="store_true")
    args = ap.parse_args()

    rows = geom_plan(args.seed, block_theta=not args.no_block_theta)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(asdict(rows[0])))
        w.writeheader()
        for r in rows:
            w.writerow(asdict(r))
    blocks = []
    for r in rows:
        if not blocks or blocks[-1][0] != r.placement:
            blocks.append((r.placement, r.theta_deg, r.rep))
    print(f"{len(rows)}행 → {args.out}")
    print(f"카메라 배치 {len(blocks)}번:")
    print("  " + " → ".join(f"{t:g}°(r{rep})" for _p, t, rep in blocks))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

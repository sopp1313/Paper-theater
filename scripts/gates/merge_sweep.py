#!/usr/bin/env python
"""Y2-7 — 병합 전 N₀/C₀ 대 병합 후 N₁/C₁ 를 τ 마다 센다.

    python scripts/gates/merge_sweep.py --all
    python scripts/gates/merge_sweep.py p041_object_cc0 --tau 0.05 0.10

**참고 표다.** G1 판정값은 병합 전 그래프(τ 없음, adj)로 고정돼 있고
(`docs/gates.md` G1), 이 표로 판정용 τ 를 고르지 않는다. 병합이 순환을 얼마나
줄이는지 보여 주는 용도다.

입력: ``data/out/<image_id>/labels.npy`` (병합 전), ``depth.npz``.
      병합은 여기서 ``pixel.merge.sweep_tau`` 로 다시 한다 — run_merge.py 의
      ``tau_*/`` 폴더와 같은 함수·같은 입력이라 결과가 같다.
산출: ``data/out/merge_sweep.csv`` (열: ``cycle_stats.MERGE_SWEEP_COLUMNS``)
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", help="image_id (data/out 아래 폴더 이름)")
    ap.add_argument("--all", action="store_true", help="data/out 전체")
    ap.add_argument(
        "--tau", type=float, nargs="+", default=None, help="기본은 config.merge_tau_sweep"
    )
    ap.add_argument("--out", default=None, help="기본 data/out/merge_sweep.csv")
    args = ap.parse_args()

    import numpy as np

    from paper_theater.config import CFG
    from paper_theater.graph.cycle_stats import MERGE_SWEEP_COLUMNS, merge_sweep_rows

    out_dir = CFG.data_out_dir
    if args.all:
        # ``__`` 가 붙은 폴더는 <image_id>__<tag> 실험 폴더라 뺀다 (g3_supports.find_image_ids 와 같은 규칙)
        images = sorted(
            p.name
            for p in out_dir.iterdir()
            if "__" not in p.name and (p / "labels.npy").exists()
        )
    else:
        images = args.images
    if not images:
        ap.error("image_id 를 주거나 --all 을 쓸 것")

    rows = []
    for image_id in images:
        src = out_dir / image_id
        lab_p, dep_p = src / "labels.npy", src / "depth.npz"
        if not (lab_p.exists() and dep_p.exists()):
            print(f"[{image_id}] labels.npy / depth.npz 가 없어 건너뛴다", file=sys.stderr)
            continue
        labels, depth = np.load(lab_p), np.load(dep_p)["depth"]
        got = merge_sweep_rows(labels, depth, image_id=image_id, taus=args.tau)
        for r in got:
            if r["edge_scope"] == "adj":
                print(
                    f"[{image_id}] τ={r['tau']:.2f}  N {r['n0']}→{r['n1']}  "
                    f"C {r['c0']}→{r['c1']}  (병합 {r['n_merges']})"
                )
        rows += got
    if not rows:
        raise SystemExit("잴 수 있는 사진이 없다. run_segment.py / run_depth.py 를 먼저 돌릴 것.")

    out = Path(args.out) if args.out else out_dir / "merge_sweep.csv"
    with out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=MERGE_SWEEP_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"→ {out.as_posix()}  (참고 표. G1 판정은 병합 전 adj 값)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

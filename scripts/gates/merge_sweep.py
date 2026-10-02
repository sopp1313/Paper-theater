#!/usr/bin/env python
"""Y2-7 — 병합 전 N₀/C₀ 대 병합 후 N₁/C₁ 를 τ 마다 센다.

    python scripts/gates/merge_sweep.py --all
    python scripts/gates/merge_sweep.py p041_object_cc0 --sam-preset week3 --tau 0.05 0.10

**참고 표다.** G1 판정값은 병합 전 그래프(τ 없음, adj)로 고정돼 있고
(`docs/gates.md` G1), 이 표로 판정용 τ 를 고르지 않는다. 병합이 순환을 얼마나
줄이는지 보여 주는 용도다.

입력: ``data/out/<preset>/<image_id>/labels.npy`` (병합 전), ``data/out/_shared/<image_id>/depth.npz``
      (run_g1_batch.py 와 같은 구조. 읽기는 g3_supports.load_outputs 를 쓴다).
      병합은 여기서 ``pixel.merge.sweep_tau`` 로 다시 한다 — run_merge.py 의
      ``tau_*/`` 폴더와 같은 함수·같은 입력이라 결과가 같다.
산출: ``data/out/<preset>/merge_sweep.csv`` (열: ``cycle_stats.MERGE_SWEEP_COLUMNS``).
      ``data/out/merge_sweep.csv`` 는 run_g1_batch.py 의 합본(sam_preset 열 있음)이라 건드리지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    from g3_supports import find_image_ids, load_outputs  # 같은 폴더 — 읽기 규칙을 g3 와 공유

    from paper_theater.config import CFG, SAM_PRESETS
    from paper_theater.graph.cycle_stats import MERGE_SWEEP_COLUMNS, merge_sweep_rows

    any_written = False
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", help="image_id (프리셋 폴더 아래 폴더 이름)")
    ap.add_argument("--all", action="store_true", help="프리셋 폴더 아래 전부")
    ap.add_argument(
        "--sam-preset", choices=(*SAM_PRESETS, "both"), default="both", help="기본 both"
    )
    ap.add_argument(
        "--tau", type=float, nargs="+", default=None, help="기본은 config.merge_tau_sweep"
    )
    ap.add_argument(
        "--out",
        default=None,
        help="CSV 경로 (한 프리셋일 때만). 기본 data/out/<preset>/merge_sweep.csv",
    )
    args = ap.parse_args()

    out_root = CFG.data_out_dir
    presets = list(SAM_PRESETS) if args.sam_preset == "both" else [args.sam_preset]
    if args.out and len(presets) > 1:
        ap.error("--out 은 --sam-preset 을 하나로 정했을 때만 쓴다")

    for preset in presets:
        images = find_image_ids(out_root, [preset]) if args.all else args.images
        if not images:
            ap.error("image_id 를 주거나 --all 을 쓸 것 (해당 프리셋 폴더에 사진이 없을 수도 있다)")

        rows = []
        for image_id in images:
            try:
                labels, depth = load_outputs(out_root, preset, image_id)
            except FileNotFoundError as error:
                print(f"[{preset} {image_id}] 건너뛴다 — {error}", file=sys.stderr)
                continue
            got = merge_sweep_rows(labels, depth, image_id=image_id, taus=args.tau)
            for r in got:
                if r["edge_scope"] == "adj":
                    print(
                        f"[{preset} {image_id}] τ={r['tau']:.2f}  N {r['n0']}→{r['n1']}  "
                        f"C {r['c0']}→{r['c1']}  (병합 {r['n_merges']})"
                    )
            rows += got
        if not rows:
            print(
                f"[{preset}] 잴 수 있는 사진이 없다. run_g1_batch.py 를 먼저 돌릴 것.",
                file=sys.stderr,
            )
            continue
        any_written = True

        # run_g1_batch.py 의 <out>/merge_sweep.csv 는 sam_preset 열이 있는 전체 합본이라
        # 겹치지 않게 프리셋 폴더 아래에 둔다 (열은 프리셋이 폴더로 정해지니 sam_preset 없음)
        out = Path(args.out) if args.out else out_root / preset / "merge_sweep.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=MERGE_SWEEP_COLUMNS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"→ {out.as_posix()}  (참고 표. G1 판정은 병합 전 adj 값)")
    if not any_written:
        raise SystemExit("잴 수 있는 사진이 없다. run_g1_batch.py 를 먼저 돌릴 것.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

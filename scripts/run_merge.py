#!/usr/bin/env python
"""인접 영역 병합 τ 스윕 (L2-3, L2-4, L2-5).

    python scripts/run_merge.py p001_landscape_own__loose
    python scripts/run_merge.py p001_landscape_own__loose --tau 0.05 0.1 0.2

입력: ``data/out/<폴더>/`` 의 labels.npy + depth.npz (segment, depth 를 먼저 돌릴 것)
산출: ``data/out/<폴더>/tau_0.10/`` 마다

    labels.npy         병합 후 라벨맵 (계약 그대로)
    regions.json       region 메타 + 깊이 통계 + merged_from
    merge_preview.png  원본 없이 라벨 경계만

**병합 전 라벨맵은 지우지 않는다.** 그래프 쪽이 병합 전·후 두 버전으로
N₀/C₀ 대 N₁/C₁ 을 채운다 (Y2-7). τ별 폴더를 통째로 예은에게 넘기면 된다 (L2-5).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def merge_doc(base: dict, r, regs: list[dict]) -> dict:
    """τ 폴더에 쓸 regions.json 문서.

    ``stats`` 는 병합 전 분할 단계의 값이지만 ``n_regions`` 만은 이 폴더의
    라벨맵(병합 후)과 맞춘다. 통째로 복사하면 읽는 쪽이 병합 전 영역 수를 보고
    "병합이 안 됐다" 고 잘못 읽는다.
    """
    stats = {
        **base.get("stats", {}),
        "n_regions": r.n_after,
        "n_regions_before_merge": r.n_before,
    }
    return {
        **{k: v for k, v in base.items() if k not in ("regions", "stats")},
        "stats": stats,
        "merge": {
            "tau": r.tau,
            "n_before": r.n_before,
            "n_after": r.n_after,
            "n_merges": r.n_merges,
        },
        "depth_attached": True,
        "regions": regs,
    }


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "folder", help="data/out 아래 폴더 이름 (예: p001_landscape_own__loose)"
    )
    ap.add_argument(
        "--tau",
        type=float,
        nargs="+",
        default=None,
        help="기본은 config.merge_tau_sweep",
    )
    args = ap.parse_args()

    import numpy as np
    from PIL import Image

    from paper_theater.config import CFG
    from paper_theater.pixel.merge import sweep_tau
    from paper_theater.pixel.segment import region_meta

    src = CFG.data_out_dir / args.folder
    lab_p, dep_p = src / "labels.npy", src / "depth.npz"
    for f, how in ((lab_p, "run_segment.py"), (dep_p, "run_depth.py")):
        if not f.exists():
            raise SystemExit(f"{f} 가 없다. {how} 를 --tag 를 맞춰 먼저 돌릴 것.")
    labels, depth = np.load(lab_p), np.load(dep_p)["depth"]

    taus = list(args.tau) if args.tau is not None else list(CFG.pixel.merge_tau_sweep)
    fmt_counts = Counter(f"{t:.2f}" for t in taus)
    dup = sorted(k for k, c in fmt_counts.items() if c > 1)
    if dup:
        ap.error(
            f"tau 값이 소수 둘째 자리에서 겹친다 (결과 폴더가 덮인다): {', '.join(dup)}"
        )

    base = (
        json.loads((src / "regions.json").read_text(encoding="utf-8"))
        if (src / "regions.json").exists()
        else {}
    )
    print(f"[{args.folder}] 병합 전 {int(labels.max()) + 1}영역")
    print(
        f"{'τ':>6}{'영역':>6}{'병합':>6}   목표 {CFG.pixel.target_vertices_min}~{CFG.pixel.target_vertices_max}"
    )
    for r in sweep_tau(labels, depth, taus):
        out = src / f"tau_{r.tau:.2f}"
        out.mkdir(exist_ok=True)
        np.save(out / "labels.npy", r.labels)
        regs = region_meta(r.labels, depth=depth)
        for reg in regs:
            reg["merged_from"] = r.merged_from[reg["id"]]
        doc = merge_doc(base, r, regs)
        (out / "regions.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        edge = np.zeros(r.labels.shape, bool)
        edge[:, :-1] |= r.labels[:, :-1] != r.labels[:, 1:]
        edge[:-1, :] |= r.labels[:-1, :] != r.labels[1:, :]
        g = (depth * 255).astype(np.uint8)
        g[edge] = 255
        Image.fromarray(g).save(out / "merge_preview.png")
        print(
            f"{r.tau:>6.2f}{r.n_after:>6}{r.n_merges:>6}   → {out.relative_to(ROOT).as_posix()}/"
        )
    print(
        "\n'순환 수' 열은 예은 cycles.py 로 채운다 (L2-4). τ별 폴더를 그대로 전달할 것 (L2-5)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""가림 관계 방향 결정 (L2-8, L2-11, L2-10).

    python scripts/run_relation.py p001_landscape_own__loose --boundary <예은 boundary.npz>
    python scripts/run_relation.py p001_landscape_own__loose/tau_0.10 --boundary ...
    python scripts/run_relation.py ... --no-nonadjacent

입력: 폴더의 labels.npy, 그리고 깊이 (그 폴더 또는 상위 폴더의 depth.npz).
      ``--boundary`` 는 **예은 Y1-12 가 만든 경계 화소 파일**이다. 두 형식을
      받는다 — CSR(``pairs``/``bnd_ptr``/``bnd_yx``/``bnd_side``/``boundary_len``)
      과 쌍별 키(``"{a}-{b}"`` → int32 [N,2]). CSR 이면 경계 길이도 파일에서
      읽는다. ``--lengths`` 로 JSON 을 주면 그것이 우선이고, 둘 다 없으면
      라벨맵에서 같은 정의로 센다.
산출: 폴더의 ``relation.json`` — 예은이 받아 직렬화한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", help="data/out 아래 폴더 (tau 하위 폴더도 가능)")
    ap.add_argument("--boundary", required=True, help="예은 쪽 경계 화소 .npz")
    ap.add_argument(
        "--lengths", default=None, help='예은 쪽 {"a-b": shared_boundary_px} JSON (선택)'
    )
    ap.add_argument("--no-nonadjacent", action="store_true", help="L2-10 비인접 후보를 건너뛴다")
    args = ap.parse_args()

    import numpy as np

    from paper_theater.config import CFG
    from paper_theater.pixel.relation import (
        BoundaryLengthsMissing,
        adjacent_edges,
        load_boundary,
        load_boundary_lengths,
        nonadjacent_edges,
    )

    folder = CFG.data_out_dir / args.folder
    labels = np.load(folder / "labels.npy")
    dep_p = next(
        (p / "depth.npz" for p in (folder, folder.parent) if (p / "depth.npz").exists()), None
    )
    if dep_p is None:
        raise SystemExit("depth.npz 를 찾지 못했다. run_depth.py 를 먼저 돌릴 것.")
    depth = np.load(dep_p)["depth"]
    boundary = load_boundary(args.boundary)
    if args.lengths:
        lengths = json.loads(Path(args.lengths).read_text(encoding="utf-8"))
    else:
        # CSR 형식은 boundary_len 을 들고 있다. 있으면 그걸 쓴다 —
        # 그래프 쪽과 경계 길이가 갈리지 않게 하는 것이 목적이다 (L2-11 이 이 값을 쓴다).
        #
        # 없을 때만 라벨맵에서 센다. 모양이 틀린 boundary_len 은 ValueError 로
        # 그대로 올라가 여기서 멈춘다 — 깨진 파일을 "없는 파일" 로 삼키면
        # relation.json 이 조용히 다른 값으로 만들어진다.
        try:
            lengths = load_boundary_lengths(args.boundary)
        except BoundaryLengthsMissing:
            lengths = None

    n = int(labels.max()) + 1
    bad = [k for k in boundary if max(int(x) for x in k.split("-")) >= n]
    if bad:
        raise SystemExit(
            f"경계 파일에 라벨맵에 없는 id 가 있다: {bad[:5]}… 같은 라벨맵으로 만든 파일인지 확인할 것"
        )

    adj = adjacent_edges(labels, depth, boundary, lengths=lengths)
    non = [] if args.no_nonadjacent else nonadjacent_edges(labels, depth, set(boundary))
    doc = {
        "labels": (folder / "labels.npy").relative_to(ROOT).as_posix(),
        "depth": dep_p.relative_to(ROOT).as_posix(),
        "boundary": Path(args.boundary).as_posix(),
        "params": {
            "boundary_band_px": CFG.pixel.boundary_band_px,
            "direction_min_depth_diff": CFG.pixel.direction_min_depth_diff,
            "confidence": "x/(x+scale), x=|Δd|·L, 임시 (L2-11)",
            "confidence_scale": CFG.pixel.confidence_scale,
            "nonadjacent_radius_px": round(CFG.nonadjacent_radius_px, 2),
            "theta_deg": CFG.viewing.theta_deg,
        },
        "direction_convention": "+1 = a 가 b 를 가린다 (a 가 앞), -1 = 반대, 0 = 미정",
        "edges": adj + non,
    }
    out = folder / "relation.json"
    out.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    c = Counter(e["direction"] for e in adj)
    print(f"[{args.folder}] 인접 {len(adj)}쌍 — +1 {c[1]} · -1 {c[-1]} · 미정 {c[0]}")
    if not args.no_nonadjacent:
        print(
            f"  비인접 후보 {len(non)}쌍 (반경 {CFG.nonadjacent_radius_px:.0f}px, 참고용 — G1 판정은 인접 기준)"
        )
    print(f"  → {out.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

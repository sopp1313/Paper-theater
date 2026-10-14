#!/usr/bin/env python
"""가림 관계 방향 결정 (L2-8, L2-11, L2-10).

    python scripts/run_relation.py p001_landscape_own__loose --boundary <예은 boundary.npz>
    python scripts/run_relation.py p001_landscape_own__loose/tau_0.10 --boundary ...
    python scripts/run_relation.py ... --no-nonadjacent
    python scripts/run_relation.py p021_indoor_cc0 --boundary ... --depth <…__unc/depth.npz>

입력: 폴더의 labels.npy, 그리고 깊이 (그 폴더 또는 상위 폴더의 depth.npz. ``--depth`` 로
      다른 파일을 고를 수 있다 — ``run_depth.py --uncertainty --tag unc`` 결과처럼 깊이는
      같고 불확실도만 더 있는 파일을 쓸 때). depth.npz 에 ``uncertainty`` 가 있으면 간선의
      ``features.depth_uncertainty`` 를 채운다 (L5-4, 밴드 화소 평균). 없으면 None.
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


def _relative(path: Path) -> str:
    """레포 안이면 상대 경로, 밖이면 그대로. relation.json 에 적는 용도."""
    path = path.resolve()
    try:
        return path.relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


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
    ap.add_argument(
        "--depth",
        default=None,
        help="쓸 depth.npz. 생략하면 폴더(또는 상위 폴더)의 것. 'uncertainty' 가 있으면 같이 쓴다",
    )
    args = ap.parse_args()

    import numpy as np

    from paper_theater.config import CFG
    from paper_theater.pixel.relation import (
        BoundaryLengthsMissing,
        adjacent_edges,
        boundary_lengths,
        load_boundary,
        load_boundary_lengths,
        nonadjacent_edges,
    )

    folder = CFG.data_out_dir / args.folder
    labels = np.load(folder / "labels.npy")
    if args.depth is not None:
        dep_p = Path(args.depth)
        if not dep_p.exists():
            raise SystemExit(f"--depth 파일이 없다: {dep_p.as_posix()}")
    else:
        dep_p = next(
            (p / "depth.npz" for p in (folder, folder.parent) if (p / "depth.npz").exists()),
            None,
        )
    if dep_p is None:
        raise SystemExit("depth.npz 를 찾지 못했다. run_depth.py 를 먼저 돌릴 것.")
    depth_npz = np.load(dep_p)
    depth = depth_npz["depth"]
    # 불확실도는 run_depth.py --uncertainty 로 쟀을 때만 들어 있다 (L4-1). 없으면 None 으로
    # 두고 특징도 None 이다 — 0 으로 채우지 않는다
    uncertainty = depth_npz["uncertainty"] if "uncertainty" in depth_npz.files else None
    boundary = load_boundary(args.boundary)
    # 라벨맵에서 센 경계 길이. 아래 두 검사(값 대조, 쌍 대조)가 같은 값을 쓴다.
    label_lengths = boundary_lengths(labels)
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
        else:
            # 형식이 맞다고 같은 라벨맵에서 나온 값이라는 보장은 없다. 옛 산출물을
            # 그대로 두고 라벨맵만 다시 만든 경우가 그렇다. 멈추지는 않는다 —
            # 어느 쪽이 맞는지는 사람이 정한다. 다만 조용히 넘어가지는 않는다.
            # 쌍이 다 있는지는 아래에서 따로 본다. 여기서는 **값**만 견준다.
            mismatched = [key for key, value in lengths.items() if label_lengths.get(key) != value]
            if mismatched:
                print(
                    f"경고: boundary_len 이 라벨맵에서 센 값과 다른 쌍 "
                    f"{len(mismatched)}/{len(lengths)}개. 예: {mismatched[:5]} — "
                    f"같은 라벨맵으로 만든 파일인지 확인할 것",
                    file=sys.stderr,
                )

    n = int(labels.max()) + 1
    bad = [k for k in boundary if max(int(x) for x in k.split("-")) >= n]
    if bad:
        raise SystemExit(
            f"경계 파일에 라벨맵에 없는 id 가 있다: {bad[:5]}… 같은 라벨맵으로 만든 파일인지 확인할 것"
        )

    # 쌍이 빠짐없이 들어 있는지 본다. adjacent_edges 는 **경계 파일에 있는 쌍만**
    # 훑으므로, 빠진 쌍은 relation.json 에서 간선 자체가 사라진다. 없는 간선은
    # 아무 데도 기록되지 않아 뒤에서 알아챌 방법이 없다. 그래서 여기서 멈춘다.
    missing = sorted(set(label_lengths) - set(boundary))
    extra = sorted(set(boundary) - set(label_lengths))
    if missing or extra:
        raise SystemExit(
            f"경계 파일의 쌍이 라벨맵과 다르다 — 빠진 쌍 {len(missing)}개 {missing[:5]}, "
            f"없는 쌍 {len(extra)}개 {extra[:5]}. 같은 라벨맵으로 만든 파일인지 확인할 것"
        )

    adj = adjacent_edges(labels, depth, boundary, lengths=lengths, uncertainty=uncertainty)
    non = [] if args.no_nonadjacent else nonadjacent_edges(labels, depth, set(boundary))
    doc = {
        "labels": (folder / "labels.npy").relative_to(ROOT).as_posix(),
        "depth": _relative(dep_p),
        "uncertainty": None if uncertainty is None else _relative(dep_p) + " ['uncertainty']",
        "boundary": Path(args.boundary).as_posix(),
        "params": {
            "boundary_band_px": CFG.pixel.boundary_band_px,
            "direction_min_depth_diff": CFG.pixel.direction_min_depth_diff,
            "confidence": "x/(x+scale), x=|Δd|·L, 임시 (L2-11)",
            "confidence_scale": CFG.pixel.confidence_scale,
            "depth_uncertainty": "밴드 화소(a 쪽 + b 쪽) 불확실도 평균, 비인접·미측정은 null (L5-4)",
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
    if uncertainty is None:
        print("  불확실도 없음 (depth.npz 에 'uncertainty' 가 없다) → depth_uncertainty 는 null")
    else:
        filled = [e["features"]["depth_uncertainty"] for e in adj]
        filled = [u for u in filled if u is not None]
        print(
            f"  depth_uncertainty 채움 {len(filled)}/{len(adj)}쌍"
            + (f" · 중앙값 {float(np.median(filled)):.4f}" if filled else "")
        )
    if not args.no_nonadjacent:
        print(
            f"  비인접 후보 {len(non)}쌍 (반경 {CFG.nonadjacent_radius_px:.0f}px, 참고용 — G1 판정은 인접 기준)"
        )
    print(f"  → {out.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

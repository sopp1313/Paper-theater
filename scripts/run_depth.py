#!/usr/bin/env python
"""깊이 추정 단계만 실행한다 (L1-5, L1-7, L1-3).

    python scripts/run_depth.py data/raw/p001_landscape_own.jpg
    python scripts/run_depth.py --tag loose  <이미지>     segment 결과 폴더에 붙인다
    python scripts/run_depth.py --compare <이미지>        세 업샘플 방식 비교 (L1-10, L1-11)
    python scripts/run_depth.py --uncertainty <이미지>    화소별 불확실도도 잰다 (L4-1)
    python scripts/run_depth.py --all

산출: ``data/out/<image_id>[__tag]/`` 에

    depth.npz            float32, [0,1], 클수록 멂 (키 'depth'). --uncertainty 면 'uncertainty' 도
    depth.json           메타 + 방향 확인값
    depth_preview.png    원본 | 깊이 (밝을수록 멂)  ← L1-3 육안 확인

같은 폴더에 segment 결과(labels.npy)가 있으면 영역별 깊이 통계를 depth.json 의
"regions" 에 넣는다. regions.json 은 segment 단계 파일이라 건드리지 않는다.
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def main() -> int:
    """인자를 읽어 사진마다 깊이(와 선택 시 불확실도)를 추정하고 저장한다."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", help="사진 경로")
    ap.add_argument("--all", action="store_true", help="data/raw 전체")
    ap.add_argument(
        "--upsample",
        default="guided_filter",
        choices=["guided_filter", "joint_bilateral", "naive_blur"],
        help="joint_bilateral 은 비교군(L1-11), naive_blur 는 ablation(L1-10)",
    )
    ap.add_argument("--compare", action="store_true", help="세 방식을 한 미리보기에 나란히")
    ap.add_argument(
        "--uncertainty",
        action="store_true",
        help="화소별 불확실도도 잰다 (L4-1, tta_std). 추론이 변환 수만큼 늘어난다",
    )
    ap.add_argument("--tag", default=None, help="산출 폴더 꼬리표. run_segment 의 --tag 와 맞출 것")
    args = ap.parse_args()

    from paper_theater.config import CFG

    paths = [Path(p) for p in args.images]
    if args.all:
        paths += sorted(p for p in CFG.data_raw_dir.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not paths:
        ap.error("사진 경로나 --all 이 필요하다")
    stems = Counter(p.stem for p in paths)
    dup = sorted(s for s, c in stems.items() if c > 1)
    if dup:
        ap.error(f"같은 이름의 사진이 두 번 들어왔다 (결과 폴더가 덮인다): {', '.join(dup)}")

    import numpy as np

    from paper_theater.pixel.depth import (
        UPSAMPLE_METHODS,
        estimate_depth,
        normalize_far,
        region_depth_stats,
        save_depth,
        save_preview,
        sharpness_stats,
        upsample,
    )

    near = CFG.pixel.depth_raw_larger_is_near
    print(
        f"{CFG.models.depth_model_id} · device {CFG.resolve_device()} · 원출력 가정: "
        f"{'클수록 가깝다' if near else '클수록 멀다'} → 저장: 클수록 멂"
    )
    for p in paths:
        res = estimate_depth(p, method=args.upsample, uncertainty=args.uncertainty)
        out_dir = CFG.data_out_dir / (res.image_id + (f"__{args.tag}" if args.tag else ""))
        lab_p = out_dir / "labels.npy"
        labels = np.load(lab_p) if lab_p.exists() else None
        regs = region_depth_stats(labels, res.depth) if labels is not None else None
        save_depth(res, out_dir, regions=regs)

        extra = {}
        if args.compare:
            low = normalize_far(res.raw)
            extra = {m: upsample(low, res.image, m) for m in UPSAMPLE_METHODS if m != args.upsample}
        save_preview(res, out_dir / "depth_preview.png", extra)

        pr = res.meta["direction_probe"]
        top, bot = pr["raw_top_mean"], pr["raw_bottom_mean"]
        guess = "클수록 가깝다" if bot > top else "클수록 멀다"
        print(f"\n[{res.image_id}] 원출력 {res.meta['raw_size']} → 작업 {res.meta['work_size']}")
        print(
            f"  추론 {res.meta['timing_s']['inference']}s / 전체 {res.meta['timing_s']['total']}s"
        )
        print(
            f"  방향 확인(참고) 위 10% {top:.3f} · 아래 10% {bot:.3f} → 원출력은 '{guess}' 로 보임"
            + (
                ""
                if (guess == "클수록 가깝다") == near
                else "   ← config 가정과 다르다! 미리보기로 확인할 것"
            )
        )

        if res.uncertainty is not None:
            unc_stats = res.meta["uncertainty_stats"]
            print(
                f"  불확실도 중앙값 {unc_stats['median']:.4f} · 90% {unc_stats['p90']:.4f}"
                f" · 최대 {unc_stats['max']:.4f}"
                f" ({res.meta['timing_s']['uncertainty']}s) → depth.npz 의 'uncertainty'"
            )
        if regs is not None:
            print(f"  depth.json 에 영역별 깊이 통계 넣음 ({len(regs)}개 영역)")
            if args.compare:
                print(f"    {'방식':<18}{'경계±1px':>10}{'내부':>9}{'비':>7}")
                for m in UPSAMPLE_METHODS:
                    d = res.depth if m == args.upsample else extra[m]
                    s = sharpness_stats(d, labels)
                    print(f"    {m:<18}{s['edge']:10.4f}{s['interior']:9.4f}{s['ratio']:7.2f}")
                print("    경계 값이 클수록 또렷하다. 비만 보면 전체를 뭉갠 쪽이 유리해진다")
        print(
            f"  → {out_dir.relative_to(ROOT).as_posix()}/depth_preview.png 를 열어 확인할 것 (L1-3)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

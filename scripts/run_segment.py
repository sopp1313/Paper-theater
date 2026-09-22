#!/usr/bin/env python
"""영역 분할 단계만 실행한다 (L1-6, L1-7).

    python scripts/run_segment.py data/raw/p001_landscape_own.jpg
    python scripts/run_segment.py --all
    python scripts/run_segment.py --points 16  <이미지>   빠른 확인용 (기본 32)
    python scripts/run_segment.py --hist                 정점 수 표 (L1-9)

산출: ``data/out/<image_id>/`` 에

    labels.npy            int32 라벨맵 (작업 해상도, 장변 1024)
    regions.json          region 메타 + 파라미터 + 진단값
    segment_preview.png   원본 | 라벨 경계 (육안 확인용)

구현은 ``paper_theater.pixel.segment`` 에 있다. 여기는 인자 처리만 한다.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def cmd_hist() -> int:
    from paper_theater.config import CFG

    lo, hi = CFG.pixel.target_vertices_min, CFG.pixel.target_vertices_max
    rows = []
    for f in sorted(CFG.data_out_dir.glob("*/regions.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        # 같은 사진의 sweep·tag 결과가 따로 있으므로 사진 이름이 아니라 결과 폴더 이름으로 센다
        rows.append((f.parent.name, d["stats"]["n_regions"], d["params"]["points_per_side"]))
    if not rows:
        print("regions.json 이 없다. 먼저 분할을 돌릴 것.")
        return 1
    print(f"{'결과 폴더':<28}{'정점':>6}  {'pps':>4}  목표 {lo}~{hi}")
    for iid, n, pps in rows:
        mark = "미달" if n < lo else ("초과" if n > hi else "")
        print(f"{iid:<28}{n:>6}  {pps:>4}  {'#' * min(n // 5, 40)} {mark}")
    under = sum(n < lo for _, n, _ in rows)
    print(f"\n결과 {len(rows)}건 중 {lo}개 미만 {under}건 → L2-6(SLIC) 착수 판단 근거")
    return 0


def cmd_sweep(paths, *, preview: bool) -> int:
    """L1-8. 세 조합 결과를 태그 폴더에 따로 남기고 표로 비교한다."""
    import numpy as np
    from PIL import Image

    from paper_theater.config import CFG
    from paper_theater.pixel.segment import save_result, segment_image

    lo, hi = CFG.pixel.target_vertices_min, CFG.pixel.target_vertices_max
    rows = []
    for p in paths:
        src = np.asarray(Image.open(p).convert("RGB")) if preview else None
        for tag, (pps, iou, stab, area) in zip("ABC", CFG.pixel.sam_sweep, strict=True):
            print(f"[{p.stem}] 조합 {tag}: pps {pps} · iou {iou} · stab {stab} · area {area} …")
            res = segment_image(
                p,
                min_area=area,
                points_per_side=pps,
                pred_iou_thresh=iou,
                stability_score_thresh=stab,
            )
            save_result(res, CFG.data_out_dir / f"{res.image_id}__sweep{tag}", preview_src=src)
            s = res.meta["stats"]
            big = max(r["area_px"] for r in res.regions) / res.labels.size
            rows.append(
                (
                    p.stem,
                    tag,
                    s["n_sam_masks"],
                    s["unassigned_ratio"],
                    s["n_regions"],
                    big,
                    res.meta["timing_s"]["sam"],
                )
            )
    print(
        f"\n{'image_id':<24}{'조합':>4}{'마스크':>7}{'미배정':>8}{'영역':>6}{'최대영역':>9}{'SAM s':>8}"
    )
    for iid, tag, nm, un, nr, big, ts in rows:
        mark = "" if lo <= nr <= hi else ("  미달" if nr < lo else "  초과")
        print(f"{iid:<24}{tag:>4}{nm:>7}{un:>8.1%}{nr:>6}{big:>9.1%}{ts:>8.1f}{mark}")
    print(f"\n목표 정점 {lo}~{hi}. 미배정·최대영역이 작고 영역 수가 범위 안인 조합을 고른다.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("images", nargs="*", help="사진 경로")
    ap.add_argument("--all", action="store_true", help="data/raw 전체")
    ap.add_argument("--points", type=int, default=None, help="SAM points_per_side 덮어쓰기")
    ap.add_argument("--iou", type=float, default=None, help="pred_iou_thresh (기본 0.88)")
    ap.add_argument(
        "--stability", type=float, default=None, help="stability_score_thresh (기본 0.95)"
    )
    ap.add_argument(
        "--crop-layers", type=int, default=None, help="crop_n_layers (기본 0, 1 이상은 수 배 느림)"
    )
    ap.add_argument("--min-area", type=int, default=None, help="흡수 면적 기준 px (기본 400)")
    ap.add_argument("--min-width", type=int, default=None, help="흡수 폭 기준 px (기본 4)")
    ap.add_argument(
        "--tag", default=None, help="산출 폴더 뒤에 붙일 이름. 실험 결과를 덮어쓰지 않게"
    )
    ap.add_argument("--no-preview", action="store_true", help="미리보기 PNG 를 만들지 않는다")
    ap.add_argument("--hist", action="store_true", help="정점 수 표 (L1-9)")
    ap.add_argument(
        "--sweep",
        action="store_true",
        help="config.sam_sweep 세 조합을 차례로 돌리고 표로 비교 (L1-8). 결과는 __sweepA/B/C",
    )
    args = ap.parse_args()

    if args.hist:
        return cmd_hist()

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
    from PIL import Image

    from paper_theater.pixel.segment import save_result, segment_image

    if args.sweep:
        return cmd_sweep(paths, preview=not args.no_preview)

    lo, hi = CFG.pixel.target_vertices_min, CFG.pixel.target_vertices_max
    print(f"SAM {CFG.models.sam_variant} · device {CFG.resolve_device()}")
    for p in paths:
        print(f"\n[{p.stem}] 분할 중… (CPU 라 수 분 걸릴 수 있다)")
        res = segment_image(
            p,
            min_area=args.min_area,
            min_width=args.min_width,
            points_per_side=args.points,
            pred_iou_thresh=args.iou,
            stability_score_thresh=args.stability,
            crop_n_layers=args.crop_layers,
        )
        src = None if args.no_preview else np.asarray(Image.open(p).convert("RGB"))
        out_dir = CFG.data_out_dir / (res.image_id + (f"__{args.tag}" if args.tag else ""))
        out = save_result(res, out_dir, preview_src=src)
        s = res.meta["stats"]
        n = s["n_regions"]
        verdict = (
            "목표 범위"
            if lo <= n <= hi
            else ("미달 → L2-6 검토" if n < lo else "초과 → L2-3 병합으로 줄인다")
        )
        print(f"  SAM 마스크 {s['n_sam_masks']}개, 미배정 {s['unassigned_ratio']:.1%}")
        print(f"  흡수 전 성분 {s['n_components_before_absorb']:,} → 영역 {n}  ({verdict})")
        pr = res.meta["params"]
        print(
            f"  pps {pr['points_per_side']} · iou {pr['pred_iou_thresh']} · stab {pr['stability_score_thresh']} · crop {pr['crop_n_layers']} · area {pr['min_region_area_px']} · width {pr['min_region_width_px']}"
        )
        big = max(res.regions, key=lambda r: r["area_px"])
        tot = res.labels.size
        print(
            f"  가장 큰 영역 {big['area_px'] / tot:.1%} (그중 SAM 미배정 {big['filled_ratio']:.0%})"
        )
        print(f"  SAM {res.meta['timing_s']['sam']}s / 전체 {res.meta['timing_s']['total']}s")
        print(f"  → {out.relative_to(ROOT).as_posix()}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

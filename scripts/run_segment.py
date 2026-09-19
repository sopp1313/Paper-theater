#!/usr/bin/env python
"""영역 분할 단계만 실행한다 (L1-7).

    python scripts/run_segment.py data/raw/p001_portrait_own.jpg
    python scripts/run_segment.py --all
    python scripts/run_segment.py --sweep  <이미지>   SAM 파라미터 3조합 실험 (L1-8)
    python scripts/run_segment.py --hist             정점 수 히스토그램 (L1-9)

산출: ``data/out/<image_id>/labels.npy`` + ``regions.json``

라벨맵은 **겹침도 빈틈도 없는** int32 한 장이다. SAM 자동 마스크는 서로
겹치고 이미지 전체를 덮지 않으므로 여기서 해소한다 (L1-6).

구현은 ``paper_theater.pixel.segment`` 에 있다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("image", nargs="?", help="사진 경로")
    ap.add_argument("--all", action="store_true", help="data/raw 전체를 처리한다")
    ap.add_argument(
        "--sweep",
        action="store_true",
        help="points_per_side / pred_iou_thresh / min_mask_region_area 3조합 (L1-8)",
    )
    ap.add_argument(
        "--hist",
        action="store_true",
        help="이미 산출된 regions.json 들의 정점 수 히스토그램. 목표 30~80 대비 (L1-9)",
    )
    ap.add_argument("--tau", type=float, default=None, help="병합 깊이 범위 상한 (L2-4 스윕)")
    args = ap.parse_args()

    if not any([args.image, args.all, args.hist]):
        ap.error("이미지 경로, --all, 또는 --hist 가 필요하다")

    from paper_theater.config import CFG

    print(
        f"device={CFG.resolve_device()}  SAM={CFG.models.sam_variant}  "
        f"목표 정점 {CFG.pixel.target_vertices_min}~{CFG.pixel.target_vertices_max}"
    )
    raise SystemExit("paper_theater/pixel/segment.py 가 아직 비어 있다 (L1-6).")


if __name__ == "__main__":
    raise SystemExit(main())

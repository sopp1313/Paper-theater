#!/usr/bin/env python
"""깊이 추정 단계만 실행한다 (L1-7).

    python scripts/run_depth.py data/raw/p001_portrait_own.jpg
    python scripts/run_depth.py --all            data/raw 전체
    python scripts/run_depth.py --viz  <이미지>   시각화 PNG 도 남긴다 (L1-3 육안 확인)

산출: ``data/out/<image_id>/depth.npz`` + ``depth.json``

구현은 ``paper_theater.pixel.depth`` 에 있다. 이 스크립트는 인자 처리와
경로 유도만 한다 — 로직을 여기에 쓰지 않는다.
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
    ap.add_argument("--viz", action="store_true", help="시각화 PNG 를 함께 남긴다")
    ap.add_argument(
        "--upsample",
        default="guided_filter",
        choices=["guided_filter", "joint_bilateral", "naive_blur"],
        help="joint_bilateral 은 비교군(L1-11), naive_blur 는 ablation(L1-10)",
    )
    args = ap.parse_args()

    if not args.image and not args.all:
        ap.error("이미지 경로나 --all 이 필요하다")

    from paper_theater.config import CFG

    print(f"device={CFG.resolve_device()}  model={CFG.models.depth_model_id}")
    raise SystemExit("paper_theater/pixel/depth.py 가 아직 비어 있다 (L1-5).")


if __name__ == "__main__":
    raise SystemExit(main())

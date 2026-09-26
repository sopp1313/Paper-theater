#!/usr/bin/env python
"""시험용 주석 세트를 만든다 — SAM·깊이 없이 창만 띄워 보고 싶을 때 쓴다.

    python tools/annotate/make_demo.py
    python tools/annotate/annotate.py --who yungyo --image demo

사진 대신 합성 장면(하늘·땅·집·지붕·창·나무·해)을 그린다. 실제 주석에는 쓰지
않는다. 다 보고 나면 ``data/annot/demo.*`` 네 파일을 지우면 된다.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import set_paths

DEMO_ID = "demo"

# 영역 색 (RGB). 라벨 순서와 같다.
COLORS = [
    (150, 190, 235),  # 0 하늘
    (120, 155, 95),  # 1 땅
    (205, 185, 160),  # 2 집
    (150, 80, 70),  # 3 지붕
    (245, 235, 180),  # 4 창
    (120, 90, 65),  # 5 나무 줄기
    (85, 135, 80),  # 6 나뭇잎
    (250, 215, 110),  # 7 해
]


def _disk(shape, cy, cx, r) -> np.ndarray:
    yy, xx = np.ogrid[: shape[0], : shape[1]]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r * r


def demo_labels(h: int = 682, w: int = 1024) -> np.ndarray:
    """4-연결 단일 성분 · 0..N-1 연속 계약을 지키는 합성 라벨맵."""
    lab = np.zeros((h, w), np.int32)  # 0 하늘
    ground = int(h * 0.62)
    lab[ground:, :] = 1  # 1 땅

    lab[_disk(lab.shape, int(h * 0.18), int(w * 0.84), int(h * 0.09))] = 7  # 해

    hx0, hx1 = int(w * 0.30), int(w * 0.58)  # 집
    hy0 = int(h * 0.38)
    lab[hy0:ground, hx0:hx1] = 2

    for i in range(int(h * 0.16)):  # 지붕 (삼각형)
        t = i / (h * 0.16)
        half = int((hx1 - hx0) / 2 * (1 - t)) + 4
        cx = (hx0 + hx1) // 2
        lab[hy0 - int(h * 0.16) + i, cx - half : cx + half] = 3

    wy0, wx0 = int(h * 0.46), int(w * 0.36)  # 창
    lab[wy0 : wy0 + int(h * 0.10), wx0 : wx0 + int(w * 0.07)] = 4

    tx = int(w * 0.72)  # 나무
    lab[int(h * 0.40) : ground, tx : tx + int(w * 0.025)] = 5
    lab[_disk(lab.shape, int(h * 0.36), tx + int(w * 0.012), int(h * 0.13))] = 6
    return lab


def demo_photo(labels: np.ndarray) -> np.ndarray:
    """라벨마다 색을 칠하고 세로 그라데이션과 잡음을 섞어 사진처럼 만든다."""
    h, w = labels.shape
    img = np.zeros((h, w, 3), np.float32)
    for i, c in enumerate(COLORS):
        img[labels == i] = c
    grad = np.linspace(1.12, 0.84, h, dtype=np.float32)[:, None, None]
    rng = np.random.default_rng(0)
    img = img * grad + rng.normal(0, 4.0, img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=None, help="산출 폴더 (기본 data/annot)")
    ap.add_argument("--image-id", default=DEMO_ID)
    args = ap.parse_args()

    from PIL import Image

    import prepare
    from paper_theater.config import CFG

    directory = Path(args.out) if args.out else CFG.data_annot_dir
    directory.mkdir(parents=True, exist_ok=True)

    labels = demo_labels()
    tmp = directory / f"{args.image_id}.source.jpg"
    Image.fromarray(demo_photo(labels)).save(tmp, quality=95)
    try:
        doc = prepare.prepare_one(
            args.image_id,
            labels,
            tmp,
            tau=None,
            source="make_demo.py",
            directory=directory,
        )
    finally:
        tmp.unlink(missing_ok=True)

    p = set_paths(args.image_id, directory)
    print(f"영역 {doc['n_regions']} · 인접 쌍 {doc['n_pairs']}")
    print(f"→ {p['pairs'].parent}")
    print(
        f"\n이제 창을 띄워 볼 것:\n  python tools/annotate/annotate.py --who yungyo --image {args.image_id}"
    )
    print(
        f"\n다 보고 나면 지울 것: {args.image_id}.labels.npz · .work.jpg · .pairs.json · .<이름>.json"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

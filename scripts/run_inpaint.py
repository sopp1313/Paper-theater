#!/usr/bin/env python
"""영역별 그림 층 만들기 — 가려진 띠를 LaMa 로 채운다 (L4-2).

    python scripts/run_inpaint.py p021_indoor_cc0
    python scripts/run_inpaint.py p021_indoor_cc0 --band-px 30
    python scripts/run_inpaint.py p021_indoor_cc0 --relation data/out/p021_indoor_cc0/relation.json
    python scripts/run_inpaint.py p021_indoor_cc0 --only 3 7 12

입력: ``data/out/<폴더>/<labels-dir>/labels.npy``, ``regions.json`` 의 ``source`` 에
      적힌 원본 사진, 그리고 어느 영역이 앞인지.
      ``--relation`` 을 주면 그 relation.json 의 간선을 쓴다. 안 주면 그 폴더(또는
      상위 폴더)의 ``depth.npz`` 로 인접 쌍의 방향을 새로 정한다 (pixel/relation.py).
산출: ``<labels-dir>/inpaint/`` 에

    layer_<id>.png       영역마다 RGBA. 영역 자체는 원본, 띠는 채운 값, 나머지는 투명
    inpaint.json         쓴 띠 폭, 둘레 폭, 영역별 앞 영역 · 띠 넓이 · 걸린 시간
    inpaint_preview.png  띠가 넓은 영역 몇 개를 회색 바탕에 얹은 것

LaMa 가 설치되어 있어야 한다. 방법은 requirements.txt 의 LaMa 항목에 있다.
CPU 에서 영역 하나에 수 초 ~ 20 초쯤 걸린다. ``--only`` 로 몇 영역만 먼저 볼 수 있다.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

NUM_PREVIEW_TILES = 6
PREVIEW_BACKGROUND = 128


def load_occlusion_pairs(labels, out_dir: Path, relation_path: Path | None):
    """(앞 영역, 뒤 영역) 쌍 목록과 그 출처를 돌려준다. 못 만들면 (None, 이유)."""
    import numpy as np

    from paper_theater.pixel.band import to_occlusion_pairs

    if relation_path is not None:
        edges = json.loads(relation_path.read_text(encoding="utf-8"))["edges"]
        return to_occlusion_pairs(edges), f"relation.json ({relation_path.as_posix()})"

    depth_path = next(
        (
            p / "depth.npz"
            for p in (out_dir, out_dir.parent)
            if (p / "depth.npz").exists()
        ),
        None,
    )
    if depth_path is None:
        return (
            None,
            "depth.npz 를 찾지 못했다. run_depth.py 를 먼저 돌리거나 --relation 을 줄 것",
        )
    depth = np.load(depth_path)["depth"]
    if depth.shape != labels.shape:
        return None, f"깊이맵 {depth.shape} 과 라벨맵 {labels.shape} 크기가 다르다"

    from paper_theater.graph.adjacency import boundary_by_key
    from paper_theater.pixel.relation import adjacent_edges

    edges = adjacent_edges(labels, depth, boundary_by_key(labels))
    return to_occlusion_pairs(edges), f"depth.npz 로 새로 정함 ({depth_path.name})"


def build_preview(layers: dict, band_area_px: dict[int, int]):
    """띠가 넓은 영역부터 몇 개를 회색 바탕에 얹어 가로로 붙인 그림. 없으면 None."""
    import numpy as np
    from PIL import Image, ImageDraw

    region_ids = sorted(band_area_px, key=lambda i: -band_area_px[i])[
        :NUM_PREVIEW_TILES
    ]
    region_ids = [i for i in region_ids if band_area_px[i] > 0]
    if not region_ids:
        return None
    tiles = []
    for region_id in region_ids:
        layer = layers[region_id].astype(np.float32)
        alpha = layer[..., 3:4] / 255.0
        shown = (layer[..., :3] * alpha + PREVIEW_BACKGROUND * (1 - alpha)).astype(
            np.uint8
        )
        tile = Image.fromarray(shown)
        ImageDraw.Draw(tile).text((8, 8), f"region {region_id}", fill=(255, 0, 0))
        tiles.append(np.asarray(tile))
    gap = np.full((tiles[0].shape[0], 8, 3), 255, np.uint8)
    row = [tiles[0]]
    for tile in tiles[1:]:
        row += [gap, tile]
    return Image.fromarray(np.hstack(row))


def main() -> int:
    """인자를 읽어 폴더마다 영역별 그림 층을 만들고 저장한다. 실패한 폴더가 있으면 1."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folders", nargs="+", help="data/out 아래 폴더 이름")
    ap.add_argument(
        "--labels-dir",
        default="tau_0.05",
        help="라벨맵이 있는 하위 폴더. '.' 이면 병합 전 라벨맵 (기본 tau_0.05)",
    )
    ap.add_argument(
        "--band-px", type=float, default=None, help="띠 폭 [px]. 기본은 최대 띠 폭"
    )
    ap.add_argument(
        "--context-px",
        type=float,
        default=None,
        help="띠 둘레로 더 넘길 폭 [px]. 기본은 최대 띠 폭",
    )
    ap.add_argument(
        "--relation", default=None, help="relation.json 경로. 폴더가 하나일 때만"
    )
    ap.add_argument(
        "--only", type=int, nargs="+", default=None, help="이 영역 id 만 채운다"
    )
    args = ap.parse_args()
    if args.relation and len(args.folders) != 1:
        ap.error("--relation 은 폴더를 하나만 줄 때 쓴다")

    import numpy as np
    from PIL import Image
    from run_fill_confidence import find_source_image

    from paper_theater.config import CFG
    from paper_theater.pixel.inpaint import (
        FillPlan,
        build_fill_plans,
        fill_region_band,
        load_lama_inpainter,
    )
    from paper_theater.pixel.segment import resize_long_side

    band_px = CFG.max_exposure_band_px if args.band_px is None else args.band_px
    context_px = (
        CFG.max_exposure_band_px if args.context_px is None else args.context_px
    )
    inpainter = None
    num_failed = 0
    for folder in args.folders:
        labels_dir = CFG.data_out_dir / folder / args.labels_dir
        labels_path = labels_dir / "labels.npy"
        if not labels_path.exists():
            print(f"[건너뜀] {folder}: 라벨맵이 없다 ({labels_path})")
            num_failed += 1
            continue
        source_path = find_source_image(labels_dir, CFG.data_raw_dir)
        if source_path is None:
            print(f"[건너뜀] {folder}: regions.json 에 적힌 원본 사진을 찾지 못했다")
            num_failed += 1
            continue

        labels = np.load(labels_path)
        image = resize_long_side(np.asarray(Image.open(source_path).convert("RGB")))
        if image.shape[:2] != labels.shape:
            print(
                f"[건너뜀] {folder}: 사진 {image.shape[:2]} 과 라벨맵 {labels.shape} 크기가 다르다"
            )
            num_failed += 1
            continue

        relation_path = Path(args.relation) if args.relation else None
        pairs, pairs_source = load_occlusion_pairs(labels, labels_dir, relation_path)
        if pairs is None:
            print(f"[건너뜀] {folder}: {pairs_source}")
            num_failed += 1
            continue

        plans = build_fill_plans(labels, pairs, band_px=band_px)
        region_ids = [int(i) for i in np.unique(labels)]
        if args.only is not None:
            unknown = sorted(set(args.only) - set(region_ids))
            if unknown:
                print(
                    f"[건너뜀] {folder}: --only 에 라벨맵에 없는 영역이 있다 {unknown}"
                )
                num_failed += 1
                continue
            region_ids = sorted(set(args.only))
        num_to_fill = sum(1 for i in region_ids if i in plans)
        print(
            f"{folder}: 영역 {len(region_ids)}개 중 채울 영역 {num_to_fill}개, "
            f"띠 {band_px:.1f}px, 방향 출처: {pairs_source}"
        )
        if inpainter is None and num_to_fill:
            inpainter = load_lama_inpainter()

        save_dir = labels_dir / "inpaint"
        save_dir.mkdir(exist_ok=True)
        empty = np.zeros(labels.shape, dtype=bool)
        layers: dict[int, np.ndarray] = {}
        band_area_px: dict[int, int] = {}
        regions_meta = {}
        started = time.time()
        for region_id in region_ids:
            plan = plans.get(region_id) or FillPlan(region_id, (), empty, empty)
            t0 = time.time()
            layer = fill_region_band(
                image, labels, plan, inpainter=inpainter, context_px=context_px
            )
            seconds = time.time() - t0
            Image.fromarray(layer).save(save_dir / f"layer_{region_id:03d}.png")
            layers[region_id] = layer
            band_area_px[region_id] = int(plan.band_mask.sum())
            regions_meta[str(region_id)] = {
                "front_ids": list(plan.front_ids),
                "band_area_px": band_area_px[region_id],
                "seconds": round(seconds, 2),
            }
            if plan.front_ids:
                print(
                    f"  영역 {region_id}: 앞 {list(plan.front_ids)}, "
                    f"띠 {band_area_px[region_id]}px, {seconds:.1f}s"
                )

        meta = {
            "photo": source_path.name,
            "labels": str(labels_path.relative_to(CFG.data_out_dir)),
            "contract": {
                "layer": "layer_<id>.png, RGBA uint8, 라벨맵과 같은 H×W",
                "alpha": "영역 자체와 띠에서 255, 나머지 0",
                "rgb": "영역 자체는 원본, 띠는 LaMa 가 채운 값",
            },
            "band_px": band_px,
            "context_px": context_px,
            "direction_source": pairs_source,
            "model": CFG.models.lama_model_id,
            "only": args.only,
            "total_seconds": round(time.time() - started, 1),
            "regions": regions_meta,
        }
        (save_dir / "inpaint.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        preview = build_preview(layers, band_area_px)
        if preview is not None:
            preview.save(save_dir / "inpaint_preview.png")
        print(
            f"  → {save_dir.relative_to(CFG.data_out_dir).as_posix()} ({meta['total_seconds']}s)"
        )
    return 1 if num_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

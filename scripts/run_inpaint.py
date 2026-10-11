#!/usr/bin/env python
"""영역별 그림 층 만들기 — 가려진 띠를 LaMa 로 채운다 (L4-2).

    python scripts/run_inpaint.py p021_indoor_cc0
    python scripts/run_inpaint.py p021_indoor_cc0 --band-px 30
    python scripts/run_inpaint.py p021_indoor_cc0 --gap-mm 3
    python scripts/run_inpaint.py p021_indoor_cc0 --pair-gap-json gstar.json
    python scripts/run_inpaint.py p021_indoor_cc0 --relation data/out/p021_indoor_cc0/relation.json
    python scripts/run_inpaint.py p021_indoor_cc0 --only 3 7 12

입력: ``data/out/<폴더>/<labels-dir>/labels.npy``, ``regions.json`` 의 ``source`` 에
      적힌 원본 사진, 그리고 어느 영역이 앞인지.
      ``--relation`` 을 주면 그 relation.json 의 간선을 쓴다. 안 주면 그 폴더(또는
      상위 폴더)의 ``depth.npz`` 로 인접 쌍의 방향을 새로 정한다 (pixel/relation.py).
산출: ``<labels-dir>/inpaint/`` 에

    layer_<id>.png       영역마다 RGBA. 영역 자체는 원본, 띠는 채운 값, 나머지는 투명.
                         <id> 는 영역 id 를 세 자리로 0 을 채운 것이다 (예: layer_007.png)
    inpaint.json         쓴 띠 폭, 둘레 폭, 영역별 앞 영역 · 띠 폭 · 띠 넓이 · 걸린 시간
    inpaint_preview.png  띠가 넓은 영역 몇 개. 왼쪽 원본, 오른쪽 층 (빨간 선이 채운 띠)

띠 폭은 넷 중 하나로 정한다. 아무것도 안 주면 g* (``CFG.placement.gstar_mm``, 7 mm) 에서
드러나는 폭(약 17.6 px)이다. 배치(geometry/place.py)가 제약을 거는 쌍은 시트 간격이 g* 를
넘지 않으므로 그보다 넓게 채울 일이 없다.

예외: 순환을 풀면서 지워진 간선(graph/acyclic.py)은 배치가 제약을 걸지 않는다. 그 쌍의
앞 영역이 여전히 앞 시트에 놓이고 간격이 g* 보다 넓으면 기본 폭으로는 모자란다. 배치 결과
(시트별 z)가 나오면 쌍마다 실제 간격 z[뒤] − z[앞] 을 ``--pair-gap-json`` 으로 줄 것.
그 어댑터는 따로 붙인다.

    --band-px 30              모든 쌍에 30 px
    --gap-mm 3                모든 쌍에 간격 3 mm 에서 드러나는 폭 (gap·tanθ/s)
    --pair-gap-json 파일      쌍마다 다른 간격 [mm]. {"앞>뒤": 간격} 꼴이고, 쌍별 간격
                              상한 g* 를 넘길 때 쓴다. 채울 쌍이 빠져 있으면 멈춘다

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

LAYER_NAME_FORMAT = "layer_{region_id:03d}.png"
NUM_PREVIEW_TILES = 6
PREVIEW_BACKGROUND = 128
PREVIEW_MARGIN_PX = 10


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


def build_preview(image, labels, layers: dict, band_area_px: dict[int, int]):
    """띠가 넓은 영역부터 몇 개를 세로로 쌓은 그림. 채운 영역이 없으면 None.

    영역마다 한 줄이고, 왼쪽이 원본, 오른쪽이 그 영역의 층이다. 층은 회색 바탕에
    얹고, 채운 띠의 테두리를 빨간 선으로 그린다. 둘 다 층이 차지한 범위로 자른다.
    """
    import numpy as np
    from PIL import Image, ImageDraw

    region_ids = sorted(band_area_px, key=lambda i: -band_area_px[i])[
        :NUM_PREVIEW_TILES
    ]
    region_ids = [i for i in region_ids if band_area_px[i] > 0]
    if not region_ids:
        return None
    rows = []
    for region_id in region_ids:
        layer = layers[region_id]
        opaque = layer[..., 3] > 0
        band = opaque & (labels != region_id)
        row_idx = np.flatnonzero(opaque.any(axis=1))
        col_idx = np.flatnonzero(opaque.any(axis=0))
        box = (
            slice(
                max(int(row_idx[0]) - PREVIEW_MARGIN_PX, 0),
                int(row_idx[-1]) + 1 + PREVIEW_MARGIN_PX,
            ),
            slice(
                max(int(col_idx[0]) - PREVIEW_MARGIN_PX, 0),
                int(col_idx[-1]) + 1 + PREVIEW_MARGIN_PX,
            ),
        )
        shown = np.where(opaque[..., None], layer[..., :3], PREVIEW_BACKGROUND).astype(
            np.uint8
        )
        inner = band.copy()
        inner[1:, :] &= band[:-1, :]
        inner[:-1, :] &= band[1:, :]
        inner[:, 1:] &= band[:, :-1]
        inner[:, :-1] &= band[:, 1:]
        shown[band & ~inner] = (255, 0, 0)
        gap = np.full((shown[box].shape[0], 8, 3), 255, np.uint8)
        tile = Image.fromarray(np.hstack([image[box], gap, shown[box]]))
        ImageDraw.Draw(tile).text((8, 8), f"region {region_id}", fill=(255, 0, 0))
        rows.append(np.asarray(tile))
    width = max(row.shape[1] for row in rows)
    padded = []
    for row in rows:
        canvas = np.full((row.shape[0] + 8, width, 3), 255, np.uint8)
        canvas[: row.shape[0], : row.shape[1]] = row
        padded.append(canvas)
    return Image.fromarray(np.vstack(padded))


def load_band_spec(args):
    """명령줄 인자에서 띠 폭을 정한다. (build_fill_plans 에 넘길 값, 설명 문자열)."""
    from paper_theater.config import CFG
    from paper_theater.pixel.band import compute_band_width_px

    if args.band_px is not None:
        return args.band_px, f"{args.band_px:.1f}px"
    if args.gap_mm is not None:
        width_px = compute_band_width_px(args.gap_mm)
        return width_px, f"{width_px:.1f}px (간격 {args.gap_mm:g}mm)"
    if args.pair_gap_json is not None:
        gaps_mm = json.loads(Path(args.pair_gap_json).read_text(encoding="utf-8"))
        widths_px = {}
        for key, gap_mm in gaps_mm.items():
            front_id, back_id = (int(part) for part in key.split(">"))
            widths_px[(front_id, back_id)] = compute_band_width_px(float(gap_mm))
        return (
            widths_px,
            f"쌍별 간격 {len(widths_px)}쌍 ({Path(args.pair_gap_json).name})",
        )
    gstar_mm = CFG.placement.gstar_mm
    width_px = compute_band_width_px(gstar_mm)
    return width_px, f"{width_px:.1f}px (g* {gstar_mm:g}mm)"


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
    band_group = ap.add_mutually_exclusive_group()
    band_group.add_argument(
        "--band-px", type=float, default=None, help="띠 폭 [px]. 기본은 g* 에서 드러나는 폭"
    )
    band_group.add_argument(
        "--gap-mm",
        type=float,
        default=None,
        help="이 간격 [mm] 에서 드러나는 폭을 쓴다",
    )
    band_group.add_argument(
        "--pair-gap-json",
        default=None,
        help='쌍별 간격 [mm] JSON, {"앞>뒤": 간격}. 폴더가 하나일 때만',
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
    if args.pair_gap_json and len(args.folders) != 1:
        ap.error("--pair-gap-json 은 폴더를 하나만 줄 때 쓴다")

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

    band_px, band_label = load_band_spec(args)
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

        try:
            plans = build_fill_plans(labels, pairs, band_px=band_px)
        except ValueError as exc:
            print(f"[건너뜀] {folder}: {exc}")
            num_failed += 1
            continue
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
            f"띠 {band_label}, 방향 출처: {pairs_source}"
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
            layer_name = LAYER_NAME_FORMAT.format(region_id=region_id)
            Image.fromarray(layer).save(save_dir / layer_name)
            layers[region_id] = layer
            band_area_px[region_id] = int(plan.band_mask.sum())
            regions_meta[str(region_id)] = {
                "layer": layer_name,
                "front_ids": list(plan.front_ids),
                "front_band_px": [round(w, 2) for w in plan.front_band_px],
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
                "layer": "layer_<id>.png, <id> 는 영역 id 를 세 자리로 0 채움 "
                "(예: layer_007.png). RGBA uint8, 라벨맵과 같은 H×W",
                "layer_name_format": LAYER_NAME_FORMAT,
                "alpha": "영역 자체와 띠에서 255, 나머지 0",
                "rgb": "영역 자체는 원본, 띠는 LaMa 가 채운 값",
            },
            "band": band_label,
            "band_px": band_px if isinstance(band_px, float) else None,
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
        preview = build_preview(image, labels, layers, band_area_px)
        if preview is not None:
            preview.save(save_dir / "inpaint_preview.png")
        print(
            f"  → {save_dir.relative_to(CFG.data_out_dir).as_posix()} ({meta['total_seconds']}s)"
        )
    return 1 if num_failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

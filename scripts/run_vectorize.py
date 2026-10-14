#!/usr/bin/env python
"""시트 배정 → 시트별 절단 SVG, 탭 · 슬롯 없음 (J5-1).

    python scripts/run_vectorize.py                       # data/out/assign 에 있는 장 전부
    python scripts/run_vectorize.py p054_portrait_cc0     # 그 장만
    python scripts/run_vectorize.py p054_portrait_cc0 --exact   # 정수계획 배정으로
    python scripts/run_vectorize.py p054_portrait_cc0 --no-matte

입력
    배정: ``data/out/assign/<id>/assignment.json`` (``--exact`` 면 ``assignment_exact.json``).
          없으면 먼저 ``python scripts/run_assign.py <id>`` 를 돌린다. 라벨맵은 v1 fixture 것이다
          (``io.assign_out.load_assign``).
    사진: ``data/raw/<id>.jpg`` 를 장변 1024 px 로 줄인다 (``segment.resize_long_side``).
          라벨맵과 크기가 다르면 멈춘다.

산출: ``data/out/svg/<id>/`` (커밋하지 않는다)

    sheet_00.svg …   시트별 절단 SVG (mm, 시트 0 이 맨 앞)
    drawing.json     쓴 상수, 시트별 IoU · 떨어진 조각 (연결 기준 J1-12) · 넓이, 매팅 요약,
                     완료 기준 통과 여부

완료 기준 (``CFG.drawing.vector_iou_min``): 시트마다 IoU ≥ 0.99 이고 경계에서 1 px 넘게 어긋난
화소가 없다. 하나라도 못 넘으면 종료 코드 1.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.geometry.drawing import build_sheet_drawings, print_dpi
from paper_theater.io.assign_out import ASSIGN_OUT_DIR, load_assign

OUT_DIR = CFG.data_out_dir / "svg"


def load_photo(image_id: str, shape: tuple[int, int]) -> np.ndarray:
    """``data/raw/<id>`` 사진을 작업 해상도 RGB uint8 로. 라벨맵과 크기가 다르면 ValueError."""
    from PIL import Image

    from paper_theater.pixel.segment import resize_long_side

    for ext in (".jpg", ".jpeg", ".png"):
        path = CFG.data_raw_dir / f"{image_id}{ext}"
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"{CFG.data_raw_dir} 에 {image_id} 사진이 없다")
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    img = resize_long_side(rgb)
    if img.shape[:2] != tuple(shape):
        raise ValueError(f"{image_id}: 사진 {img.shape[:2]} ≠ 라벨맵 {tuple(shape)}")
    return img


def run_image(image_id: str, args) -> dict:
    fx = load_assign(image_id, exact=args.exact)
    image = None if args.no_matte else load_photo(image_id, fx.labels.shape)
    t0 = time.perf_counter()
    out = build_sheet_drawings(
        image,
        fx.labels,
        fx.sheet,
        matte=not args.no_matte,
        band=args.band,
        alphamax=args.alphamax,
        title=image_id,
    )
    seconds = time.perf_counter() - t0

    d = OUT_DIR / image_id
    d.mkdir(parents=True, exist_ok=True)
    for old in d.glob("sheet_*.svg"):
        old.unlink()
    iou_min = CFG.drawing.vector_iou_min
    sheets = []
    for s in out.sheets:
        name = f"sheet_{s.sheet:02d}.svg"
        (d / name).write_text(s.svg, encoding="utf-8", newline="\n")
        sheets.append(
            {
                "sheet": s.sheet,
                "file": name,
                "iou": round(s.iou, 6),
                "off_boundary_px": s.off_boundary_px,
                "pass": s.iou >= iou_min and s.off_boundary_px == 0,
                "n_floating": s.n_floating,
                "floating": [list(c) for c in s.floating],
                "n_rings": s.n_rings,
                "area_mm2": round(s.area_mm2, 3),
            }
        )
    statuses = list(out.matting.values())
    doc = {
        "work_item": "J5-1",
        "imageId": image_id,
        "assignment": {"method": fx.method, "scope": fx.scope, "exact": args.exact},
        "width_mm": round(out.width_mm, 3),
        "height_mm": round(out.height_mm, 3),
        "mm_per_px": out.mm_per_px,
        "print_dpi": round(print_dpi(out.mm_per_px), 3),
        "config": {
            "matte": not args.no_matte,
            "trimap_band_px": CFG.drawing.trimap_band_px if args.band is None else args.band,
            "potrace_backend": CFG.models.potrace_backend,
            "potrace_turdsize": CFG.potrace_turdsize,
            "potrace_alphamax": (
                CFG.drawing.potrace_alphamax if args.alphamax is None else args.alphamax
            ),
            "flatten_tol_px": CFG.drawing.flatten_tol_px,
            "kerf_offset_mm": CFG.placement.kerf_offset_mm,
            "w_f_mm": CFG.output.w_f_mm,
            "vector_iou_min": iou_min,
        },
        "matting": {
            "n_regions": len(statuses),
            "n_matted": statuses.count("matted"),
            "reverted": list(out.matting_reverted),
            "changed_px": int(np.count_nonzero(out.labels != fx.labels)),
        },
        "seconds": round(seconds, 2),
        "pass": all(s["pass"] for s in sheets),
        "sheets": sheets,
    }
    (d / "drawing.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return doc


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ids", nargs="*", help="사진 id. 비우면 data/out/assign 에 있는 장 전부")
    p.add_argument("--exact", action="store_true", help="정수계획 배정 (assignment_exact.json)")
    p.add_argument("--no-matte", action="store_true", help="매팅하지 않고 라벨맵 그대로")
    p.add_argument("--band", type=int, default=None, help="trimap 미정 띠 반폭 [px]")
    p.add_argument("--alphamax", type=float, default=None, help="potrace alphamax")
    args = p.parse_args()

    ids = args.ids or sorted(x.name for x in ASSIGN_OUT_DIR.iterdir() if x.is_dir())
    if not ids:
        raise SystemExit(f"{ASSIGN_OUT_DIR} 에 배정이 없다. 먼저 scripts/run_assign.py 를 돌린다")
    ok = True
    for image_id in ids:
        doc = run_image(image_id, args)
        ok &= doc["pass"]
        worst = min(s["iou"] for s in doc["sheets"])
        floating = [s["n_floating"] for s in doc["sheets"]]
        print(
            f"{image_id}: 시트 {len(doc['sheets'])} · 최소 IoU {worst:.4f} · "
            f"떨어진 조각 {floating} · {'통과' if doc['pass'] else '실패'} · "
            f"{doc['seconds']:.1f}s",
            flush=True,
        )
    print(f"→ {OUT_DIR.relative_to(ROOT).as_posix()}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())

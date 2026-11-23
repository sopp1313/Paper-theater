#!/usr/bin/env python
"""예측 대 실물 비교 — 촬영 사진의 노출 띠 (검정) 를 예측과 겹친다.

    python scripts/r4/pvr_compare.py p035_object_cc0 --photo data/raw/r4_pvr/p035_t20.jpg

입력: ``pvr_prepare.py`` 산출 폴더 (``data/out/r4/pvr/<id>/``), 그 θ · 거리에서 찍은 사진.
사진은 맨 앞 시트 여백의 마커 4개가 모두 보여야 한다.

할 일: 마커로 맨 앞 평면에 편다 → 검정 띠를 찾는다 (``measure.parallax.detect_band``) → 작업 격자로 줄인다 →
예측 (``predict_view``) 과 비교한다 (``compare_bands``: IoU, 정밀도 · 재현율, 쌍별 행 단위 띠 폭 오차).

산출 (같은 폴더): ``compare_<사진 이름>.json``, ``overlay_<사진 이름>.png`` (초록 = 예측만, 자홍 = 측정만,
흰색 = 겹침, 나머지는 펴진 사진).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.measure.aruco import read_gray, rectify
from paper_theater.measure.parallax import (
    Canvas,
    compare_bands,
    detect_band,
    predict_view,
    sheet_materials,
)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image_id")
    ap.add_argument("--photo", type=Path, required=True)
    ap.add_argument("--dir", type=Path, default=None, help="기본 data/out/r4/pvr/<id>")
    ap.add_argument(
        "--theta", type=float, default=None, help="기본은 prepare.json 의 θ"
    )
    ap.add_argument(
        "--distance", type=float, default=None, help="기본은 prepare.json 의 거리"
    )
    args = ap.parse_args()

    from PIL import Image

    d = args.dir or CFG.data_out_dir / "r4" / "pvr" / args.image_id
    prep = json.loads((d / "prepare.json").read_text(encoding="utf-8"))
    cv = prep["canvas"]
    canvas = Canvas(
        tuple(cv["shape"]),
        float(cv["mm_per_px"]),
        int(cv["margin_px"]),
        float(cv["marker_size_mm"]),
        tuple(cv["marker_ids"]),
    )
    labels = np.load(d / "labels.npy")
    sheet = {int(k): int(v) for k, v in prep["assignment"].items()}
    z_slot = {int(s["sheet"]): float(s["slot_z_mm"]) for s in prep["slots"]}
    theta = prep["theta_deg"] if args.theta is None else args.theta
    dist = prep["distance_mm"] if args.distance is None else args.distance
    up = int(prep["up"])
    # prepare.json 에 없으면 (지지대를 넣기 전 산출) 지지대 없이 인쇄된 것이다
    support_px = float(prep.get("support_px", 0.0))

    mat = sheet_materials(labels, sheet, z_slot, canvas, support_px=support_px)
    ppm = up / canvas.mm_per_px
    try:
        rect = rectify(read_gray(args.photo), canvas.markers(), canvas.size_mm, ppm)
    except ValueError as e:
        raise SystemExit(f"{args.photo}: {e}")
    H, W = canvas.size_px
    band = detect_band(rect.image, ppm)[: H * up, : W * up]
    band = band.reshape(H, up, W, up).mean(axis=(1, 3)) > 0.5
    view = predict_view(mat, z_slot, theta, dist)
    cmp = compare_bands(view, band, mat)

    small = (
        rect.image[: H * up, : W * up]
        .reshape(H, up, W, up)
        .mean(axis=(1, 3))
        .astype(np.uint8)
    )
    rgb = np.stack([small] * 3, axis=-1)
    m = canvas.margin_px
    pic = np.zeros(band.shape, bool)
    pic[m:-m, m:-m] = True  # 여백 (마커) 은 비교에서 빠진다
    rgb[pic & view.band & ~band] = (0, 200, 0)
    rgb[pic & band & ~view.band] = (220, 0, 220)
    rgb[pic & band & view.band] = (255, 255, 255)
    stem = args.photo.stem
    Image.fromarray(rgb).save(d / f"overlay_{stem}.png")
    doc = {
        "imageId": args.image_id,
        "photo": str(args.photo),
        "theta_deg": theta,
        "distance_mm": dist,
        "reproj_mm": rect.reproj_mm,
        **cmp.to_doc(),
    }
    (d / f"compare_{stem}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(
        f"마커 재투영 {rect.reproj_mm:.3f} mm · IoU {cmp.iou:.3f} · 정밀도 {cmp.precision:.3f} · 재현율 {cmp.recall:.3f}"
    )
    print(f"넓이: 예측 {cmp.predicted_mm2:.1f} · 측정 {cmp.measured_mm2:.1f} mm²")
    for p in cmp.pairs:
        print(
            f"  쌍 {p['front']}→{p['back']} (시트 {p['sheet']}, {p['n_rows']}행): 예측 {p['pred_width_mm']:.3f} · "
            f"측정 {p['meas_width_mm']:.3f} mm (오차 {p['error_mm']:+.3f})"
        )
    print(f"→ {d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python
"""예측 대 실물 준비 — 배치 결과 한 장을 측정용 시트로 인쇄하고, 비껴본 노출 띠를 예측한다.

    python scripts/r4/pvr_prepare.py p035_object_cc0
    python scripts/r4/pvr_prepare.py p035_object_cc0 --z-json data/out/r4/pair_z/p035_object_cc0.json --theta 20

입력: ``data/out/pipeline/<id>/`` 의 labels_drawing.npy · assignment.json · z.json (``run_pipeline.py``).
labels_drawing.npy 는 도면 · 인쇄 단계가 쓴 (매팅한) 라벨맵이다. 매팅 전 labels.npy 는 경계가 조금 달라
띠가 0.2 mm 정도인 쌍은 어긋나므로 쓰지 않는다 (이 파일이 없던 때의 관통 결과는 다시 돌릴 것).
``--z-json`` 을 주면 그 z 를 쓴다 — 쌍별 배치 (이슈 C) 결과를 넣는 자리다.

할 일
    1. z 를 상자 슬롯 (기본 2 mm 간격) 으로 반올림한다 (``measure.parallax.slot_z``). 띠 폭과 예측은
       **반올림된 z** 로 다시 계산한다 — 실물이 놓이는 자리가 그것이라서다.
    2. 시트마다 측정용 인쇄 그림: 영역은 옅은 단색, 노출 띠는 검정, 지지대 · 프레임은 아주 옅은 회색,
       맨 앞 시트 여백에 마커 (``measure.parallax.measure_prints``). 회색 선이 자를 자리다. 지지대는
       인쇄 · 도면과 같은 폭 (``--support-px``, 기본 ``CFG.w_min_px``) 이라 떠 있는 조각도 붙어 있다.
    3. θ · 카메라 거리에서 맨 앞 평면에 보일 노출 띠를 예측한다 (``measure.parallax.predict_view``).

산출 (``data/out/r4/pvr/<id>/``): sheet_NN.{png,pdf} (실제 크기), predicted_band.npy, predicted_view.png,
labels.npy · prepare.json (``pvr_compare.py`` 가 읽는다). 조립표는 prepare.json 의 ``slots`` 와 화면 출력.

사진 고르기: 이슈 A 의 계획은 「쌍별 배치와 균등 배치의 worst_exposure 차이가 큰 사진」 이다. 쌍별 배치
(이슈 C) 가 아직 없어서 지금은 사진 id 를 직접 준다.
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
from paper_theater.measure.geom_specimen import save_print
from paper_theater.measure.parallax import (
    Canvas,
    measure_prints,
    predict_view,
    sheet_materials,
    slot_z,
)


def view_rgb(view) -> np.ndarray:
    """보이는 시트를 회색 단계로, 노출 띠를 빨강으로."""
    k = view.sheet
    n = max(int(k.max()) + 1, 1)
    g = np.where(k >= 0, 230 - (k * 120) // max(n - 1, 1), 40).astype(np.uint8)
    rgb = np.stack([g, g, g], axis=-1)
    rgb[view.band] = (220, 30, 30)
    return rgb


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("image_id")
    ap.add_argument("--pipeline-dir", type=Path, default=CFG.data_out_dir / "pipeline")
    ap.add_argument(
        "--z-json",
        type=Path,
        default=None,
        help="시트 → z [mm]. 기본은 관통 결과의 z.json",
    )
    ap.add_argument(
        "--theta", type=float, default=CFG.viewing.theta_deg, help="촬영 각 [°]"
    )
    ap.add_argument(
        "--distance",
        type=float,
        default=400.0,
        help="카메라 거리 [mm] (docs/r4-rig.md)",
    )
    ap.add_argument("--pitch", type=float, default=2.0, help="상자 슬롯 간격 [mm]")
    ap.add_argument("--margin", type=float, default=20.0, help="마커 여백 [mm]")
    ap.add_argument(
        "--support-px",
        type=float,
        default=None,
        help="지지대 폭 [px]. 기본 CFG.w_min_px (인쇄 · 도면과 같게), 0 이면 없음",
    )
    ap.add_argument(
        "--up", type=int, default=3, help="인쇄 해상도 배수 (작업 해상도 × up)"
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    from PIL import Image

    src = args.pipeline_dir / args.image_id
    for name in ("labels_drawing.npy", "assignment.json", "z.json"):
        if not (src / name).exists():
            raise SystemExit(
                f"입력이 없다: {src / name} — run_pipeline.py 를 (다시) 돌릴 것"
                " (labels_drawing.npy 는 drawings 단계가 쓴다, --reuse 로 분할 · 깊이는 다시 쓴다)"
            )
    labels = np.load(src / "labels_drawing.npy")
    sheet = {
        int(k): int(v)
        for k, v in json.loads(
            (src / "assignment.json").read_text(encoding="utf-8")
        ).items()
    }
    z_path = args.z_json or src / "z.json"
    z_mm = {
        int(k): float(v)
        for k, v in json.loads(z_path.read_text(encoding="utf-8")).items()
    }

    slots = slot_z(z_mm, args.pitch)
    z_slot = {k: zs for k, (_n, zs) in slots.items()}
    canvas = Canvas.for_labels(labels.shape, CFG.s_mm_per_px, args.margin)
    support_px = CFG.w_min_px if args.support_px is None else args.support_px
    mat = sheet_materials(labels, sheet, z_slot, canvas, support_px=support_px)
    out = args.out or CFG.data_out_dir / "r4" / "pvr" / args.image_id
    out.mkdir(parents=True, exist_ok=True)

    ppm = args.up / canvas.mm_per_px
    written = []
    for k, img in measure_prints(mat, up=args.up).items():
        written += save_print(img, out / f"sheet_{k:02d}", ppm)
    view = predict_view(mat, z_slot, args.theta, args.distance)
    np.save(out / "predicted_band.npy", view.band)
    Image.fromarray(view_rgb(view)).save(out / "predicted_view.png")
    np.save(out / "labels.npy", labels)

    doc = {
        "imageId": args.image_id,
        "labelsSource": str(src / "labels_drawing.npy"),
        "zSource": str(z_path),
        "theta_deg": args.theta,
        "distance_mm": args.distance,
        "pitch_mm": args.pitch,
        "up": args.up,
        "support_px": support_px,
        "canvas": {
            "shape": list(canvas.shape),
            "mm_per_px": canvas.mm_per_px,
            "margin_px": canvas.margin_px,
            "size_mm": [round(v, 3) for v in canvas.size_mm],
            "marker_ids": list(canvas.marker_ids),
            "marker_size_mm": canvas.marker_size_mm,
        },
        "assignment": {str(k): v for k, v in sorted(sheet.items())},
        "slots": [
            {
                "sheet": k,
                "z_mm": round(z_mm[k], 4),
                "slot": n,
                "slot_z_mm": zs,
                "rounding_mm": round(zs - (z_mm[k] - min(z_mm.values())), 4),
            }
            for k, (n, zs) in sorted(slots.items())
        ],
        "predicted_band_mm2": float(view.band.sum()) * canvas.mm_per_px**2,
    }
    (out / "prepare.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    print(
        f"캔버스 {canvas.size_mm[0]:.1f} × {canvas.size_mm[1]:.1f} mm (그림 + 여백 {canvas.margin_mm:.1f} mm), 인쇄 {ppm * 25.4:.0f} dpi"
    )
    print("조립표 (슬롯 0 = 맨 앞):")
    for s in doc["slots"]:
        print(
            f"  시트 {s['sheet']}: z {s['z_mm']:.2f} mm → 슬롯 {s['slot']} ({s['slot_z_mm']:g} mm, 반올림 {s['rounding_mm']:+.2f})"
        )
    print(
        f"θ = {args.theta:g}°, 거리 {args.distance:g} mm 에서 예측 노출 띠 {doc['predicted_band_mm2']:.1f} mm²"
    )
    print(f"{len(written)} 인쇄 파일 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

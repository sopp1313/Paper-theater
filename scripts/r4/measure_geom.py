#!/usr/bin/env python
"""E4 기하 검증 사진에서 노출 띠 폭을 잰다.

    python scripts/r4/measure_geom.py
    python scripts/r4/measure_geom.py --photos data/raw/r4_geom --plan data/out/r4/geom_plan.csv

사진마다 뒤 시트 마커로 mm 평면에 편 다음 (``measure.aruco.rectify``), 앞 시트 가장자리를 찾아 띠 폭을
잰다 (``measure.band_edge.measure_band``). 계획표에 있는데 사진이 없으면 ``missing``, 마커를 못 찾으면
``no_markers`` 로 적고 멈추지 않는다 — 사전등록 E4 「6. 제외 기준」 대로 다시 찍을 목록이다.

입력: ``data/raw/r4_geom/geom_gXX_tYY_rZ.jpg`` (계획표 ``filename``), ``geom_plan.csv``,
``data/out/r4/specimen/layout.json`` (없으면 기본 치수)
산출: ``data/out/r4/geom_measure.csv``, 확인 이미지 ``data/out/r4/geom_check/<사진 이름>.png``
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.measure.aruco import read_gray, rectify
from paper_theater.measure.band_edge import draw_check, measure_band
from paper_theater.measure.geom_specimen import GeomLayout

R4 = CFG.data_out_dir / "r4"
FIELDS = [
    "filename",
    "g_mm",
    "theta_deg",
    "rep",
    "placement",
    "predicted_mm",
    "measured_mm",
    "x_occ_mm",
    "row_iqr_mm",
    "n_rows",
    "reproj_mm",
    "status",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--photos", type=Path, default=CFG.data_raw_dir / "r4_geom")
    ap.add_argument("--plan", type=Path, default=R4 / "geom_plan.csv")
    ap.add_argument("--layout", type=Path, default=R4 / "specimen" / "layout.json")
    ap.add_argument("--out", type=Path, default=R4 / "geom_measure.csv")
    ap.add_argument("--check-dir", type=Path, default=R4 / "geom_check")
    ap.add_argument("--ppm", type=float, default=10.0, help="펴는 해상도 [px/mm]")
    args = ap.parse_args()

    from PIL import Image

    layout = (
        GeomLayout.from_doc(json.loads(args.layout.read_text(encoding="utf-8")))
        if args.layout.exists()
        else GeomLayout()
    )
    with args.plan.open(encoding="utf-8") as f:
        plan = list(csv.DictReader(f))
    args.check_dir.mkdir(parents=True, exist_ok=True)

    out = []
    for row in plan:
        rec = {k: "" for k in FIELDS}
        rec.update(
            filename=row["filename"],
            g_mm=row["g_mm"],
            theta_deg=row["theta_deg"],
            rep=row["rep"],
            placement=row.get("placement", ""),
            predicted_mm=row["predicted_band_mm"],
        )
        path = args.photos / row["filename"]
        if not path.exists():
            rec["status"] = "missing"
            out.append(rec)
            continue
        try:
            rect = rectify(
                read_gray(path), layout.back_markers(), layout.paper_mm, args.ppm
            )
        except ValueError as e:
            rec["status"] = "no_markers"
            print(f"{row['filename']}: {e}")
            out.append(rec)
            continue
        m = measure_band(rect, layout)
        rec.update(
            measured_mm=f"{m.measured_mm:.4f}",
            x_occ_mm=f"{m.x_occ_mm:.4f}",
            row_iqr_mm=f"{m.row_iqr_mm:.4f}",
            n_rows=m.n_rows,
            reproj_mm=f"{rect.reproj_mm:.4f}",
            status=m.status,
        )
        Image.fromarray(draw_check(rect, m, layout)).save(
            args.check_dir / (Path(row["filename"]).stem + ".png")
        )
        print(
            f"{row['filename']}: 예측 {float(row['predicted_band_mm']):.3f} · 실측 {m.measured_mm:.3f} mm ({m.status})"
        )
        out.append(rec)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(out)
    by = {}
    for r in out:
        by[r["status"]] = by.get(r["status"], 0) + 1
    print(
        f"{len(out)}행 → {args.out}  "
        + " · ".join(f"{k} {v}" for k, v in sorted(by.items()))
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

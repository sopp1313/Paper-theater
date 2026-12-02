#!/usr/bin/env python
"""E4 축소 예비 측정 — 사진마다 카메라 위치를 구해 원근 예측을 내고 실측과 회귀한다.

    python scripts/r4/measure_geom.py --photos data/raw/r4_geom_pilot --plan data/out/r4/geom_plan_pilot.csv \\
        --out data/out/r4/geom_measure_pilot.csv --check-dir data/out/r4/geom_check_pilot
    python scripts/r4/pilot_geom.py

사전등록 E4 변경 기록 (2026-12-01). 72장 장치 대신 카드 받침 · 손으로 든 휴대폰으로 찍었고, θ 를 정해 두지
않았다. 그래서 계획표의 ``theta_deg`` · ``predicted_band_mm`` 은 쓰지 않고, 사진마다 뒤 시트 마커로 카메라
위치를 구해 (``measure.camera_pose``) 측정 가장자리에서 보이는 띠 폭을 원근 그대로 계산한다.

회귀 · 판정은 ``measure.geom_fit.fit_geom`` (사전등록 E4 「5」) 그대로이고, 정면 · 기울임이 같은 받침
상태의 쌍이 아니라 군집을 주지 않는다 (점별 OLS 구간).

입력: ``geom_measure_pilot.csv`` (``measure_geom.py``), 사진 (``--photos``), ``specimen/layout.json``
산출: ``data/out/r4/geom_result_pilot.json`` (사진별 카메라 위치 · 예측 · 실측, 회귀 · 판정)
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
from paper_theater.measure import geom_fit
from paper_theater.measure.aruco import detect_corners, plane_homography, read_gray
from paper_theater.measure.camera_pose import camera_pose, perspective_band_mm
from paper_theater.measure.geom_fit import fit_geom
from paper_theater.measure.geom_specimen import GeomLayout

R4 = CFG.data_out_dir / "r4"
FOCAL_PX = 3100.0
"""휴대폰 초점거리 [px] (4032 × 3024 사진). 기울임 사진 호모그래피에서 추정한 값이 약 3000 ~ 3800 px."""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--measure", type=Path, default=R4 / "geom_measure_pilot.csv")
    ap.add_argument("--photos", type=Path, default=CFG.data_raw_dir / "r4_geom_pilot")
    ap.add_argument("--layout", type=Path, default=R4 / "specimen" / "layout.json")
    ap.add_argument("--focal-px", type=float, default=FOCAL_PX)
    ap.add_argument("--out", type=Path, default=R4 / "geom_result_pilot.json")
    args = ap.parse_args()

    layout = (
        GeomLayout.from_doc(json.loads(args.layout.read_text(encoding="utf-8")))
        if args.layout.exists()
        else GeomLayout()
    )
    edge_x = layout.window_x_mm
    with args.measure.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["status"] == "ok"]

    points = []
    for r in rows:
        img = read_gray(args.photos / r["filename"])
        H, _, _ = plane_homography(detect_corners(img), layout.back_markers())
        pose = camera_pose(H, img.shape, args.focal_px)
        g = float(r["g_mm"])
        points.append(
            {
                "filename": r["filename"],
                "g_mm": g,
                "camera_mm": [pose.x_mm, pose.y_mm, pose.z_mm],
                "theta_deg": pose.theta_deg(edge_x),
                "predicted_mm": perspective_band_mm(g, pose, edge_x),
                "measured_mm": float(r["measured_mm"]),
            }
        )

    fit = fit_geom(
        [p["predicted_mm"] for p in points],
        [p["measured_mm"] for p in points],
        [p["theta_deg"] for p in points],
        slope_eps=geom_fit.SLOPE_EPS,
        intercept_eps=geom_fit.INTERCEPT_EPS,
    )
    doc = {"focal_px": args.focal_px, "points": points, "fit": fit.to_doc()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")

    for p in points:
        print(
            f"{p['filename']}: g {p['g_mm']:.0f} mm · θ {p['theta_deg']:.1f}° · "
            f"예측 {p['predicted_mm']:.2f} · 실측 {p['measured_mm']:.2f} mm"
        )
    print(
        f"{fit.n}장: 기울기 {fit.slope:.2f} [{fit.slope_ci[0]:.2f}, {fit.slope_ci[1]:.2f}] · "
        f"절편 {fit.intercept:.2f} [{fit.intercept_ci[0]:.2f}, {fit.intercept_ci[1]:.2f}] mm · "
        f"{fit.verdict} → {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

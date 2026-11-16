#!/usr/bin/env python
"""E4 판정 — 실측 대 예측 회귀 (``measured ~ a + b·predicted``) 와 사전등록 판정 규칙.

    python scripts/r4/analyze_geom.py
    python scripts/r4/analyze_geom.py --allow-incomplete   # 72장이 다 안 모였어도 (사후 분석 표시)

입력: ``data/out/r4/geom_measure.csv`` (``measure_geom.py``), 있으면 ``data/out/r4/geom_manual.csv``
산출: ``data/out/r4/geom_result.json`` (회귀 · 판정 · 제외 목록 · 손으로 잰 사진 · 산점도 점)

제외 규칙 (사전등록 E4 「6. 제외 기준」)
    - ``missing`` · ``no_markers``: 다시 찍을 사진. 빠진 채로는 판정하지 않는다 (``--allow-incomplete`` 면 사후 분석).
    - ``low_contrast`` · ``no_edge`` (마커는 찾았는데 띠 측정 실패): 빼지 않는다. 확인 이미지
      (``geom_check/``) 를 보고 손으로 잰 값을 ``geom_manual.csv`` (열: ``filename,measured_mm``) 에 적으면
      그 값을 쓰고 ``manual`` 로 센다. 값이 없으면 판정하지 않는다.

판정 규칙은 ``measure.geom_fit.geom_verdict`` = 사전등록 E4 「5. 판정 규칙」. 결과 칸은 이 파일 숫자를 보고
사람이 채운다 (기준 커밋과 다른 커밋).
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
from paper_theater.measure.geom_fit import fit_geom

R4 = CFG.data_out_dir / "r4"
EXPECTED = 72


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--measure", type=Path, default=R4 / "geom_measure.csv")
    ap.add_argument("--manual", type=Path, default=R4 / "geom_manual.csv")
    ap.add_argument("--out", type=Path, default=R4 / "geom_result.json")
    ap.add_argument("--allow-incomplete", action="store_true")
    args = ap.parse_args()

    with args.measure.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    manual: dict[str, float] = {}
    if args.manual.exists():
        with args.manual.open(encoding="utf-8") as f:
            manual = {
                r["filename"]: float(r["measured_mm"])
                for r in csv.DictReader(f)
                if r["measured_mm"].strip()
            }
    for r in rows:
        if r["status"] in ("low_contrast", "no_edge") and r["filename"] in manual:
            r["measured_mm"] = str(manual[r["filename"]])
            r["status"] = "manual"
    ok = [r for r in rows if r["status"] in ("ok", "manual")]
    excluded = [
        {"filename": r["filename"], "status": r["status"]}
        for r in rows
        if r["status"] not in ("ok", "manual")
    ]
    n_manual = sum(r["status"] == "manual" for r in rows)
    complete = len(ok) == EXPECTED
    if not complete and not args.allow_incomplete:
        print(
            f"유효 {len(ok)}/{EXPECTED}장 (손으로 잰 사진 {n_manual}). 남은 것 (사전등록 E4 6):"
        )
        for e in excluded:
            todo = (
                "다시 찍기"
                if e["status"] in ("missing", "no_markers")
                else "geom_manual.csv 에 손으로 잰 값"
            )
            print(f"  {e['filename']}: {e['status']} → {todo}")
        print("그래도 돌리려면 --allow-incomplete (결과는 사후 분석으로 표시된다)")
        return 1

    fit = fit_geom(
        [float(r["predicted_mm"]) for r in ok],
        [float(r["measured_mm"]) for r in ok],
        [float(r["theta_deg"]) for r in ok],
    )
    doc = {
        "experiment": "E4",
        "complete": complete,
        "post_hoc": not complete,
        "n_expected": EXPECTED,
        **fit.to_doc(),
        "excluded": excluded,
        "n_manual": n_manual,
        "manual": [r["filename"] for r in rows if r["status"] == "manual"],
        "points": [
            {
                "filename": r["filename"],
                "g_mm": float(r["g_mm"]),
                "theta_deg": float(r["theta_deg"]),
                "predicted_mm": float(r["predicted_mm"]),
                "measured_mm": float(r["measured_mm"]),
                "manual": r["status"] == "manual",
            }
            for r in ok
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )

    lo, hi = fit.slope_ci
    a0, a1 = fit.intercept_ci
    print(
        f"n = {fit.n} (손으로 잰 사진 {n_manual}){'' if complete else ' — 사후 분석 (72장 미만)'}"
    )
    print(
        f"기울기 {fit.slope:.4f} [{lo:.4f}, {hi:.4f}] · 절편 {fit.intercept:.4f} mm [{a0:.4f}, {a1:.4f}] · R² {fit.r2:.4f}"
    )
    print(f"θ = 0 평균 {fit.offset0_mean_mm:.4f} mm (SD {fit.offset0_sd_mm:.4f})")
    print(
        "θ 별 평균 잔차: "
        + ", ".join(f"{t}° {v:+.4f}" for t, v in fit.residual_by_theta.items())
    )
    print(f"판정: {fit.verdict}")
    print(f"→ {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

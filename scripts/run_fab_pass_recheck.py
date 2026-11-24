#!/usr/bin/env python
"""E9 사후 분석 — 고친 검사기 (이음 재료) 로 80장 절단 SVG 를 다시 재서 fab_pass 를 다시 센다.

    python scripts/run_fab_pass_recheck.py                     # data/out/pipeline 안 전부
    python scripts/run_fab_pass_recheck.py p054_portrait_cc0

사전등록 E9 변경 기록 (2026-11-23). E9 의 주 값은 관통이 쓴 ``validity.json`` (예전 규칙) 그대로이고,
이 스크립트의 값은 **사후 분석**이다.

사진마다 관통 결과 (labels.npy · assignment.json · z.json · sheet_NN.svg) 를 읽고, 라벨맵은 도면과 같이
매팅한다. 절단 SVG 단계를 두 번 잰다.

- ``legacy``: 예전 규칙 (``connectors=False``). 관통의 ``validity.json`` 과 같아야 한다 — 다시 만든 입력이
  관통과 같다는 확인 (``legacy_matches``).
- ``fixed``: 이음 재료 규칙 (``geometry/validity.py`` 머리말). 지지대 · 노출 띠로 프레임에 이어진 조각은
  고립이 아니다.

``thin`` 위반마다 지지대 (``print_sheet.support_masks``, 직선) 에서 w_min 안에 있으면 ``at_support`` 로 센다
(지지대와 조각이 만나는 자리의 가는 부분인지 가르는 진단).

산출 ``data/out/fab_pass_recheck/``: ``images.csv`` · ``summary.json``. 집계는 ``run_fab_pass.totals`` 와 같다.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np
from run_fab_pass import COLUMNS, KINDS, category, totals

from paper_theater.config import CFG

EXTRA = [
    "legacy_n_violating",
    "legacy_matches",
    "n_thin_violations",
    "n_thin_at_support",
    "fab_pass_excl_support_thin",
]


def recheck(image_id: str, src: Path) -> dict:
    from scipy.ndimage import binary_dilation

    from paper_theater.geometry.matting import matte_labels
    from paper_theater.geometry.validity import (
        evaluate_sheet,
        rasterize_sheet,
        read_svg,
    )
    from paper_theater.io.photo import load_photo
    from paper_theater.metrics.validity_rate import summarize
    from paper_theater.pixel.print_sheet import support_masks

    rep = json.loads((src / "pipeline_report.json").read_text(encoding="utf-8"))
    if rep["stages"].get("assembly", {}).get("status") != "ok":
        return {
            **dict.fromkeys(COLUMNS + EXTRA, ""),
            "imageId": image_id,
            "category": category(image_id),
            "fab_pass": 0,
            "assembly_ok": 0,
            "fail_reason": "assembly",
            "fab_pass_excl_support_thin": 0,
        }
    stored = json.loads((src / "validity.json").read_text(encoding="utf-8"))["svg"]
    labels = np.load(src / "labels.npy")
    sheet = {
        int(k): int(v)
        for k, v in json.loads(
            (src / "assignment.json").read_text(encoding="utf-8")
        ).items()
    }
    z = {
        int(k): float(v)
        for k, v in json.loads((src / "z.json").read_text(encoding="utf-8")).items()
    }
    labels = matte_labels(load_photo(image_id, labels.shape), labels).labels

    legacy_res, fixed_res = [], []
    for path in sorted(src.glob("sheet_*.svg")):
        k = int(re.search(r"sheet_(\d+)", path.stem).group(1))
        canvas = rasterize_sheet(read_svg(path), labels.shape)
        legacy_res.append(evaluate_sheet(canvas, labels, sheet, k, connectors=False))
        fixed_res.append(evaluate_sheet(canvas, labels, sheet, k))
    legacy, fixed = summarize("svg", legacy_res), summarize("svg", fixed_res)

    # thin 위반이 지지대에서 w_min 안에 있나 (위반 bbox 를 사진 화소로)
    s = CFG.s_mm_per_px
    near = {
        k: binary_dilation(m, iterations=math.ceil(CFG.w_min_px))
        for k, m in support_masks(labels, sheet, z_mm=z).items()
    }
    h, w = labels.shape
    thin = [v for v in fixed.violations if v.kind == "thin"]
    at_support = []
    for v in thin:
        x0, y0, x1, y1 = v.bbox_mm
        r0, r1 = max(0, int(y0 / s)), min(h, math.ceil(y1 / s) + 1)
        c0, c1 = max(0, int(x0 / s)), min(w, math.ceil(x1 / s) + 1)
        m = near.get(v.sheet)
        at_support.append(bool(m is not None and m[r0:r1, c0:c1].any()))
    # 지지대 자리의 thin 을 빼고도 남는 위반 영역
    rest = {
        r for v, sup in zip(thin, at_support, strict=True) if not sup for r in v.regions
    } | {
        r
        for v in fixed.violations
        if v.kind in ("isolated", "missing")
        for r in v.regions
    }

    fab = fixed.n_violating == 0
    return {
        "imageId": image_id,
        "category": category(image_id),
        "fab_pass": int(fab),
        "assembly_ok": 1,
        "n_pieces": fixed.n_pieces,
        "n_violating": fixed.n_violating,
        "piece_rate": round(fixed.rate, 6),
        **{f"n_{k}": fixed.by_kind.get(k, 0) for k in KINDS},
        "n_frame": fixed.n_frame,
        "mask_n_violating": "",
        "n_added_by_svg": 0,
        "n_removed_by_svg": 0,
        "fail_reason": ""
        if fab
        else "+".join(k for k in KINDS if fixed.by_kind.get(k, 0)) or "?",
        "legacy_n_violating": legacy.n_violating,
        "legacy_matches": int(
            legacy.n_violating == stored["n_violating"]
            and sorted(legacy.violating) == sorted(stored["violating"])
        ),
        "n_thin_violations": len(thin),
        "n_thin_at_support": sum(at_support),
        "fab_pass_excl_support_thin": int(not rest),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--pipeline-dir", type=Path, default=CFG.data_out_dir / "pipeline")
    ap.add_argument("--out", type=Path, default=CFG.data_out_dir / "fab_pass_recheck")
    args = ap.parse_args()

    raw = {p.stem for p in CFG.data_raw_dir.glob("*.jpg")}
    ids = args.ids or sorted(
        p.name for p in args.pipeline_dir.iterdir() if p.is_dir() and p.name in raw
    )
    rows, excluded = [], []
    for image_id in ids:
        try:
            row = recheck(image_id, args.pipeline_dir / image_id)
        except (OSError, KeyError, ValueError, json.JSONDecodeError) as e:
            excluded.append({"imageId": image_id, "error": f"{type(e).__name__}: {e}"})
            print(f"{image_id}: 제외 {e}", flush=True)
            continue
        rows.append(row)
        print(
            f"{image_id}: 위반 조각 {row['legacy_n_violating']} → {row['n_violating']} · "
            f"thin {row['n_thin_violations']} (지지대 자리 {row['n_thin_at_support']})",
            flush=True,
        )

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "images.csv").open("w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=COLUMNS + EXTRA)
        wr.writeheader()
        wr.writerows(rows)
    checked = [r for r in rows if r["assembly_ok"]]
    cats = sorted({r["category"] for r in rows})
    summary = {
        "experiment": "E9 사후 분석 (이음 재료)",
        "w_min_px": CFG.w_min_px,
        "all": totals(rows),
        "by_category": {
            c: totals([r for r in rows if r["category"] == c]) for c in cats
        },
        "legacy_matches": sum(r["legacy_matches"] for r in checked),
        "n_fab_pass_excl_support_thin": sum(
            r["fab_pass_excl_support_thin"] for r in rows
        ),
        "n_thin_violations": sum(r["n_thin_violations"] for r in checked),
        "n_thin_at_support": sum(r["n_thin_at_support"] for r in checked),
        "excluded": excluded,
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    t = summary["all"]
    if t["n_images"]:
        print(
            f"{t['n_images']}장: fab_pass {t['n_fab_pass']} ({t['fab_pass_rate']:.0%}) · "
            f"지지대 자리 thin 빼면 {summary['n_fab_pass_excl_support_thin']} · "
            f"실패 이유 {t['fail_reason']} · 예전 규칙 일치 {summary['legacy_matches']}/{len(checked)}"
        )
    print(f"제외 {len(excluded)}장 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

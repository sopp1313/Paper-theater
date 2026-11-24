#!/usr/bin/env python
"""E9 — 80장 제조 가능 판정 fab_pass 집계 (사전등록 E9, 이슈 #204).

    python scripts/run_fab_pass.py                       # data/out/pipeline 안 전부 (사진이 있는 것)
    python scripts/run_fab_pass.py p054_portrait_cc0

입력: ``data/out/pipeline/<id>/`` 의 ``validity.json`` · ``pipeline_report.json`` (``run_pipeline.py``).
새로 재지 않는다 — 관통의 validity 단계가 쓴 값을 그대로 모은다.

fab_pass (사진 단위, 사전등록 E9 「4」)
    관통의 assembly 단계가 ok (탭 · 슬롯 · z 정합) 이고, 절단 SVG 단계 (``svg``) 의 위반 조각이 0
    (thin · isolated · missing 모두 0). 프레임 · 탭에만 걸친 가는 부분 (``n_frame``) 은 통과율과 같이
    판정에 넣지 않고 따로 센다 (``geometry/validity.py`` 머리말).

산출 ``data/out/fab_pass/``: ``images.csv`` (한 줄 = 한 장), ``summary.json`` (전체 · 유형별 합계).
판정 기준은 없다 (기술 측정). 사람이 사전등록 E9 「7」 대로 옮겨 적는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG

KINDS = ("thin", "isolated", "missing")
COLUMNS = [
    "imageId",
    "category",
    "fab_pass",
    "assembly_ok",
    "n_pieces",
    "n_violating",
    "piece_rate",
    *(f"n_{k}" for k in KINDS),
    "n_frame",
    "mask_n_violating",
    "n_added_by_svg",
    "n_removed_by_svg",
    "fail_reason",
]


def category(image_id: str) -> str:
    """``p001_landscape_cc0`` → ``landscape``."""
    parts = image_id.split("_")
    return parts[1] if len(parts) >= 3 else ""


def image_row(image_id: str, src: Path) -> dict:
    rep = json.loads((src / "pipeline_report.json").read_text(encoding="utf-8"))
    assembly_ok = rep["stages"].get("assembly", {}).get("status") == "ok"
    if not assembly_ok:
        # 관통은 assembly 가 실패하면 validity 를 돌리지 않는다 — 제외가 아니라 fab_pass = 0
        return {
            **dict.fromkeys(COLUMNS, ""),
            "imageId": image_id,
            "category": category(image_id),
            "fab_pass": 0,
            "assembly_ok": 0,
            "fail_reason": "assembly",
        }
    val = json.loads((src / "validity.json").read_text(encoding="utf-8"))
    svg, mask, cmp = val["svg"], val["mask"], val["compare"]
    fab = svg["n_violating"] == 0
    reason = (
        "" if fab else "+".join(k for k in KINDS if svg["by_kind"].get(k, 0)) or "?"
    )
    return {
        "imageId": image_id,
        "category": category(image_id),
        "fab_pass": int(fab),
        "assembly_ok": 1,
        "n_pieces": svg["n_pieces"],
        "n_violating": svg["n_violating"],
        "piece_rate": svg["rate"],
        **{f"n_{k}": svg["by_kind"].get(k, 0) for k in KINDS},
        "n_frame": svg["n_frame"],
        "mask_n_violating": mask["n_violating"],
        "n_added_by_svg": len(cmp.get("added", [])),
        "n_removed_by_svg": len(cmp.get("removed", [])),
        "fail_reason": reason,
    }


def totals(rows: list[dict]) -> dict:
    if not rows:
        return {"n_images": 0}
    n = len(rows)
    checked = [r for r in rows if r["assembly_ok"]]  # 조각 지표는 validity 를 돈 사진만
    rates = [r["piece_rate"] for r in checked] or [float("nan")]
    reasons: dict[str, int] = {}
    for r in rows:
        if r["fail_reason"]:
            reasons[r["fail_reason"]] = reasons.get(r["fail_reason"], 0) + 1
    q = (
        statistics.quantiles(rates, n=4, method="inclusive")
        if len(rates) >= 2
        else [rates[0]] * 3
    )
    return {
        "n_images": n,
        "n_fab_pass": sum(r["fab_pass"] for r in rows),
        "fab_pass_rate": sum(r["fab_pass"] for r in rows) / n,
        "n_assembly_failed": n - len(checked),
        "n_images_with": {k: sum(r[f"n_{k}"] > 0 for r in checked) for k in KINDS},
        "fail_reason": dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
        "piece_rate": {
            "median": statistics.median(rates),
            "q1": q[0],
            "q3": q[2],
            "mean": statistics.fmean(rates),
            "min": min(rates),
        },
        "pooled_piece_rate": (
            1
            - sum(r["n_violating"] for r in checked)
            / sum(r["n_pieces"] for r in checked)
            if checked
            else None
        ),
        "mask_fab_pass": sum(r["mask_n_violating"] == 0 for r in checked),
        "n_added_by_svg": sum(r["n_added_by_svg"] for r in checked),
        "n_removed_by_svg": sum(r["n_removed_by_svg"] for r in checked),
        "n_frame": sum(r["n_frame"] for r in checked),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--pipeline-dir", type=Path, default=CFG.data_out_dir / "pipeline")
    ap.add_argument("--out", type=Path, default=CFG.data_out_dir / "fab_pass")
    args = ap.parse_args()

    raw = {p.stem for p in CFG.data_raw_dir.glob("*.jpg")}
    ids = args.ids or sorted(
        p.name for p in args.pipeline_dir.iterdir() if p.is_dir() and p.name in raw
    )
    rows, excluded = [], []
    for image_id in ids:
        src = args.pipeline_dir / image_id
        # 사전등록 E9 「6」: 관통 결과 · validity.json 이 없거나 읽지 못하면 빼고 이유를 적는다
        try:
            rows.append(image_row(image_id, src))
        except (OSError, KeyError, json.JSONDecodeError) as e:
            excluded.append({"imageId": image_id, "error": f"{type(e).__name__}: {e}"})

    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "images.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)
    cats = sorted({r["category"] for r in rows})
    summary = {
        "experiment": "E9",
        "w_min_px": CFG.w_min_px,
        "all": totals(rows),
        "by_category": {
            c: totals([r for r in rows if r["category"] == c]) for c in cats
        },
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
            f"조각 통과율 중앙값 {t['piece_rate']['median']:.3f} · 실패 이유 {t['fail_reason']}"
        )
    print(f"제외 {len(excluded)}장 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

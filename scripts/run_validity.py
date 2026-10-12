#!/usr/bin/env python
"""절단 SVG 의 제조 유효성 통과율과 위반 목록 (J5-3).

    python scripts/run_validity.py                        # data/out/assembly 에 있는 장 전부
    python scripts/run_validity.py p054_portrait_cc0      # 그 장만
    python scripts/run_validity.py p054_portrait_cc0 --svg-dir data/out/svg --variant no_tabs

입력 (``--svg-dir`` 기본 ``data/out/assembly``, ``run_assembly.py`` 산출)
    <svg-dir>/<id>/sheet_NN.svg   검사할 절단 SVG
    <svg-dir>/<id>/labels.npy     SVG 를 그린 라벨맵 (매팅 후). 없으면 v1 라벨맵 (매팅 안 한 것)
    배정은 ``data/out/assign/<id>/`` (``assembly.json`` 이 정수계획 배정이라고 적었으면 그것).

산출: ``data/out/validity/`` (커밋하지 않는다)

    <id>/<variant>.json   두 단계 (mask · svg) 통과율, 위반 목록 (시트 mm 좌표 — 웹 뷰어 도면
                          오버레이 입력), 두 단계 비교 (svg 에서 새로 생긴 · 없어진 위반 영역)
    validity.csv          장 × variant 한 줄. 다시 돌리면 그 줄만 바뀐다

판정 규칙과 조각 정의는 ``geometry/validity.py`` 머리말 (결과를 보기 전에 고정).
보정 전 · 후처럼 SVG 묶음 둘을 견줄 때는 ``--svg-dir`` · ``--variant`` 를 바꿔 두 번 돌리면 CSV 에
나란히 남는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.geometry.drawing import sheet_masks
from paper_theater.geometry.validity import (
    evaluate_sheet,
    mask_canvas,
    rasterize_sheet,
    read_svg,
)
from paper_theater.io.assign_out import load_assign
from paper_theater.metrics.validity_rate import compare, summarize

OUT_DIR = CFG.data_out_dir / "validity"
CSV_NAME = "validity.csv"
CSV_COLUMNS = (
    "image_id",
    "variant",
    "assignment",
    "n_sheets",
    "n_pieces",
    "mask_violating",
    "mask_rate",
    "svg_violating",
    "svg_rate",
    "svg_thin",
    "svg_isolated",
    "svg_missing",
    "svg_frame",
    "added_by_svg",
    "removed_by_svg",
)


def stage_json(v) -> dict:
    return {
        "n_pieces": v.n_pieces,
        "n_violating": v.n_violating,
        "rate": round(v.rate, 6),
        "violating": sorted(v.violating),
        "by_kind": v.by_kind,
        "n_frame": v.n_frame,
        "violations": [x.to_json() for x in v.violations],
    }


def run_image(image_id: str, svg_root: Path, variant: str) -> dict:
    d = svg_root / image_id
    svgs = sorted(d.glob("sheet_*.svg"))
    if not svgs:
        raise FileNotFoundError(f"{d} 에 sheet_*.svg 가 없다")
    exact = False
    meta = d / "assembly.json"
    if meta.exists():
        exact = json.loads(meta.read_text(encoding="utf-8"))["assignment"]["exact"]
    fx = load_assign(image_id, exact=exact)
    labels_path = d / "labels.npy"
    labels = np.load(labels_path) if labels_path.exists() else fx.labels
    if labels.shape != fx.labels.shape:
        raise ValueError(f"{labels_path}: {labels.shape} ≠ {fx.labels.shape}")

    masks = sheet_masks(labels, fx.sheet)
    by_file = {int(re.search(r"sheet_(\d+)", p.stem).group(1)): p for p in svgs}
    if set(by_file) != set(masks):
        raise ValueError(f"{d}: SVG 시트 {sorted(by_file)} ≠ 배정 시트 {sorted(masks)}")

    mask_res, svg_res = [], []
    for k, m in masks.items():
        mask_res.append(evaluate_sheet(mask_canvas(m), labels, fx.sheet, k))
        canvas = rasterize_sheet(read_svg(by_file[k]), labels.shape)
        svg_res.append(evaluate_sheet(canvas, labels, fx.sheet, k))
    mask_v, svg_v = summarize("mask", mask_res), summarize("svg", svg_res)
    diff = compare(mask_v, svg_v)

    doc = {
        "work_item": "J5-3",
        "imageId": image_id,
        "variant": variant,
        "svg_dir": svg_root.as_posix(),
        "assignment": {"method": fx.method, "exact": exact},
        "labels": (
            "labels.npy (매팅 후)"
            if labels_path.exists()
            else "fixtures/v1 (매팅 안 함)"
        ),
        "rule": "geometry.validity.JUDGE_RULE = width.provisional_rule (2026-10-13 확정안)",
        "piece": "region",
        "w_min_mm": CFG.optimization.min_sheet_width_mm,
        "coords": "시트 SVG mm 좌표 (원점 = 사진 왼쪽 위, y 아래)",
        "mask": stage_json(mask_v),
        "svg": stage_json(svg_v),
        "compare": diff,
    }
    out = OUT_DIR / image_id
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{variant}.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return {
        "image_id": image_id,
        "variant": variant,
        "assignment": "exact" if exact else "local_search",
        "n_sheets": len(masks),
        "n_pieces": svg_v.n_pieces,
        "mask_violating": mask_v.n_violating,
        "mask_rate": f"{mask_v.rate:.6f}",
        "svg_violating": svg_v.n_violating,
        "svg_rate": f"{svg_v.rate:.6f}",
        "svg_thin": svg_v.by_kind["thin"],
        "svg_isolated": svg_v.by_kind["isolated"],
        "svg_missing": svg_v.by_kind["missing"],
        "svg_frame": svg_v.n_frame,
        "added_by_svg": " ".join(map(str, diff["added"])),
        "removed_by_svg": " ".join(map(str, diff["removed"])),
    }


def write_csv(rows: list[dict]) -> Path:
    """기존 CSV 와 합친다. (image_id, variant) 가 같은 줄은 새 것으로 바꾼다."""
    path = OUT_DIR / CSV_NAME
    keep: dict[tuple[str, str], dict] = {}
    if path.exists():
        with path.open(encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f):
                keep[r["image_id"], r["variant"]] = r
    for r in rows:
        keep[r["image_id"], r["variant"]] = r
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLUMNS, lineterminator="\n")
        w.writeheader()
        for key in sorted(keep):
            w.writerow({c: keep[key].get(c, "") for c in CSV_COLUMNS})
    return path


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ids", nargs="*", help="사진 id. 비우면 svg-dir 에 있는 장 전부")
    p.add_argument(
        "--svg-dir",
        type=Path,
        default=CFG.data_out_dir / "assembly",
        help="sheet_NN.svg 가 든 <id> 폴더들의 위치 (기본 data/out/assembly)",
    )
    p.add_argument(
        "--variant", default="final", help="CSV · JSON 에 붙일 이름 (기본 final)"
    )
    args = p.parse_args()

    root = args.svg_dir if args.svg_dir.is_absolute() else ROOT / args.svg_dir
    ids = args.ids or sorted(
        x.name for x in root.iterdir() if (x / "sheet_00.svg").exists()
    )
    if not ids:
        raise SystemExit(
            f"{root} 에 검사할 SVG 가 없다. 먼저 scripts/run_assembly.py 를 돌린다"
        )
    rows = []
    for image_id in ids:
        row = run_image(image_id, root, args.variant)
        rows.append(row)
        print(
            f"{image_id} [{args.variant}]: 영역 {row['n_pieces']} · "
            f"마스크 {float(row['mask_rate']):.3f} ({row['mask_violating']}) → "
            f"SVG {float(row['svg_rate']):.3f} ({row['svg_violating']}: 가늘다 {row['svg_thin']} · "
            f"고립 {row['svg_isolated']} · 사라짐 {row['svg_missing']}) · "
            f"SVG 에서 생김 [{row['added_by_svg']}] 없어짐 [{row['removed_by_svg']}]",
            flush=True,
        )
    path = write_csv(rows)
    print(f"→ {path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

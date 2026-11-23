#!/usr/bin/env python
"""E7 — 직선 지지대 대 가림 경로 지지대의 보이는 넓이 (사전등록 E7, #197).

    python scripts/run_e7_support_route.py                    # data/out/pipeline 안 전부 (사진이 있는 것)
    python scripts/run_e7_support_route.py p054_portrait_cc0

입력: ``data/out/pipeline/<id>/`` 의 labels.npy · assignment.json · z.json (``run_pipeline.py``) 과
``data/raw/<id>.jpg``. 라벨맵은 도면 · 인쇄와 같이 매팅한다 (한 번 매팅해 두 방식에 같이 쓴다).

사진마다 같은 라벨맵 · 배정 · z · 폭 (``CFG.w_min_px``) 으로 지지대를 두 번 만든다 —
``straight`` (최소 신장 트리 직선) 와 ``occluded`` (``print_sheet.support_paths``, α = ``CFG.drawing.support_hidden_cost``).
둘 다 ``metrics.support_visibility`` 로 θ = ``CFG.viewing.theta_deg`` 에서 보이는 지지 띠 넓이를 잰다.

산출 ``data/out/e7/``: ``summary.json`` (사진별 두 방식 · 짝 차이, 합계, 판정 재료), 사진마다
``<id>_straight.png`` · ``<id>_occluded.png`` (빨강 = 정면에서도 보임, 주황 = 비껴보면 보임, 초록 = 숨음).
판정은 사람이 사전등록 E7 「5」 대로 이 숫자를 보고 한다.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG

ROUTES = ("straight", "occluded")
EXPLORED = {
    "p021_indoor_cc0",
    "p023_indoor_cc0",
    "p025_indoor_cc0",
    "p029_indoor_cc0",
    "p035_object_cc0",
    "p039_object_cc0",
    "p041_object_cc0",
    "p046_object_cc0",
    "p049_object_cc0",
    "p054_portrait_cc0",
}
"""#197 탐색 측정 (11/17 · 11/20) 에 쓴 10장. 결과에서 이것을 뺀 묶음도 따로 낸다 (사전등록 E7 「2」)."""


def overlay(image: np.ndarray, vis) -> np.ndarray:
    rgb = (image.astype(np.float32) * 0.45).astype(np.uint8)
    for k in vis.strip:
        rgb[vis.strip[k]] = (40, 200, 60)
        rgb[vis.visible[k]] = (255, 150, 0)
        rgb[vis.visible0[k]] = (230, 30, 30)
    return rgb


def length_mm(vis) -> float:
    s = CFG.s_mm_per_px
    return s * sum(math.dist(a, b) for segs in vis.segments.values() for a, b in segs)


def totals(rows: list[dict]) -> dict:
    out = {}
    for route in ROUTES:
        strip = sum(r[route]["strip_mm2"] for r in rows)
        visible = sum(r[route]["visible_mm2"] for r in rows)
        out[route] = {
            "strip_mm2": strip,
            "visible_mm2": visible,
            "visible0_mm2": sum(r[route]["visible0_mm2"] for r in rows),
            "length_mm": sum(r[route]["length_mm"] for r in rows),
            "visible_frac": visible / strip if strip else None,
        }
    v0, v1 = out["straight"]["visible_mm2"], out["occluded"]["visible_mm2"]
    out["visible_reduction"] = 1 - v1 / v0 if v0 else None
    l0, l1 = out["straight"]["length_mm"], out["occluded"]["length_mm"]
    out["length_ratio"] = l1 / l0 if l0 else None
    diffs = [
        r["occluded"]["visible_mm2"] - r["straight"]["visible_mm2"]
        for r in rows
        if r["straight"]["visible_mm2"] > 0 or r["occluded"]["visible_mm2"] > 0
    ]
    out["n_with_visible"] = len(diffs)
    out["paired_diff_median_mm2"] = statistics.median(diffs) if diffs else None
    out["n_better"] = sum(d < 0 for d in diffs)
    out["n_worse"] = sum(d > 0 for d in diffs)
    out["n_images"] = len(rows)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--pipeline-dir", type=Path, default=CFG.data_out_dir / "pipeline")
    ap.add_argument("--out", type=Path, default=CFG.data_out_dir / "e7")
    args = ap.parse_args()

    from PIL import Image

    from paper_theater.geometry.matting import matte_labels
    from paper_theater.io.photo import load_photo
    from paper_theater.metrics.support_visibility import support_visibility

    raw = {p.stem for p in CFG.data_raw_dir.glob("*.jpg")}
    ids = args.ids or sorted(
        p.name
        for p in args.pipeline_dir.iterdir()
        if p.name in raw
        and all((p / n).exists() for n in ("labels.npy", "assignment.json", "z.json"))
    )
    args.out.mkdir(parents=True, exist_ok=True)
    rows, failed = [], []
    for image_id in ids:
        t0 = time.perf_counter()
        src = args.pipeline_dir / image_id
        try:
            labels = np.load(src / "labels.npy")
            sheet = {
                int(k): int(v)
                for k, v in json.loads(
                    (src / "assignment.json").read_text(encoding="utf-8")
                ).items()
            }
            z = {
                int(k): float(v)
                for k, v in json.loads(
                    (src / "z.json").read_text(encoding="utf-8")
                ).items()
            }
            image = load_photo(image_id, labels.shape)
            labels = matte_labels(image, labels).labels
            row = {"imageId": image_id, "K": len(z), "explored": image_id in EXPLORED}
            for route in ROUTES:
                vis = support_visibility(labels, sheet, z, route=route)
                doc = vis.to_doc()
                row[route] = {
                    k: doc[k]
                    for k in (
                        "n_segments",
                        "strip_mm2",
                        "visible0_mm2",
                        "visible_mm2",
                        "visible_frac",
                    )
                }
                row[route]["length_mm"] = length_mm(vis)
                Image.fromarray(overlay(image, vis)).save(
                    args.out / f"{image_id}_{route}.png"
                )
        # 사전등록 E7 「6」: 실패한 사진은 빼고 개수 · 이유를 적는다
        except Exception as e:  # noqa: BLE001
            failed.append({"imageId": image_id, "error": f"{type(e).__name__}: {e}"})
            print(f"{image_id}: 실패 {e}", flush=True)
            continue
        row["seconds"] = round(time.perf_counter() - t0, 1)
        rows.append(row)
        a, b = row["straight"], row["occluded"]
        print(
            f"{image_id}: 보이는 지지 넓이 {a['visible_mm2']:.1f} → {b['visible_mm2']:.1f} mm² · "
            f"길이 {a['length_mm']:.0f} → {b['length_mm']:.0f} mm ({row['seconds']} s)",
            flush=True,
        )

    summary = {
        "experiment": "E7",
        "theta_deg": CFG.viewing.theta_deg,
        "hidden_cost": CFG.drawing.support_hidden_cost,
        "support_px": CFG.w_min_px,
        "all": totals(rows),
        "unexplored": totals([r for r in rows if not r["explored"]]),
        "failed": failed,
        "images": rows,
    }
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    for name in ("all", "unexplored"):
        t = summary[name]
        red = t["visible_reduction"]
        print(
            f"[{name}] {t['n_images']}장: 보이는 지지 넓이 {t['straight']['visible_mm2']:.0f} → "
            f"{t['occluded']['visible_mm2']:.0f} mm² (감소 {'-' if red is None else f'{red:.0%}'}), "
            f"길이 비 {t['length_ratio'] or float('nan'):.2f}, 짝 차이 중앙값 {t['paired_diff_median_mm2']}, "
            f"나아짐 {t['n_better']} · 나빠짐 {t['n_worse']} / {t['n_with_visible']}"
        )
    print(f"실패 {len(failed)}장 → {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

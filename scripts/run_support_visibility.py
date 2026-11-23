#!/usr/bin/env python
"""지지대 가시성 측정 (#197, 탐색) — 직선 지지대 중 앞 시트에 가려지지 않는 부분과, 경로를 돌리면 얼마나 숨나.

    python scripts/run_support_visibility.py                 # data/out/pipeline 안 전부
    python scripts/run_support_visibility.py p035_object_cc0 --theta 10
    python scripts/run_support_visibility.py --no-reroute     # 경로 추정 빼고 빠르게
    python scripts/run_support_visibility.py --bound          # 끝점까지 푼 우회의 상한 (free_route_bound) 도
    python scripts/run_support_visibility.py --route occluded --no-reroute   # 가림 경로 지지대 (사전등록 E7)

입력: ``data/out/pipeline/<id>/`` 의 labels.npy · assignment.json · z.json (``run_pipeline.py``)과
``data/raw/<id>.jpg``. 라벨맵은 도면 · 인쇄와 같이 매팅해서 쓴다 (``--no-matte`` 면 그대로).

산출: ``data/out/support_visibility/summary.json``, 사진마다 ``<id>.png`` (어둡게 한 사진 위에 지지 띠:
빨강 = 정면에서도 보임, 주황 = 비껴보면 보임, 초록 = 숨음).

정의는 ``metrics.support_visibility``. 사전등록 항목이 없는 탐색 측정이다.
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


def overlay(image: np.ndarray, vis) -> np.ndarray:
    rgb = (image.astype(np.float32) * 0.45).astype(np.uint8)
    for k in vis.strip:
        rgb[vis.strip[k]] = (40, 200, 60)
        rgb[vis.visible[k]] = (255, 150, 0)
        rgb[vis.visible0[k]] = (230, 30, 30)
    return rgb


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--pipeline-dir", type=Path, default=CFG.data_out_dir / "pipeline")
    ap.add_argument("--out", type=Path, default=CFG.data_out_dir / "support_visibility")
    ap.add_argument("--theta", type=float, default=CFG.viewing.theta_deg)
    ap.add_argument("--no-matte", action="store_true")
    ap.add_argument("--no-reroute", action="store_true")
    ap.add_argument("--bound", action="store_true", help="끝점 자유 우회 상한도 잰다")
    ap.add_argument(
        "--route",
        choices=("straight", "occluded"),
        default="straight",
        help="지지 경로 방식 (print_sheet.support_paths)",
    )
    args = ap.parse_args()

    from PIL import Image

    from paper_theater.io.photo import load_photo
    from paper_theater.metrics.support_visibility import (
        free_route_bound,
        reroute_estimate,
        support_visibility,
    )

    raw = {p.stem for p in CFG.data_raw_dir.glob("*.jpg")}
    ids = args.ids or sorted(
        p.name
        for p in args.pipeline_dir.iterdir()
        if p.name in raw
        and all((p / n).exists() for n in ("labels.npy", "assignment.json", "z.json"))
    )
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for image_id in ids:
        t0 = time.perf_counter()
        src = args.pipeline_dir / image_id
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
        image = load_photo(image_id, labels.shape)
        if not args.no_matte:
            from paper_theater.geometry.matting import matte_labels

            labels = matte_labels(image, labels).labels
        vis = support_visibility(
            labels, sheet, z, theta_deg=args.theta, route=args.route
        )
        doc = {"imageId": image_id, "K": len(z), "route": args.route, **vis.to_doc()}
        if not args.no_reroute:
            doc["reroute"] = reroute_estimate(vis)
        if args.bound:
            doc["bound"] = free_route_bound(vis)
        doc["seconds"] = round(time.perf_counter() - t0, 1)
        Image.fromarray(overlay(image, vis)).save(args.out / f"{image_id}.png")
        rows.append(doc)
        f0 = doc["visible0_frac"]
        f1 = doc["visible_frac"]
        line = (
            f"{image_id}: K {doc['K']} · 선분 {doc['n_segments']} (θ 에서도 숨음 {doc['n_hidden_segments']}) · "
            f"지지 띠 {doc['strip_mm2']:.0f} mm² · 보임 정면 {'-' if f0 is None else f'{f0:.0%}'} / "
            f"θ {'-' if f1 is None else f'{f1:.0%}'}"
        )
        if "reroute" in doc and doc["reroute"]["n_segments"]:
            r = doc["reroute"]
            line += (
                f" · 우회: 보이는 길이 {r['straight_visible_mm']:.0f} → {r['routed_visible_mm']:.0f} mm, "
                f"전체 길이 {r['straight_mm']:.0f} → {r['routed_mm']:.0f} mm"
            )
        if "bound" in doc and doc["bound"]["n_floating"]:
            b = doc["bound"]
            line += (
                f" · 상한: 조각 {b['n_floating']} 중 숨김 {b['n_hideable']} (맨 앞 시트 {b['n_front_sheet']}), "
                f"보이는 길이 {b['visible_mm']:.0f} mm / 경로 {b['path_mm']:.0f} mm"
            )
        print(line, flush=True)

    tot = {
        k: sum(r[k] for r in rows)
        for k in ("strip_mm2", "visible0_mm2", "visible_mm2", "band_mm2", "picture_mm2")
    }
    summary = {
        "theta_deg": args.theta,
        "route": args.route,
        "matte": not args.no_matte,
        "n_images": len(rows),
        "n_segments": sum(r["n_segments"] for r in rows),
        "n_hidden_segments": sum(r["n_hidden_segments"] for r in rows),
        **tot,
        "visible0_frac": (
            tot["visible0_mm2"] / tot["strip_mm2"] if tot["strip_mm2"] else None
        ),
        "visible_frac": (
            tot["visible_mm2"] / tot["strip_mm2"] if tot["strip_mm2"] else None
        ),
        "images": rows,
    }
    if not args.no_reroute:
        summary["reroute"] = (
            {k: sum(r["reroute"][k] for r in rows) for k in rows[0]["reroute"]}
            if rows
            else {}
        )
    if args.bound:
        summary["bound"] = (
            {k: sum(r["bound"][k] for r in rows) for k in rows[0]["bound"]}
            if rows
            else {}
        )
    (args.out / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(
        f"합계 {len(rows)}장: 지지 띠 {tot['strip_mm2']:.0f} mm² 중 정면에서 보임 "
        f"{summary['visible0_frac'] or 0:.0%}, θ = {args.theta:g}° 에서 보임 {summary['visible_frac'] or 0:.0%} "
        f"(노출 띠 합 {tot['band_mm2']:.0f} mm²) → {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

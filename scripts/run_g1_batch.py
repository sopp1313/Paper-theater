#!/usr/bin/env python
"""G1 배치 — 사진 폴더 하나를 분할 → 깊이 → 순환 통계 + τ 스윕까지 돌린다.

    python scripts/run_g1_batch.py                     data/raw 전체
    python scripts/run_g1_batch.py data/raw/g1_sample  폴더 지정
    python scripts/run_g1_batch.py --force-stats       통계만 다시 (분할·깊이는 재사용)

이미지마다 ``data/out/<image_id>/`` 에

    labels.npy, regions.json, segment_preview.png   run_segment.py 와 같다
    depth.npz, depth.json, depth_preview.png        run_depth.py 와 같다
    g1_stats.json                                   순환 통계 줄 + τ 스윕 줄 + 단계별 시간

그리고 모든 이미지를 모아 ``data/out/`` 에

    cycle_stats.csv    handoff-week2.md ② (G1 판정은 adj 줄의 has_scc_ge3)
                       + 끝에 category 열 (폴더의 SOURCES.csv ``type``, 없으면 빈 칸)
    merge_sweep.csv    Y2-7 / Y2-8 참고 표
    g1_batch.log       진행 기록과 실패한 이미지의 traceback

**건너뛰기.** 단계마다 산출물이 이미 있으면 다시 돌리지 않는다 (labels.npy →
분할, depth.npz → 깊이, 같은 τ 목록의 g1_stats.json → 통계). 한 이미지가 실패해도
로그에 남기고 다음 이미지로 넘어간다. 실패가 하나라도 있으면 종료 코드 1.

G1 판정값은 병합 전 그래프(τ 없음, adj)다 (docs/gates.md). τ 스윕은 참고 표다.
분할·깊이는 기본 파라미터만 쓴다. 파라미터를 바꿔 볼 때는 run_segment.py /
run_depth.py 를 직접 돌린다.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
STATS_FILE = "g1_stats.json"

log = logging.getLogger("g1_batch")


def _setup_log(path: Path) -> None:
    log.setLevel(logging.INFO)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler()
    sh.setFormatter(logging.Formatter("%(message)s"))
    log.addHandler(fh)
    log.addHandler(sh)


def run_segment(img: Path, out: Path, *, preview: bool) -> float | None:
    """labels.npy 가 없을 때만 분할한다. 돌렸으면 걸린 시간 [s]."""
    if (out / "labels.npy").exists():
        return None
    import numpy as np
    from PIL import Image

    from paper_theater.pixel.segment import save_result, segment_image

    t = time.perf_counter()
    res = segment_image(img)
    src = np.asarray(Image.open(img).convert("RGB")) if preview else None
    save_result(res, out, preview_src=src)
    log.info(f"  분할 영역 {res.stats.n_regions}개 (SAM {res.meta['timing_s']['sam']}s)")
    return time.perf_counter() - t


def run_depth(img: Path, out: Path, *, preview: bool) -> float | None:
    """depth.npz 가 없을 때만 깊이를 추정한다. 돌렸으면 걸린 시간 [s]."""
    if (out / "depth.npz").exists():
        return None
    import numpy as np

    from paper_theater.pixel.depth import (
        estimate_depth,
        region_depth_stats,
        save_depth,
        save_preview,
    )

    t = time.perf_counter()
    res = estimate_depth(img)
    labels = np.load(out / "labels.npy")
    save_depth(res, out, regions=region_depth_stats(labels, res.depth))
    if preview:
        save_preview(res, out / "depth_preview.png")
    log.info(f"  깊이 추론 {res.meta['timing_s']['inference']}s")
    return time.perf_counter() - t


def run_stats(image_id: str, out: Path, taus: list[float], *, force: bool) -> dict:
    """순환 통계 + τ 스윕. 같은 τ 목록의 g1_stats.json 이 있으면 그것을 읽는다."""
    path = out / STATS_FILE
    if path.exists() and not force:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("taus") == taus:
            return doc
    import numpy as np

    from paper_theater.graph.cycle_stats import cycle_rows, merge_sweep_rows
    from paper_theater.graph.from_relation import graph_from_labels

    labels, depth = np.load(out / "labels.npy"), np.load(out / "depth.npz")["depth"]
    t = time.perf_counter()
    g = graph_from_labels(labels, depth, image_id=image_id)
    rows = cycle_rows(g)
    t_cycle = time.perf_counter() - t
    t = time.perf_counter()
    sweep = merge_sweep_rows(labels, depth, image_id=image_id, taus=taus)
    t_sweep = time.perf_counter() - t
    doc = {
        "image_id": image_id,
        "taus": taus,
        "cycle_rows": rows,
        "merge_sweep_rows": sweep,
        "timing_s": {"cycle_stats": round(t_cycle, 3), "merge_sweep": round(t_sweep, 3)},
    }
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return doc


def _write_csv(path: Path, columns, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", nargs="?", default=None, help="사진 폴더 (기본 data/raw)")
    ap.add_argument(
        "--tau", type=float, nargs="+", default=None, help="기본은 config.merge_tau_sweep"
    )
    ap.add_argument("--force-stats", action="store_true", help="g1_stats.json 을 다시 만든다")
    ap.add_argument("--no-preview", action="store_true", help="미리보기 PNG 를 만들지 않는다")
    ap.add_argument("--out", default=None, help="산출 루트 (기본 data/out)")
    args = ap.parse_args()

    from paper_theater.config import CFG
    from paper_theater.graph.cycle_stats import (
        CSV_COLUMNS,
        MERGE_SWEEP_COLUMNS,
        g1_summary,
        scc_size_hist,
    )
    from paper_theater.io.sources import load_categories

    folder = Path(args.folder) if args.folder else CFG.data_raw_dir
    if not folder.is_dir():
        ap.error(f"폴더가 없다: {folder}")
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        ap.error(f"{folder} 에 사진(.jpg/.jpeg/.png)이 없다")
    dup = sorted(s for s, c in Counter(p.stem for p in images).items() if c > 1)
    if dup:
        ap.error(f"같은 이름의 사진이 두 번 있다 (결과 폴더가 덮인다): {', '.join(dup)}")
    categories = load_categories(folder)
    taus = [float(t) for t in (args.tau if args.tau is not None else CFG.pixel.merge_tau_sweep)]

    out_root = Path(args.out) if args.out else CFG.data_out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    _setup_log(out_root / "g1_batch.log")
    log.info(f"=== G1 배치 시작: {folder.as_posix()} ({len(images)}장), τ {taus}")
    log.info(f"device {CFG.resolve_device()}")

    preview = not args.no_preview
    cycle, sweep, failed = [], [], []
    for i, img in enumerate(images, 1):
        image_id = img.stem
        out = out_root / image_id
        log.info(f"[{i}/{len(images)}] {image_id}")
        stage = "segment"
        try:
            t_seg = run_segment(img, out, preview=preview)
            stage = "depth"
            t_dep = run_depth(img, out, preview=preview)
            stage = "stats"
            doc = run_stats(image_id, out, taus, force=args.force_stats)
        except Exception as e:  # 한 장이 실패해도 나머지는 돈다
            failed.append((image_id, stage, f"{type(e).__name__}: {e}"))
            log.error(f"  실패 ({stage}) {type(e).__name__}: {e}\n{traceback.format_exc()}")
            continue
        adj = next(r for r in doc["cycle_rows"] if r["edge_scope"] == "adj")
        took = ", ".join(
            f"{k} {v:.1f}s"
            for k, v in (("분할", t_seg), ("깊이", t_dep))
            if v is not None
        )
        log.info(
            f"  정점 {adj['n_vertices']} · 크기 3 이상 SCC {adj['n_scc_ge3']} (adj)"
            f" · 통계 {sum(doc['timing_s'].values()):.1f}s"
            + (f" · {took}" if took else " · 분할/깊이 재사용")
        )
        cycle += [{**r, "category": categories.get(image_id, "")} for r in doc["cycle_rows"]]
        sweep += doc["merge_sweep_rows"]

    if cycle:
        _write_csv(out_root / "cycle_stats.csv", (*CSV_COLUMNS, "category"), cycle)
        _write_csv(out_root / "merge_sweep.csv", MERGE_SWEEP_COLUMNS, sweep)
        for scope in ("adj", "all"):
            s = g1_summary(cycle, scope)
            verdict = {True: "통과", False: "미달", None: "참고값"}[s["passed"]]
            log.info(
                f"G1 {scope}: {s['num_scc_ge3']}/{s['num_images']}장"
                f" = {s['pct_scc_ge3']:.1f}% ({verdict}) · SCC 크기 {scc_size_hist(cycle, scope)}"
            )
        # 유형별 참고값. 표본이 한 유형에 쏠리면 전체 비율만으로는 편향을 못 본다
        for cat in sorted({r["category"] for r in cycle if r["category"]}):
            s = g1_summary([r for r in cycle if r["category"] == cat], "adj")
            log.info(f"  adj · {cat}: {s['num_scc_ge3']}/{s['num_images']}장 = {s['pct_scc_ge3']:.1f}%")
        log.info(f"-> {(out_root / 'cycle_stats.csv').as_posix()}, merge_sweep.csv")
    if failed:
        log.error(f"실패 {len(failed)}장:")
        for image_id, stage, msg in failed:
            log.error(f"  {image_id} ({stage}) {msg}")
    log.info(f"=== 끝: 성공 {len(images) - len(failed)} / 실패 {len(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

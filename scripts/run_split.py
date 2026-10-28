#!/usr/bin/env python
"""판정 표본 10 장의 분할 결과 표 (L6-6) — 순환 처리의 분할 선택지 (Y6-5) 입력.

    python scripts/run_split.py                    # 10 장 (1 분쯤)
    python scripts/run_split.py p054_portrait_cc0  # 그 장만

입력
    tests/fixtures/v1/<id>/labels.npz · depth.npz · graph.json. 대상은 ``io.sources.JUDGED_SAMPLE``.
    영역 번호는 v1 그대로 — 병합 그룹을 축약하기 **전** 번호다.

후보
    ``is_split_needed`` (깊이 p90 − p10 > 0.05) 인 영역 전부. 하나의 깊이가 없는 영역이다.
    ``merge_depth_range_tau`` 는 아직 미정이라, 판정 표본을 병합할 때 쓴 τ 와 같은 값인
    ``split_min_depth_gap`` (0.05) 을 기준으로 넘긴다.
    그중 순환 성분 (scope all) 에 든 것은 ``in_cycle`` 이 참이다 — 순환 처리가 분할을
    선택지로 볼 영역은 이쪽이다.

산출: ``data/out/split/`` (커밋하지 않는다 — 각자 돌려서 만든다)

    manifest.json   장별 요약 (후보 · 잘림 · 순환 안 후보 · 순환 안 잘림 수, 걸린 시간)
    split.csv       후보 한 줄씩 (아래 열)

split.csv 열
    image_id, region_id, area_px, depth_range   후보 영역. depth_range 는 p90 − p10
    in_cycle        순환 성분 (scope all) 에 드는지
    split           ``split_region`` 이 잘랐는지. 못 자르면 아래 열은 비어 있다
    piece_ids       조각 번호 (``;`` 로 구분). 첫 번호가 region_id (가까운 쪽 큰 조각) 이고
                    나머지는 새 번호다 — ``split_region`` 규칙
    piece_areas     조각 면적 [px], piece_ids 순서
    cut_visible_len 절단선 길이 [px] (``split_region`` 의 두 번째 값). 분할 비용으로 쓴다
    depth_gap       먼 쪽 중앙값 − 가까운 쪽 중앙값 (첫 조각과 나머지 전체)
    new_thin_px     자르면서 **새로** 재료 최소 폭 w_min 보다 가늘어진 화소 수. 자르기 전부터
                    가늘던 화소는 세지 않는다 — 배정의 최소 폭 벌점이 따로 센다

자른 라벨맵은 저장하지 않는다. 같은 입력이면 ``split_region`` 이 같은 라벨맵을 내므로,
쓰는 쪽은 ``split_region(labels, region_id, depth)`` 를 다시 부르고 그래프는
``graph.split_graph.graph_after_split`` (#142) 으로 고친다. 난수를 쓰지 않아 같은 컴퓨터에서는 같은
표가 나온다.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np

from paper_theater.config import CFG
from paper_theater.geometry.width import thin_mask
from paper_theater.graph.cycles import cyclic_components, scope_graph
from paper_theater.io.fixtures import FIXTURE_V1_DIR, load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.pixel.split import (
    compute_depth_range,
    is_split_needed,
    split_region,
)

OUT_DIR = CFG.data_out_dir / "split"
SCOPE = "all"
COLUMNS = (
    "image_id",
    "region_id",
    "area_px",
    "depth_range",
    "in_cycle",
    "split",
    "piece_ids",
    "piece_areas",
    "cut_visible_len",
    "depth_gap",
    "new_thin_px",
)
ENV_PACKAGES = ("numpy", "scipy", "PyMaxflow")


def write_json(path: Path, doc: dict) -> None:
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def _box(mask: np.ndarray) -> tuple[slice, slice]:
    """마스크의 경계 상자에 한 줄 여유 (사진 밖으로는 넘지 않는다)."""
    rows, cols = np.nonzero(mask)
    h, w = mask.shape
    return (
        slice(max(int(rows.min()) - 1, 0), min(int(rows.max()) + 2, h)),
        slice(max(int(cols.min()) - 1, 0), min(int(cols.max()) + 2, w)),
    )


def new_thin_px(mask: np.ndarray, new_labels: np.ndarray, piece_ids: list[int]) -> int:
    """자르면서 새로 w_min 보다 가늘어진 화소 수 (자르기 전부터 가늘던 화소는 뺀다)."""
    box = _box(mask)
    region = mask[box]
    crop = new_labels[box]
    before = thin_mask(region, CFG.w_min_px)
    after = np.zeros_like(region)
    for pid in piece_ids:
        piece = region & (crop == pid)
        after |= thin_mask(piece, CFG.w_min_px)
    return int((after & ~before).sum())


def split_rows(
    image_id: str, labels: np.ndarray, depth: np.ndarray, cyclic: set[int]
) -> list[dict]:
    """한 장의 후보 영역마다 한 줄."""
    rows = []
    next_id = int(labels.max()) + 1
    for rid in (int(r) for r in np.unique(labels)):
        mask = labels == rid
        if not is_split_needed(depth, mask, max_range=CFG.pixel.split_min_depth_gap):
            continue
        row = dict.fromkeys(COLUMNS, "")
        row |= {
            "image_id": image_id,
            "region_id": rid,
            "area_px": int(mask.sum()),
            "depth_range": round(compute_depth_range(depth, mask), 5),
            "in_cycle": rid in cyclic,
            "split": False,
        }
        out = split_region(labels, rid, depth)
        if out is not None:
            new_labels, cut_len = out
            added = sorted(int(p) for p in np.unique(new_labels[mask]) if p >= next_id)
            pieces = [rid, *added]
            near = new_labels == rid
            far = mask & ~near
            row |= {
                "split": True,
                "piece_ids": ";".join(map(str, pieces)),
                "piece_areas": ";".join(str(int((new_labels == p).sum())) for p in pieces),
                "cut_visible_len": int(cut_len),
                "depth_gap": round(float(np.median(depth[far]) - np.median(depth[near])), 5),
                "new_thin_px": new_thin_px(mask, new_labels, pieces),
            }
        rows.append(row)
    return rows


def build_image(image_id: str) -> tuple[list[dict], dict]:
    """한 장의 표와 manifest 요약."""
    t0 = time.perf_counter()
    fx = load_fixture_v1(image_id, SCOPE)
    depth = np.load(FIXTURE_V1_DIR / image_id / "depth.npz")["depth"]
    cyclic = {v for c in cyclic_components(scope_graph(fx.graph, SCOPE)) for v in c}
    rows = split_rows(image_id, fx.labels, depth, cyclic)
    summary = {
        "n_regions": len(fx.graph),
        "n_candidates": len(rows),
        "n_split": sum(r["split"] for r in rows),
        "n_candidates_in_cycle": sum(r["in_cycle"] for r in rows),
        "n_split_in_cycle": sum(r["split"] and r["in_cycle"] for r in rows),
        "timeSec": round(time.perf_counter() - t0, 1),
    }
    return rows, summary


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="판정 표본 분할 결과 표 (L6-6)")
    parser.add_argument("ids", nargs="*", help="이 장들만 (기본: 판정 표본 10 장)")
    args = parser.parse_args(argv)
    unknown = [i for i in args.ids if i not in JUDGED_SAMPLE]
    if unknown:
        raise SystemExit(f"표본에 없는 id: {unknown}")
    ids = args.ids or list(JUDGED_SAMPLE)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.json"
    table_path = OUT_DIR / "split.csv"
    old = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    images = dict(old.get("images", {}))
    rows = [r for r in read_rows(table_path) if r["image_id"] not in ids]

    for image_id in ids:
        got, summary = build_image(image_id)
        rows += got
        images[image_id] = summary
        print(
            f"{image_id}: 후보 {summary['n_candidates']} · 잘림 {summary['n_split']} · "
            f"순환 안 후보 {summary['n_candidates_in_cycle']} · "
            f"순환 안 잘림 {summary['n_split_in_cycle']} ({summary['timeSec']}s)",
            flush=True,
        )
        # 장마다 저장한다 — 중간에 멈춰도 끝낸 장은 남는다
        order = {i: k for k, i in enumerate(JUDGED_SAMPLE)}
        rows.sort(key=lambda r: (order[r["image_id"]], int(r["region_id"])))
        write_rows(table_path, rows)
        manifest = {
            "task": "L6-6",
            "created": date.today().isoformat(),
            "input": "tests/fixtures/v1 (labels.npz · depth.npz · graph.json)",
            "scope": SCOPE,
            "candidates": "is_split_needed (depth p90 - p10 > split_min_depth_gap)",
            "config": {
                "split_smooth_weight": CFG.pixel.split_smooth_weight,
                "split_min_depth_gap": CFG.pixel.split_min_depth_gap,
                "boundary_band_px": CFG.pixel.boundary_band_px,
                "min_sheet_width_mm": CFG.optimization.min_sheet_width_mm,
                "w_min_px": CFG.w_min_px,
            },
            "environment": {
                "python": platform.python_version(),
                "platform": platform.system(),
                **{name: metadata.version(name) for name in ENV_PACKAGES},
            },
            "images": {i: images[i] for i in JUDGED_SAMPLE if i in images},
        }
        write_json(manifest_path, manifest)
    print(f"→ {table_path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

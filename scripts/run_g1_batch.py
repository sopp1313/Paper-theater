#!/usr/bin/env python
"""게이트 배치 — 사진 폴더 하나를 분할 → 깊이 → G1 순환 통계 · τ 스윕 · G3 · Y3-1 자유도까지.

    python scripts/run_g1_batch.py                     data/raw 전체, SAM 두 프리셋
    python scripts/run_g1_batch.py data/raw/g1_sample  폴더 지정
    python scripts/run_g1_batch.py --sam-preset week3  한 프리셋만 (참고값)
    python scripts/run_g1_batch.py --ids p021_indoor_cc0,p023_indoor_cc0   지정한 사진만 (참고값)
    python scripts/run_g1_batch.py --force-stats       통계만 다시 (분할·깊이는 재사용)

**판정과 참고값을 한 번에 낸다** (docs/gates.md)

- 판정 — 폴더 사진 중 판정 표본 10장 (``io/sources.py`` ``JUDGED_SAMPLE``).
  ``--sam-preset both`` 이고 ``--ids`` 를 안 쓰고 10장이 모두 있고 그 10장에 실패가 없을
  때만 통과/미달을 적는다
- 참고 — 폴더 사진 전부 (수집분 54장). 같은 기준을 대 본 값이다.
  **판정과 참고의 결과가 엇갈리면 로그와 gate_summary.json 의 disagreements 에 적는다**

각 게이트는 **두 SAM 프리셋(default, week3) 모두에서** 통과해야 통과다. G3 와 Y3-1 은
병합 전(raw) 과 τ = 0.05 **두 그래프 모두** 통과해야 한다. G1 은 병합 전만 본다.

산출물 (``data/out/`` 아래)

    _shared/<image_id>/depth.npz, depth.json, depth_preview.png
                       깊이는 SAM 프리셋과 무관하므로 한 번만 추정해 모든 프리셋이 읽는다
    <preset>/<image_id>/labels.npy, regions.json, segment_preview.png   run_segment.py 와 같다
    <preset>/<image_id>/g1_stats.json   G1 · τ 스윕 · G3 · 자유도 줄 + 단계별 시간

그리고 모든 이미지를 모아 (모든 CSV 끝에 sam_preset 열, 이미지 단위 CSV 는 category
열 — 폴더의 SOURCES.csv ``type``, 없으면 빈 칸 — 과 judged 열 — 판정 표본이면 1)

산출물 (``data/out/`` 아래)

    _shared/<image_id>/depth.npz, depth.json, depth_preview.png
                       깊이는 SAM 프리셋과 무관하므로 한 번만 추정해 모든 프리셋이 읽는다
    <preset>/<image_id>/labels.npy, regions.json, segment_preview.png   run_segment.py 와 같다
    <preset>/<image_id>/g1_stats.json   G1 · τ 스윕 · G3 · 자유도 줄 + 단계별 시간

그리고 모든 이미지를 모아 (모든 CSV 끝에 sam_preset 열, 이미지 단위 CSV 는 category
열 — 폴더의 SOURCES.csv ``type``, 없으면 빈 칸 — 과 judged 열 — 판정 표본이면 1)

    cycle_stats.csv    열 정의는 docs/constants.md 「순환 통계 CSV 열」 (G1 판정은 adj 줄의 has_scc_ge3)
    cycle_extra.csv    최소 시트 수와 순환 원인 분류 — 이미지 × τ(스윕) × 범위 (참고값, 같은 절)
    merge_sweep.csv    Y2-7 / Y2-8 참고 표
    g3_stats.csv       G3 — 이미지 × τ(raw, 0.05) 줄 (graph/supports.py)
    freedom.csv        Y3-1 — 이미지 × τ × 방법(A_adj 판정, B_all 참고) 줄 (graph/freedom_stats.py)
    freedom_curve.csv  Y3-1 곡선 — K = 최소 시트 수 .. CFG.max_sheets_by_thickness
    gate_summary.json  판정 / 참고 × 프리셋 요약, 판정, 엇갈림
    g1_batch.log       진행 기록과 실패한 이미지의 traceback

**건너뛰기.** 단계마다 산출물이 이미 있으면 다시 돌리지 않는다 (labels.npy → 분할,
_shared 의 depth.npz → 깊이, 같은 버전·τ 목록·프리셋의 g1_stats.json → 통계). 한
이미지가 실패해도 로그에 남기고 다음 이미지로 넘어간다. 실패가 있거나 판정 표본이
폴더에 다 없으면 종료 코드 1.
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
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

IMAGE_EXT = {".jpg", ".jpeg", ".png"}
STATS_FILE = "g1_stats.json"
STATS_VERSION = 4
"""g1_stats.json 형식. 올리면 기존 캐시를 다시 만든다.

2: G3 · 자유도 · sam_preset 추가. 3: 자유도를 raw 와 τ = 0.05 둘 다, 깊이를 _shared 에서 읽음.
"""
GATES = ("g1", "g3", "freedom")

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


class StaleLabelsError(RuntimeError):
    """재사용하려던 labels.npy 가 현재 프리셋과 같은 SAM 설정으로 만든 것이라는 보장이 없다."""


# sam_preset() 의 인자 이름 → regions.json params 의 키 (config 튜플 순서: pps, iou, stability, area)
PRESET_PARAM_KEYS = {
    "points_per_side": "points_per_side",
    "pred_iou_thresh": "pred_iou_thresh",
    "stability_score_thresh": "stability_score_thresh",
    "min_area": "min_region_area_px",
}
PARAM_TOL = 1e-6  # 실수 비교 허용 오차. JSON 왕복·반올림 차이로 오탐이 나지 않게 한다


def check_labels_params(out: Path, preset: str) -> None:
    """재사용할 labels.npy 의 SAM 설정이 프리셋 값과 같은지 regions.json 으로 확인한다.

    다르거나 대조할 수 없으면 경고를 내고 ``StaleLabelsError`` 를 던진다. 자동으로 다시
    분할하지 않는다 — 호출한 쪽은 그 사진을 실패로 세어 판정에서 뺀다.
    """
    from paper_theater.config import CFG

    path = out / "regions.json"
    problem = None
    params = None
    if not path.exists():
        problem = "regions.json 이 없다"
    else:
        try:
            params = json.loads(path.read_text(encoding="utf-8")).get("params")
        except (OSError, ValueError) as e:
            problem = f"regions.json 을 읽지 못했다 ({type(e).__name__}: {e})"
        else:
            if not isinstance(params, dict):
                problem = "regions.json 에 params 가 없다"
    if problem:
        msg = f"{out.as_posix()}: {problem} — 라벨의 SAM 설정을 대조할 수 없다"
    else:
        diffs = []
        for arg, expected in CFG.pixel.sam_preset(preset).items():
            key = PRESET_PARAM_KEYS[arg]
            actual = params.get(key)
            numeric = all(
                isinstance(v, (int, float)) and not isinstance(v, bool) for v in (actual, expected)
            )
            same = abs(actual - expected) <= PARAM_TOL if numeric else actual == expected
            if not same:
                diffs.append(f"{key}: 라벨 {actual!r} ≠ {preset} 프리셋 {expected!r}")
        if not diffs:
            return
        msg = f"{out.as_posix()}: 라벨이 {preset} 프리셋과 다른 SAM 설정으로 만들어졌다 — " + "; ".join(
            diffs
        )
    log.warning(f"  경고: {msg}")
    raise StaleLabelsError(
        f"{msg}. 판정에서 제외한다. 이 폴더의 labels.npy 를 지우고 다시 돌릴 것 (자동 재분할 안 함)"
    )


def run_segment(img: Path, out: Path, preset: str, *, preview: bool) -> float | None:
    """labels.npy 가 없을 때만 분할한다. 돌렸으면 걸린 시간 [s].

    있으면 재사용하되, 같은 폴더 regions.json 의 설정이 프리셋과 다르면 멈춘다.
    """
    if (out / "labels.npy").exists():
        check_labels_params(out, preset)
        return None
    import numpy as np
    from PIL import Image

    from paper_theater.config import CFG
    from paper_theater.pixel.segment import save_result, segment_image

    t = time.perf_counter()
    res = segment_image(img, **CFG.pixel.sam_preset(preset))
    src = np.asarray(Image.open(img).convert("RGB")) if preview else None
    save_result(res, out, preview_src=src)
    log.info(f"  분할 영역 {res.stats.n_regions}개 (SAM {res.meta['timing_s']['sam']}s)")
    return time.perf_counter() - t


def run_depth(img: Path, shared: Path, *, preview: bool) -> float | None:
    """_shared 에 depth.npz 가 없을 때만 깊이를 추정한다. 돌렸으면 걸린 시간 [s].

    라벨맵과 무관하게 저장하므로 depth.json 에 영역별 통계("regions")는 없다 —
    프리셋마다 라벨맵이 달라 하나로 적을 수 없다. 통계 단계는 라벨맵과 깊이맵에서
    직접 센다 (``from_relation.vertices_from_labels``).
    """
    if (shared / "depth.npz").exists():
        return None
    from paper_theater.pixel.depth import estimate_depth, save_depth, save_preview

    t = time.perf_counter()
    res = estimate_depth(img)
    save_depth(res, shared)
    if preview:
        save_preview(res, shared / "depth_preview.png")
    log.info(f"  깊이 추론 {res.meta['timing_s']['inference']}s (_shared)")
    return time.perf_counter() - t


def run_stats(
    image_id: str, out: Path, shared: Path, taus: list[float], preset: str, *, force: bool
) -> dict:
    """G1 · τ 스윕 · G3 · 자유도. 같은 버전·τ 목록·프리셋의 g1_stats.json 이 있으면 읽는다."""
    path = out / STATS_FILE
    if path.exists() and not force:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if (doc.get("version"), doc.get("taus"), doc.get("sam_preset")) == (
            STATS_VERSION,
            taus,
            preset,
        ):
            return doc
    import numpy as np

    from paper_theater.graph.cycle_stats import cycle_rows, extra_row, merge_sweep_rows
    from paper_theater.graph.freedom_stats import freedom_rows_by_tau
    from paper_theater.graph.from_relation import graph_from_labels
    from paper_theater.graph.supports import g3_rows, tau_graphs

    labels, depth = np.load(out / "labels.npy"), np.load(shared / "depth.npz")["depth"]
    timing = {}
    t = time.perf_counter()
    g = graph_from_labels(labels, depth, image_id=image_id)
    rows = cycle_rows(g)
    timing["cycle_stats"] = time.perf_counter() - t
    t = time.perf_counter()
    # 원인 분류 τ 는 확정 전이라 스윕 τ 마다 낸다 (병합 전 그래프 기준)
    extra = [extra_row(g, scope, tau) for tau in taus for scope in ("adj", "all")]
    timing["cycle_extra"] = time.perf_counter() - t
    t = time.perf_counter()
    sweep = merge_sweep_rows(labels, depth, image_id=image_id, taus=taus)
    timing["merge_sweep"] = time.perf_counter() - t
    t = time.perf_counter()
    graphs = tau_graphs(labels, depth, image_id=image_id, raw_graph=g)  # G3 · 자유도 공용
    timing["tau_graphs"] = time.perf_counter() - t
    t = time.perf_counter()
    g3 = g3_rows(labels, depth, image_id=image_id, graphs=graphs)
    timing["g3"] = time.perf_counter() - t
    t = time.perf_counter()
    free, curve = freedom_rows_by_tau(graphs)
    timing["freedom"] = time.perf_counter() - t
    doc = {
        "version": STATS_VERSION,
        "image_id": image_id,
        "sam_preset": preset,
        "taus": taus,
        "cycle_rows": rows,
        "cycle_extra_rows": extra,
        "merge_sweep_rows": sweep,
        "g3_rows": g3,
        "freedom_rows": free,
        "freedom_curve": curve,
        "timing_s": {k: round(v, 3) for k, v in timing.items()},
    }
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return doc


def _write_csv(path: Path, columns, rows) -> None:
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def summarize(per_preset: dict[str, dict[str, list[dict]]]) -> dict[str, Any]:
    """프리셋마다 G1 · G3 · Y3-1 요약, 그리고 게이트마다 **모든 프리셋 통과** 여부.

    줄에는 ``category`` 열이 붙어 있어야 한다 (G1 유형별 참고값).
    """
    from paper_theater.graph.cycle_stats import g1_summary
    from paper_theater.graph.freedom_stats import FREEDOM_TAUS, freedom_summary, freedom_verdict
    from paper_theater.graph.supports import G3_TAUS, g3_summary, g3_verdict

    out: dict[str, Any] = {"presets": {}}
    for preset, rows in per_preset.items():
        g3 = {tau: g3_summary(r for r in rows["g3"] if r["tau"] == tau) for tau in G3_TAUS}
        free = {
            tau: freedom_summary([r for r in rows["freedom"] if r["tau"] == tau], "A_adj")
            for tau in FREEDOM_TAUS
        }
        free_all = {
            tau: freedom_summary([r for r in rows["freedom"] if r["tau"] == tau], "B_all")
            for tau in FREEDOM_TAUS
        }
        cats = sorted({r["category"] for r in rows["cycle"]} - {""})
        out["presets"][preset] = {
            "g1": g1_summary(rows["cycle"], "adj"),
            "g1_all": g1_summary(rows["cycle"], "all"),
            "g1_by_category": {
                c: g1_summary([r for r in rows["cycle"] if r["category"] == c], "adj") for c in cats
            },
            "g1_passed": g1_summary(rows["cycle"], "adj")["passed"],
            "g3": g3,
            "g3_passed": g3_verdict(g3),
            "freedom": free,
            "freedom_all": free_all,
            "freedom_passed": freedom_verdict(free),
        }

    for gate in GATES:
        values = [s[f"{gate}_passed"] for s in out["presets"].values()]
        out[f"{gate}_passed"] = (
            None if not values or any(v is None for v in values) else all(values)
        )
    return out


def _fmt_pct(x: float | None, scale: float = 1.0) -> str:
    return "—" if x is None else f"{x * scale:.1f}%"


def _log_summary(title: str, summary: dict, per_preset: dict) -> None:
    from paper_theater.graph.cycle_stats import scc_size_hist

    for preset, s in summary["presets"].items():
        g1, g1a = s["g1"], s["g1_all"]
        if not g1["num_images"]:
            log.info(f"--- {title} · SAM {preset}: 잰 사진 없음")
            continue
        log.info(f"--- {title} · SAM {preset} ({g1['num_images']}장)")
        log.info(
            f"G1 adj: {g1['num_scc_ge3']}/{g1['num_images']}장 = {g1['pct_scc_ge3']:.1f}%"
            f" · SCC 크기 {scc_size_hist(per_preset[preset]['cycle'], 'adj')}"
            f"   (참고 all {_fmt_pct(g1a['pct_scc_ge3'])})"
        )
        # 유형별 참고값. 표본이 한 유형에 쏠리면 전체 비율만으로는 편향을 못 본다
        for cat, c in s["g1_by_category"].items():
            log.info(
                f"  adj · {cat}: {c['num_scc_ge3']}/{c['num_images']}장 = {c['pct_scc_ge3']:.1f}%"
            )
        for tau, g3 in s["g3"].items():
            log.info(
                f"G3 τ={tau}: 고립(F2) {g3['mean_isolated']:.2f}"
                f" · 가시성(D_all) {_fmt_pct(g3['visibility'], 100)}"
                f"   (참고 고립 F0 {g3['mean_isolated_F0']:.2f} / F1 {g3['mean_isolated_F1']:.2f},"
                f" 가시성 D_occ {_fmt_pct(g3['visibility_occ_F2'], 100)})"
            )
        for tau, fr in s["freedom"].items():
            fb = s["freedom_all"][tau]
            log.info(
                f"Y3-1 τ={tau} (A, adj, K=최소 시트): freedom≥2 {fr['n_free']}/{fr['n_vertices']}"
                f" = {_fmt_pct(fr['pct_free'])}   (참고 B·all {_fmt_pct(fb['pct_free'])})"
            )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("folder", nargs="?", default=None, help="사진 폴더 (기본 data/raw)")
    ap.add_argument(
        "--tau", type=float, nargs="+", default=None, help="τ 스윕. 기본은 config.merge_tau_sweep"
    )
    ap.add_argument(
        "--sam-preset",
        choices=("default", "week3", "both"),
        default="both",
        help="SAM 설정 (기본 both). 판정은 both 일 때만 낸다",
    )
    ap.add_argument(
        "--ids",
        default=None,
        help="쉼표로 구분한 image_id 만 처리한다. 쓰면 판정은 보류하고 참고값만 낸다",
    )
    ap.add_argument("--force-stats", action="store_true", help="g1_stats.json 을 다시 만든다")
    ap.add_argument("--no-preview", action="store_true", help="미리보기 PNG 를 만들지 않는다")
    ap.add_argument("--out", default=None, help="산출 루트 (기본 data/out)")
    args = ap.parse_args()

    from paper_theater.config import CFG, SAM_PRESETS, SHARED_OUT_DIR
    from paper_theater.graph.cycle_stats import CSV_COLUMNS, EXTRA_COLUMNS, MERGE_SWEEP_COLUMNS
    from paper_theater.graph.freedom_stats import CURVE_COLUMNS, FREEDOM_COLUMNS
    from paper_theater.graph.supports import G3_COLUMNS
    from paper_theater.io.sources import JUDGED_SAMPLE, load_categories

    folder = Path(args.folder) if args.folder else CFG.data_raw_dir
    if not folder.is_dir():
        ap.error(f"폴더가 없다: {folder}")
    images = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT)
    if not images:
        ap.error(f"{folder} 에 사진(.jpg/.jpeg/.png)이 없다")
    dup = sorted(s for s, c in Counter(p.stem for p in images).items() if c > 1)
    if dup:
        ap.error(f"같은 이름의 사진이 두 번 있다 (결과 폴더가 덮인다): {', '.join(dup)}")
    ids = None
    if args.ids is not None:
        ids = list(dict.fromkeys(x.strip() for x in args.ids.split(",") if x.strip()))
        unknown = sorted(set(ids) - {p.stem for p in images})
        if not ids:
            ap.error("--ids 가 비었다")
        if unknown:
            ap.error(f"--ids 중 {folder} 에 없는 사진: {', '.join(unknown)}")
        images = [p for p in images if p.stem in ids]
    taus = [float(t) for t in (args.tau if args.tau is not None else CFG.pixel.merge_tau_sweep)]
    presets = list(SAM_PRESETS) if args.sam_preset == "both" else [args.sam_preset]
    categories = load_categories(folder)
    judged_ids = set(JUDGED_SAMPLE)
    # --ids 로 고른 경우 판정 표본이 빠지는 것은 의도라 "없는 사진" 으로 세지 않는다
    missing = [] if ids is not None else sorted(judged_ids - {p.stem for p in images})

    out_root = Path(args.out) if args.out else CFG.data_out_dir
    out_root.mkdir(parents=True, exist_ok=True)
    _setup_log(out_root / "g1_batch.log")
    log.info(
        f"=== 게이트 배치 시작: {folder.as_posix()} ({len(images)}장, 판정 표본"
        f" {len(judged_ids) - len(missing)}/{len(judged_ids)}장), SAM {presets}, τ {taus}"
    )
    log.info(f"device {CFG.resolve_device()}")
    if ids is not None:
        log.info(f"--ids 지정 {len(ids)}장 — 판정은 보류하고 참고값만 낸다")
    if missing:
        log.error(f"판정 표본 중 폴더에 없는 사진 {len(missing)}장: {', '.join(missing)}")

    preview = not args.no_preview
    per_preset: dict[str, dict[str, list[dict]]] = {}
    failed = []
    depth_failed: dict[str, str] = {}  # 깊이는 공유라 한 번 실패하면 다른 프리셋도 건너뛴다
    for preset in presets:
        keys = ("cycle", "extra", "sweep", "g3", "freedom", "curve")
        rows: dict[str, list[dict]] = {k: [] for k in keys}
        per_preset[preset] = rows
        for i, img in enumerate(images, 1):
            image_id = img.stem
            out = out_root / preset / image_id
            shared = out_root / SHARED_OUT_DIR / image_id
            log.info(f"[{preset} {i}/{len(images)}] {image_id}")
            stage = "segment"
            try:
                t_seg = run_segment(img, out, preset, preview=preview)
                stage = "depth"
                if image_id in depth_failed:
                    raise RuntimeError(f"공유 깊이 추정이 앞서 실패했다 — {depth_failed[image_id]}")
                try:
                    t_dep = run_depth(img, shared, preview=preview)
                except Exception as e:
                    depth_failed[image_id] = f"{type(e).__name__}: {e}"
                    raise
                stage = "stats"
                reran = [n for n, t in (("분할", t_seg), ("깊이", t_dep)) if t is not None]
                if reran and not args.force_stats:  # 새 입력이면 g1_stats.json 캐시는 낡았다
                    log.info(
                        f"  {'·'.join(reran)}을 새로 돌렸으므로"
                        f" {STATS_FILE} 캐시를 무시하고 통계를 다시 계산한다"
                    )
                doc = run_stats(
                    image_id, out, shared, taus, preset, force=args.force_stats or bool(reran)
                )
            except Exception as e:  # 한 장이 실패해도 나머지는 돈다
                failed.append((preset, image_id, stage, f"{type(e).__name__}: {e}"))
                log.error(f"  실패 ({stage}) {type(e).__name__}: {e}\n{traceback.format_exc()}")
                continue
            adj = next(r for r in doc["cycle_rows"] if r["edge_scope"] == "adj")
            took = ", ".join(
                f"{k} {v:.1f}s" for k, v in (("분할", t_seg), ("깊이", t_dep)) if v is not None
            )
            log.info(
                f"  정점 {adj['n_vertices']} · 크기 3 이상 SCC {adj['n_scc_ge3']} (adj)"
                f" · 통계 {sum(doc['timing_s'].values()):.1f}s"
                + (f" · {took}" if took else " · 분할/깊이 재사용")
            )
            tag = {
                "sam_preset": preset,
                "category": categories.get(image_id, ""),
                "judged": int(image_id in judged_ids),
            }
            rows["cycle"] += [{**r, **tag} for r in doc["cycle_rows"]]
            rows["extra"] += [{**r, **tag} for r in doc["cycle_extra_rows"]]
            rows["sweep"] += [{**r, **tag} for r in doc["merge_sweep_rows"]]
            rows["g3"] += [{**r, **tag} for r in doc["g3_rows"]]
            rows["freedom"] += [{**r, **tag} for r in doc["freedom_rows"]]
            rows["curve"] += [{**r, **tag} for r in doc["freedom_curve"]]

    def gather(key):
        return [r for rows in per_preset.values() for r in rows[key]]

    image_tags = ("sam_preset", "category", "judged")
    if gather("cycle"):
        _write_csv(out_root / "cycle_stats.csv", (*CSV_COLUMNS, *image_tags), gather("cycle"))
        _write_csv(out_root / "cycle_extra.csv", (*EXTRA_COLUMNS, *image_tags), gather("extra"))
        _write_csv(
            out_root / "merge_sweep.csv", (*MERGE_SWEEP_COLUMNS, "sam_preset"), gather("sweep")
        )
        _write_csv(out_root / "g3_stats.csv", (*G3_COLUMNS, *image_tags), gather("g3"))
        _write_csv(out_root / "freedom.csv", (*FREEDOM_COLUMNS, *image_tags), gather("freedom"))
        _write_csv(
            out_root / "freedom_curve.csv", (*CURVE_COLUMNS, "sam_preset"), gather("curve")
        )

    judged_rows = {
        preset: {k: [r for r in v if r["judged"]] for k, v in rows.items()}
        for preset, rows in per_preset.items()
    }
    judged = summarize(judged_rows)
    reference = summarize(per_preset)
    failed_judged = [f for f in failed if f[1] in judged_ids]
    is_judged = (
        ids is None and set(presets) == set(SAM_PRESETS) and not missing and not failed_judged
    )
    # 판정과 참고가 엇갈린 게이트 — 보고서에 명시한다 (docs/gates.md G3)
    disagreements = [
        gate
        for gate in GATES
        if judged[f"{gate}_passed"] is not None
        and reference[f"{gate}_passed"] is not None
        and judged[f"{gate}_passed"] != reference[f"{gate}_passed"]
    ]
    summary = {
        "sam_presets": presets,
        "taus": taus,
        "num_images": len(images),
        "ids": ids,
        "judged_sample": sorted(judged_ids),
        "missing": missing,
        "failed": [list(f) for f in failed],
        "is_judged": is_judged,
        "judged": judged,
        "reference": reference,
        "disagreements": disagreements,
    }

    def verdict(passed: bool | None, *, reference_only: bool = False) -> str:
        text = {True: "통과", False: "미달", None: "판정 불가"}[passed]
        return f"({text})" if reference_only or not is_judged else text

    why = "--ids 지정, 판정 보류" if ids is not None else "판정 조건 미충족"
    _log_summary("판정 표본", judged, judged_rows)
    _log_summary("참고 (전체)", reference, per_preset)
    names = {"g1": "G1", "g3": "G3", "freedom": "Y3-1"}
    log.info(
        f"=== 판정 ({'판정 표본 · 두 프리셋' if is_judged else '참고값 — ' + why}): "
        + " · ".join(f"{names[g]} {verdict(judged[f'{g}_passed'])}" for g in GATES)
    )
    log.info(
        f"    참고 전체 {len(images)}장: "
        + " · ".join(
            f"{names[g]} {verdict(reference[f'{g}_passed'], reference_only=True)}" for g in GATES
        )
    )
    if disagreements:
        log.warning(
            "    판정 표본과 참고(전체)의 결과가 엇갈린다: "
            + ", ".join(names[g] for g in disagreements)
            + " — 보고서에 명시할 것"
        )
    (out_root / "gate_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    log.info(
        f"-> {out_root.as_posix()}/ cycle_stats.csv, cycle_extra.csv, merge_sweep.csv,"
        " g3_stats.csv, freedom.csv, freedom_curve.csv, gate_summary.json"
    )
    if failed:
        log.error(f"실패 {len(failed)}건:")
        for preset, image_id, stage, msg in failed:
            log.error(f"  [{preset}] {image_id} ({stage}) {msg}")
    n_runs = len(images) * len(presets)
    log.info(f"=== 끝: 성공 {n_runs - len(failed)} / 실패 {len(failed)} (사진 × 프리셋)")
    return 1 if failed or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())

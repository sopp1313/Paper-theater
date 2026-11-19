#!/usr/bin/env python
"""순환 처리 · 시트 배정 80장 기준값 (사전등록 E2, 이슈 #177) — 게이트 배치 산출물에서 배정 · 배치까지.

    python scripts/run_assign_batch.py                                  두 프리셋 × 두 방법, data/raw 전체
    python scripts/run_assign_batch.py --presets default --methods greedy
    python scripts/run_assign_batch.py --ids p054_portrait_cc0,p035_object_cc0
    python scripts/run_assign_batch.py --time-limit 120                 정확해 순환 처리 시간 한도 [s]
    python scripts/run_assign_batch.py --summary-only                   rows.csv 로 summary.json 만 다시

입력 — ``run_g1_batch.py`` 가 만든 ``data/out/<preset>/<id>/labels.npy`` (SAM 분할, 병합 전) 와
``data/out/_shared/<id>/depth.npz``. 분할 · 깊이는 다시 돌리지 않는다. 라벨 폴더의 regions.json 이
그 프리셋 설정과 다르면 (``run_g1_batch.check_labels_params``) 그 줄은 실패로 남긴다.

한 줄 = (프리셋, 사진, 방법). 파이프라인 (``run_pipeline.py``) 과 **같은 함수**로 돈다.

    merge    pixel.merge.merge_regions(labels, depth, CFG.pixel.merge_depth_range_tau)
    graph    graph.from_relation.graph_from_labels
    cycles   stages.resolve_stage(method, split=False, time_limit_s)   이 호출만 잰 시간이 cycles_s
    assign   stages.solve_assignment_curve                              준비 단계 포함, assign_s
    place    stages.place_with_recheck(K = 배정에서 고른 K)              재검사 포함, place_s

배정 지표 (total · pair_cost · depth_cost · seam_cost · n_used · n_floating · support_px · width_px) 는
**최종 시트 맵** 기준이다 (사전등록 E2 4-2 「기록 시점」) — 재검사로 재배정했으면 재배정 배정
(``place_with_recheck`` 기록의 ``*_after``), 아니면 첫 배정. 배치 지표 (place_ok · z_max_mm ·
K_after) 와 같은 시트 맵이다. curve.csv 는 첫 배정의 K 곡선 그대로.

출력 — ``data/out/assign_batch/`` (커밋하지 않는다)

    rows.csv      한 줄 = (프리셋, 사진, 방법). 열은 ``COLUMNS`` (사전등록 E2 4-1 · 4-2 이름 그대로)
    curve.csv     한 줄 = (프리셋, 사진, 방법, K). ``stages.Assignment.curve`` 의 행 그대로
    summary.json  E2 「5. 판정 규칙」 형식 (:func:`summarize`)
    run.log       진행 기록과 실패한 줄의 traceback

이어 돌리기 — rows.csv 에 ``status = ok`` 인 줄은 건너뛰고, ``failed`` 인 줄은 다시 돈다 (새 결과로
바꾼다). rows.csv · curve.csv 는 줄마다 통째로 다시 써서 실패한 줄을 지우고 ok 인 줄의 곡선만 남긴다.
기존 파일의 열이 지금 스크립트와 다르면 섞지 않고 멈춘다.

시간 재측정 — ``--out-name assign_batch_retime --ids …`` 처럼 산출 폴더 이름을 바꾸면 입력은 그대로
``data/out`` 에서 읽고, 결과는 그 폴더에 새로 쓴다 (원래 ``assign_batch/rows.csv`` 는 건드리지 않는다).
일부 줄의 시간만 다시 잴 때 쓴다 (E2 는 재측정하지 않고 이상치 줄을 뺐다 — 사전등록 E2 변경 기록 2026-11-19).

병렬로 돌리지 않는다 — 시간 지표 (``cycles_s`` · ``assign_s`` · ``place_s``) 가 오염된다.
"""

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import json
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT_NAME = "assign_batch"
METHODS = ("greedy", "ilp")
SAMPLES = ("confirm70", "judged10", "all80")
STAGES = ("input", "merge", "graph", "cycles", "assign", "place")

KEY = ("sam_preset", "image_id", "method")
COLUMNS = [
    *KEY, "category", "sample", "status", "failed_stage", "error", "time_limit_s",
    "n_vertices", "n_edges",
    # 4-1 순환 처리
    "has_cycle_adj", "max_scc_adj", "n_components", "max_component",
    "n_deleted", "n_deleted_adj", "n_deleted_nonadj", "cycle_cost", "n_merge_groups",
    "cycle_proven", "cycle_lower_bound", "cycles_s",
    # 4-2 배정 · 배치
    "K", "n_used", "total", "pair_cost", "depth_cost", "seam_cost",
    "n_floating", "support_px", "width_px",
    "place_ok", "z_max_mm", "n_redundant", "n_reviolated", "reassigned", "K_after",
    "assign_s", "place_s", "reassign_s",
]
CURVE_COLUMNS = [
    *KEY, "K", "total", "cost", "pair_cost", "depth_cost", "seam_cost",
    "n_used", "n_floating", "support_px", "width_px", "seconds",
]

SUMMARY_METRICS = (
    "n_vertices", "n_edges",
    "has_cycle_adj", "max_scc_adj", "n_components", "max_component",
    "n_deleted", "n_deleted_adj", "n_deleted_nonadj", "cycle_cost", "n_merge_groups",
    "cycle_proven", "cycle_lower_bound", "cycles_s",
    "K", "n_used", "total", "pair_cost", "depth_cost", "seam_cost",
    "n_floating", "support_px", "width_px",
    "place_ok", "z_max_mm", "n_redundant", "n_reviolated", "reassigned", "K_after",
    "assign_s", "place_s", "reassign_s",
)
"""summary.json 에서 분포를 내는 열. 빈 칸 (해당 없음 — 그리디의 증명 · 스텁의 배치 지표) 은
그 열에서만 뺀다."""
PAIRED_METRICS = (
    "K", "n_used", "total", "pair_cost", "depth_cost", "seam_cost", "n_floating",
    "cycles_s", "assign_s", "place_s", "reassign_s",
)
"""같은 사진끼리 짝지은 (ilp − greedy) 분포를 내는 열."""

log = logging.getLogger("assign_batch")


def _setup_log(path: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)


@functools.cache
def _g1_batch():
    """``scripts/run_g1_batch.py`` (라벨 설정 검사 ``check_labels_params`` 를 같이 쓴다)."""
    spec = importlib.util.spec_from_file_location(
        "run_g1_batch", ROOT / "scripts" / "run_g1_batch.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sample_of(image_id: str) -> str:
    """판정 10장이면 ``judged10``, 아니면 확인용 ``confirm70`` (사전등록 E2 「2. 표본」)."""
    from paper_theater.io.sources import JUDGED_SAMPLE

    return "judged10" if image_id in JUDGED_SAMPLE else "confirm70"


# ---------------------------------------------------------------------------
# 한 줄 실행
# ---------------------------------------------------------------------------


class StageError(RuntimeError):
    """한 줄 실행 중 ``stage`` 단계에서 난 예외. 원래 예외는 ``__cause__``."""

    def __init__(self, stage: str, cause: BaseException):
        super().__init__(f"{type(cause).__name__}: {cause}")
        self.stage = stage


def _blank(x):
    """CSV 빈 칸 규약: None → ""."""
    return "" if x is None else x


def run_one(
    labels, depth, image_id: str, method: str, time_limit_s: float
) -> tuple[dict[str, Any], list[dict]]:
    """(라벨맵, 깊이맵) 한 벌 → (rows.csv 의 지표 열, 곡선 행).

    식별 열 (``KEY`` · category · sample · status) 은 부르는 쪽이 붙인다. 단계에서 예외가 나면
    :class:`StageError` 로 감싸 던진다 (``stage`` 가 failed_stage).
    """
    from paper_theater.config import CFG
    from paper_theater.graph.from_relation import graph_from_labels
    from paper_theater.pixel.merge import merge_regions
    from paper_theater.stages import (
        cycle_metrics,
        REASSIGN_METRICS,
        place_with_recheck,
        resolve_stage,
        solve_assignment_curve,
    )

    stage = "merge"
    try:
        m = merge_regions(labels, depth, CFG.pixel.merge_depth_range_tau)
        stage = "graph"
        g = graph_from_labels(m.labels, depth, image_id=image_id)
        stage = "cycles"
        t = time.perf_counter()
        st = resolve_stage(
            g,
            m.labels,
            depth,
            split=False,
            method=method,
            time_limit_s=time_limit_s if method == "ilp" else None,
        )
        cycles_s = time.perf_counter() - t
        res = st.resolution
        cm = cycle_metrics(g, st)
        stage = "assign"
        t = time.perf_counter()
        a = solve_assignment_curve(st.graph, st.resolved, st.merge_groups, st.labels)
        assign_s = time.perf_counter() - t
        stage = "place"
        t = time.perf_counter()
        pl = place_with_recheck(
            a.sheet, st.resolved, st.merge_groups, st.graph, st.labels, K=a.cost.K
        )
        place_s = time.perf_counter() - t
    except Exception as e:
        raise StageError(stage, e) from e

    rec = pl.record
    place_ok = not pl.stub
    # 배정 지표는 최종 시트 맵 기준 (E2 4-2 「기록 시점」): 재배정했으면 재배정 배정, 아니면 첫 배정
    if pl.reassigned:
        final = {k: rec[f"{k}_after"] for k in REASSIGN_METRICS}
        final.update(total=rec["total_cost_after"], n_used=rec["n_sheets_after"])
    else:
        final = {k: a.chosen[k] for k in REASSIGN_METRICS}
        final.update(total=a.found.total, n_used=len(set(a.sheet.values())))
    row = {
        "n_vertices": g.nx.number_of_nodes(),
        "n_edges": g.nx.number_of_edges(),
        **cm,
        "n_components": len(res.components),
        "max_component": max((len(c.members) for c in res.components), default=0),
        "n_deleted": len(res.deleted),
        "cycle_cost": res.total_cost,
        "n_merge_groups": len(res.merge_groups),
        # 정확해만 (E2 4-1). 순환 성분이 없으면 CycleResolution.proven 은 방법과 무관하게 True
        # (빈 all), lower_bound 는 0 이라 그리디 줄은 따로 비운다
        "cycle_proven": "" if method != "ilp" or res.proven is None else int(res.proven),
        "cycle_lower_bound": "" if method != "ilp" else _blank(res.lower_bound),
        "cycles_s": round(cycles_s, 3),
        "K": a.cost.K,
        "n_used": final["n_used"],
        "total": final["total"],
        "pair_cost": final["pair_cost"],
        "depth_cost": final["depth_cost"],
        "seam_cost": final["seam_cost"],
        "n_floating": _blank(final["n_floating"]),
        "support_px": _blank(final["support_px"]),
        "width_px": _blank(final["width_px"]),
        # 배치 불가 (스텁 z) 면 배치 지표는 비운다 (E2 「6. 제외 기준」)
        "place_ok": int(place_ok),
        "z_max_mm": rec["z_max_mm"] if place_ok else "",
        "n_redundant": _blank(rec.get("n_redundant")),
        "n_reviolated": _blank(rec.get("n_reviolated")),
        "reassigned": int(rec["reassigned"]) if "reassigned" in rec else "",
        "K_after": _blank(rec.get("K_after")),
        "assign_s": round(assign_s, 3),
        "place_s": round(place_s, 3),
        "reassign_s": rec["reassign_s"],
    }
    return row, a.curve


def load_inputs(out_root: Path, preset: str, image_id: str):
    """게이트 배치 산출물 (병합 전 라벨맵, 공유 깊이맵). 라벨의 SAM 설정이 프리셋과 다르면 예외."""
    import numpy as np

    d = out_root / preset / image_id
    _g1_batch().check_labels_params(d, preset)
    labels = np.load(d / "labels.npy")
    depth = np.load(out_root / "_shared" / image_id / "depth.npz")["depth"]
    return labels, depth


# ---------------------------------------------------------------------------
# 이어 돌리기
# ---------------------------------------------------------------------------


def _key(r: dict) -> tuple[str, str, str]:
    return tuple(str(r[k]) for k in KEY)


def read_csv(path: Path, columns: list[str]) -> list[dict]:
    """``path`` 의 줄 (없으면 빈 목록). 열이 ``columns`` 와 다르면 섞지 않으려고 멈춘다."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != columns:
            raise SystemExit(
                f"{path} 의 열이 지금 스크립트와 다르다 — 섞지 않으려고 멈춘다. "
                "옛 결과를 다른 이름으로 옮기고 다시 돌린다."
            )
        return list(reader)


def write_csv(path: Path, columns: list[str], rows: list[dict]) -> None:
    """임시 파일에 쓰고 바꿔 넣는다 (쓰다가 멈춰도 이전 파일이 남는다)."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def todo(keys: list[tuple[str, str, str]], rows: list[dict]) -> list[tuple[str, str, str]]:
    """돌릴 (프리셋, 사진, 방법). 이미 ``status = ok`` 인 줄은 빼고, ``failed`` 인 줄은 다시 돈다."""
    ok = {_key(r) for r in rows if r["status"] == "ok"}
    return [k for k in keys if k not in ok]


def put(rows: list[dict], row: dict) -> list[dict]:
    """같은 (프리셋, 사진, 방법) 줄을 ``row`` 로 바꾼다 (없으면 덧붙인다). 새 목록."""
    k = _key(row)
    return [r for r in rows if _key(r) != k] + [row]


def keep_curves(curves: list[dict], rows: list[dict]) -> list[dict]:
    """ok 인 줄의 곡선만 남긴다 (실패로 바뀌었거나 rows.csv 에 없는 줄의 곡선은 버린다)."""
    ok = {_key(r) for r in rows if r["status"] == "ok"}
    return [c for c in curves if _key(c) in ok]


# ---------------------------------------------------------------------------
# 요약 (E2 「5. 판정 규칙」 · 「6. 제외 기준」)
# ---------------------------------------------------------------------------


def _num(x) -> float | None:
    """CSV 값 → float. 빈 칸 · None 은 None."""
    if x is None or x == "":
        return None
    return float(x)


def stats(values: list[float]) -> dict[str, Any]:
    """중앙값 · 1/3 사분위 · 평균 · 최대 · 개수. 사분위는 선형 보간 (``numpy.percentile`` 기본)."""
    import numpy as np

    if not values:
        return {"n": 0, "median": None, "q1": None, "q3": None, "mean": None, "max": None}
    q1, med, q3 = (float(v) for v in np.percentile(values, [25, 50, 75]))
    return {
        "n": len(values),
        "median": med,
        "q1": q1,
        "q3": q3,
        "mean": float(np.mean(values)),
        "max": float(max(values)),
    }


def _in_sample(r: dict, sample: str) -> bool:
    return sample == "all80" or r["sample"] == sample


def _column(rows: list[dict], metric: str) -> list[float]:
    return [v for v in (_num(r.get(metric)) for r in rows) if v is not None]


def _block(rows: list[dict]) -> dict[str, Any]:
    """한 (프리셋, 방법, 표본) 의 ok 줄 → 지표 분포 · 유형별 중앙값 · 배치 불가 · 증명 실패."""
    import numpy as np

    cats = sorted({r["category"] for r in rows} - {""})
    not_placed = sorted(r["image_id"] for r in rows if str(r["place_ok"]) == "0")
    not_proven = sorted(r["image_id"] for r in rows if str(r["cycle_proven"]) == "0")
    by_cat = {}
    for c in cats:
        sub = [r for r in rows if r["category"] == c]
        by_cat[c] = {"n": len(sub)}
        for m in SUMMARY_METRICS:
            vals = _column(sub, m)
            by_cat[c][m] = float(np.median(vals)) if vals else None
    return {
        "n": len(rows),
        "metrics": {m: stats(_column(rows, m)) for m in SUMMARY_METRICS},
        "by_category": by_cat,
        "n_place_not_ok": len(not_placed),
        "place_not_ok_ids": not_placed,
        "n_cycle_not_proven": len(not_proven),
        "cycle_not_proven_ids": not_proven,
    }


def paired(rows: list[dict], preset: str, sample: str) -> dict[str, Any]:
    """같은 사진끼리 짝지은 (ilp − greedy) 분포. 두 방법 모두 ok 인 사진만."""
    by = {}
    for r in rows:
        if r["sam_preset"] == preset and r["status"] == "ok" and _in_sample(r, sample):
            by.setdefault(r["image_id"], {})[r["method"]] = r
    pairs = [(v["greedy"], v["ilp"]) for v in by.values() if "greedy" in v and "ilp" in v]
    out: dict[str, Any] = {"n_pairs": len(pairs), "metrics": {}}
    for m in PAIRED_METRICS:
        d = []
        for g, e in pairs:
            a, b = _num(g.get(m)), _num(e.get(m))
            if a is not None and b is not None:
                d.append(b - a)
        out["metrics"][m] = {
            **stats(d),
            "n_pos": sum(x > 0 for x in d),
            "n_neg": sum(x < 0 for x in d),
            "n_zero": sum(x == 0 for x in d),
        }
    return out


def summarize(rows: list[dict]) -> dict[str, Any]:
    """rows.csv 의 줄 → summary.json.

    ``presets[p]["methods"][m]`` 에 표본 (confirm70 · judged10 · all80) 마다 :func:`_block` 과
    실패 목록, ``presets[p]["paired"][표본]`` 에 :func:`paired`. 실패한 줄은 분포에서 빼고 개수 ·
    id · 단계 · 오류를 적는다. 배치 불가 · 증명 실패는 빼지 않고 개수를 적는다 (E2 「6. 제외 기준」).
    """
    out: dict[str, Any] = {"n_rows": len(rows), "presets": {}}
    presets = list(dict.fromkeys(r["sam_preset"] for r in rows))
    for p in presets:
        pr = [r for r in rows if r["sam_preset"] == p]
        methods = [m for m in METHODS if any(r["method"] == m for r in pr)]
        block: dict[str, Any] = {"methods": {}, "paired": {}}
        for m in methods:
            mr = [r for r in pr if r["method"] == m]
            failed = [
                {k: r[k] for k in ("image_id", "sample", "failed_stage", "error")}
                for r in mr
                if r["status"] != "ok"
            ]
            ok = [r for r in mr if r["status"] == "ok"]
            block["methods"][m] = {
                "n_failed": len(failed),
                "failed": failed,
                "samples": {s: _block([r for r in ok if _in_sample(r, s)]) for s in SAMPLES},
            }
        if set(METHODS) <= set(methods):
            block["paired"] = {s: paired(rows, p, s) for s in SAMPLES}
        out["presets"][p] = block
    return out


# ---------------------------------------------------------------------------


def _image_ids(raw_dir: Path) -> list[str]:
    return sorted(
        p.stem for p in raw_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--presets", default="default,week3", help="SAM 프리셋 (쉼표)")
    ap.add_argument("--methods", default="greedy,ilp", help="순환 처리 방법 (쉼표)")
    ap.add_argument("--ids", default=None, help="쉼표로 구분한 image_id 만 (기본 data/raw 전체)")
    ap.add_argument(
        "--time-limit", type=float, default=120.0, help="정확해 순환 처리 시간 한도 [s] (기본 120)"
    )
    ap.add_argument("--out-root", default=None, help="입력 · 산출 루트 (기본 data/out)")
    ap.add_argument(
        "--out-name",
        default=None,
        help=f"산출 폴더 이름 (기본 {OUT_NAME}). 시간 재측정은 다른 이름으로 — 원래 결과를 덮지 않는다",
    )
    ap.add_argument(
        "--summary-only", action="store_true", help="rows.csv 로 summary.json 만 다시 만든다"
    )
    args = ap.parse_args()

    from paper_theater.config import CFG
    from paper_theater.io.sources import load_categories

    out_root = Path(args.out_root) if args.out_root else CFG.data_out_dir
    dst = out_root / (args.out_name or OUT_NAME)
    dst.mkdir(parents=True, exist_ok=True)
    rows_path, curve_path = dst / "rows.csv", dst / "curve.csv"
    rows = read_csv(rows_path, COLUMNS)

    def write_summary() -> dict:
        # 이어 돌린 줄마다 시간 한도가 다를 수 있어 인자가 아니라 rows.csv 에서 읽는다
        limits = sorted({float(r["time_limit_s"]) for r in rows if r["time_limit_s"] != ""})
        s = {"time_limit_s": limits, **summarize(rows)}
        (dst / "summary.json").write_text(
            json.dumps(s, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        return s

    if args.summary_only:
        s = write_summary()
        print(f"summary.json ← rows.csv {s['n_rows']}줄 ({dst.as_posix()})")
        return 0

    presets = [x.strip() for x in args.presets.split(",") if x.strip()]
    methods = [x.strip() for x in args.methods.split(",") if x.strip()]
    bad = sorted(set(methods) - set(METHODS))
    if bad:
        ap.error(f"--methods 는 {METHODS} 중에서: {bad}")
    if args.ids:
        ids = list(dict.fromkeys(x.strip() for x in args.ids.split(",") if x.strip()))
    else:
        ids = _image_ids(CFG.data_raw_dir)
    categories = load_categories(CFG.data_raw_dir)
    curves = keep_curves(read_csv(curve_path, CURVE_COLUMNS), rows)

    _setup_log(dst / "run.log")
    keys = [(p, i, m) for p in presets for i in ids for m in methods]
    plan = todo(keys, rows)
    log.info(
        f"=== 시작: 프리셋 {presets}, 방법 {methods}, {len(ids)}장, 정확해 시간 한도"
        f" {args.time_limit}s — {len(keys)}줄 중 할 일 {len(plan)}"
        f" (이미 ok {len(keys) - len(plan)})"
    )
    for n, (preset, iid, method) in enumerate(plan, 1):
        base = {
            "sam_preset": preset,
            "image_id": iid,
            "method": method,
            "category": categories.get(iid, ""),
            "sample": sample_of(iid),
            "time_limit_s": args.time_limit if method == "ilp" else "",
        }
        head = f"[{n}/{len(plan)}] {preset} {iid} {method}"
        try:
            try:
                labels, depth = load_inputs(out_root, preset, iid)
            except Exception as e:
                raise StageError("input", e) from e
            row, curve = run_one(labels, depth, iid, method, args.time_limit)
        except StageError as e:
            row = {**base, "status": "failed", "failed_stage": e.stage, "error": str(e)}
            rows = put(rows, row)
            log.error(f"{head}: 실패 ({e.stage}) {e}\n{traceback.format_exc()}")
        else:
            row = {**base, "status": "ok", "failed_stage": "", "error": "", **row}
            rows = put(rows, row)
            curves = [c for c in curves if _key(c) != _key(row)]
            curves += [{**{k: row[k] for k in KEY}, **c} for c in curve]
            log.info(
                f"{head}: K {row['K']} · 쓴 시트 {row['n_used']} · total {row['total']:.2f}"
                f" · 배치 {'ok' if row['place_ok'] else '스텁'}"
                f" · 증명 {row['cycle_proven'] if row['cycle_proven'] != '' else '-'}"
                f" · 순환 {row['cycles_s']:.2f}s · 배정 {row['assign_s']:.1f}s"
                f" · 배치 {row['place_s']:.1f}s (재배정 {row['reassign_s']:.1f}s)"
            )
        curves = keep_curves(curves, rows)
        write_csv(rows_path, COLUMNS, rows)
        write_csv(curve_path, CURVE_COLUMNS, curves)

    s = write_summary()
    wanted = set(keys)
    failed = [r for r in rows if r["status"] != "ok" and _key(r) in wanted]
    for r in failed:
        log.error(
            f"  실패 [{r['sam_preset']}] {r['image_id']} {r['method']}"
            f" ({r['failed_stage']}) {r['error']}"
        )
    log.info(
        f"=== 끝: rows.csv {s['n_rows']}줄, 이번 범위 실패 {len(failed)}건"
        f" -> {dst.as_posix()}/rows.csv, curve.csv, summary.json"
    )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

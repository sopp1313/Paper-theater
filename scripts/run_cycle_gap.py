#!/usr/bin/env python
"""순환 해소 그리디 대 정확해 — 게이트 배치 산출물 전체(80장 × SAM 프리셋)에서 비용 차이를 잰다.

    python scripts/run_cycle_gap.py                       기본: 두 프리셋, raw · τ=0.05, adj · all
    python scripts/run_cycle_gap.py --presets default     한 프리셋만
    python scripts/run_cycle_gap.py --time-limit 600      정확해 시간 한도 [s] (호출 하나당)
    python scripts/run_cycle_gap.py --ids p021_indoor_cc0,p023_indoor_cc0

입력 — ``run_g1_batch.py`` 가 만든 ``data/out/<preset>/<id>/labels.npy`` 와
``data/out/_shared/<id>/depth.npz``. 그래프는 배치와 같은 함수(``graph_from_labels``,
``supports.tau_graphs``)로 만든다.

출력 — ``data/out/cycle_gap/``

    cycle_gap.csv   (프리셋, 사진, τ, 범위) 한 줄. 이미 있는 줄은 건너뛴다 (중단 후 다시 돌려도 된다)
    summary.json    프리셋 × τ × 범위마다 차이 합 · 최대 · 차이 난 사진 수 · 증명 실패 수
    run.log         진행 기록

비교하는 값은 ``CycleResolution.total_cost`` (성분마다 삭제 · 병합 중 고른 쪽 비용의 합) 이다.
정확해는 1 단계에서 성분마다 그리디 이하를 보장하지만, 2 단계 (같은 비용 안에서 지우는 간선 수
최소화) 가 비용을 ``exact_solve_stage2_tol`` (1e-6) 까지 늘릴 수 있다. 그래서
``diff = greedy − ilp ≥ −stage2_tol`` 이고, 「차이 있음」 · 「음수 차이」 판정선도 이 값이다.
시간 한도에 걸린 성분은 ``proven = False`` 로 남고, 그 줄의 차이는 하한이 아니라 찾은 해 기준이다.
크기 상한은 두지 않는다. 시간 한도는 CBC 풀이에만 걸리고 모델 구축 (제약 2·C(n,3) 개) 은 밖이라
큰 성분은 한도를 넘길 수 있다 — ``max_component`` 대비 ``ilp_s`` 로 상한을 정하려고 그대로 잰다.
증명되지 않은 줄 (``ilp_proven = 0``) 의 차이는 「알 수 없음」 이다: 요약에서 증명된 줄만의 값을 따로 낸다.

이어 돌리기 — 기존 ``cycle_gap.csv`` 의 열이 ``COLUMNS`` 와 다르면 (스크립트가 바뀐 뒤) 섞지 않고 멈춘다.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

COLUMNS = [
    "sam_preset", "image_id", "tau", "edge_scope",
    "n_vertices", "n_components", "max_component",
    "greedy_cost", "ilp_cost", "diff", "rel_diff",
    "greedy_n_deleted", "ilp_n_deleted", "greedy_n_merge", "ilp_n_merge",
    "ilp_proven", "ilp_lower_bound", "greedy_s", "ilp_s",
]

log = logging.getLogger("cycle_gap")


def _setup_log(path: Path) -> None:
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    for h in (logging.FileHandler(path, encoding="utf-8"), logging.StreamHandler()):
        h.setFormatter(fmt)
        log.addHandler(h)


def compare(g, scope: str, time_limit: float) -> dict:
    from paper_theater.graph.acyclic import resolve_cycles
    from paper_theater.graph.acyclic_ilp import resolve_cycles_ilp
    from paper_theater.graph.cycles import cyclic_components
    from paper_theater.graph.cycle_stats import scope_graph

    comps = cyclic_components(scope_graph(g, scope))
    t = time.perf_counter()
    _, gr = resolve_cycles(g, scope)
    t_g = time.perf_counter() - t
    t = time.perf_counter()
    _, ex = resolve_cycles_ilp(g, scope, time_limit_s=time_limit)
    t_e = time.perf_counter() - t
    diff = gr.total_cost - ex.total_cost
    return {
        "n_vertices": g.nx.number_of_nodes(),
        "n_components": len(comps),
        "max_component": max((len(c) for c in comps), default=0),
        "greedy_cost": gr.total_cost,
        "ilp_cost": ex.total_cost,
        "diff": diff,
        "rel_diff": diff / gr.total_cost if gr.total_cost > 0 else 0.0,
        "greedy_n_deleted": len(gr.deleted),
        "ilp_n_deleted": len(ex.deleted),
        "greedy_n_merge": len(gr.merge_groups),
        "ilp_n_merge": len(ex.merge_groups),
        "ilp_proven": "" if ex.proven is None else int(ex.proven),
        "ilp_lower_bound": "" if ex.lower_bound is None else ex.lower_bound,
        "greedy_s": round(t_g, 3),
        "ilp_s": round(t_e, 3),
    }


def summarize(rows: list[dict]) -> dict:
    from paper_theater.config import CFG

    tol = CFG.optimization.exact_solve_stage2_tol
    out: dict = {}
    for r in rows:
        key = f"{r['sam_preset']}|{r['tau']}|{r['edge_scope']}"
        s = out.setdefault(key, {
            "n_images": 0, "n_with_cycles": 0, "n_diff_gt_tol": 0, "n_not_proven": 0,
            "n_proven": 0, "n_diff_gt_tol_proven": 0, "sum_greedy_proven": 0.0, "sum_ilp_proven": 0.0,
            "agg_rel_diff_proven": 0.0, "max_rel_diff_proven": 0.0, "max_rel_diff_proven_image": "",
            "sum_greedy": 0.0, "sum_ilp": 0.0, "agg_rel_diff": 0.0, "max_diff": 0.0, "max_diff_image": "",
            "max_rel_diff": 0.0, "max_rel_diff_image": "", "n_negative_diff": 0, "diff_tol": tol,
        })
        d = float(r["diff"])
        s["n_images"] += 1
        s["n_with_cycles"] += int(r["n_components"]) > 0
        s["n_diff_gt_tol"] += d > tol
        s["n_negative_diff"] += d < -tol
        s["n_not_proven"] += str(r["ilp_proven"]) == "0"
        if str(r["ilp_proven"]) != "0":  # 순환 없음("" 아님 1) 또는 증명됨
            s["n_proven"] += 1
            s["n_diff_gt_tol_proven"] += d > tol
            s["sum_greedy_proven"] += float(r["greedy_cost"])
            s["sum_ilp_proven"] += float(r["ilp_cost"])
            if float(r["rel_diff"]) > s["max_rel_diff_proven"]:
                s["max_rel_diff_proven"], s["max_rel_diff_proven_image"] = float(r["rel_diff"]), r["image_id"]
        s["sum_greedy"] += float(r["greedy_cost"])
        s["sum_ilp"] += float(r["ilp_cost"])
        if d > s["max_diff"]:
            s["max_diff"], s["max_diff_image"] = d, r["image_id"]
        if float(r["rel_diff"]) > s["max_rel_diff"]:
            s["max_rel_diff"], s["max_rel_diff_image"] = float(r["rel_diff"]), r["image_id"]
    for s in out.values():
        if s["sum_greedy"] > 0:
            s["agg_rel_diff"] = (s["sum_greedy"] - s["sum_ilp"]) / s["sum_greedy"]
        if s["sum_greedy_proven"] > 0:
            s["agg_rel_diff_proven"] = (s["sum_greedy_proven"] - s["sum_ilp_proven"]) / s["sum_greedy_proven"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out-root", default=str(ROOT / "data" / "out"))
    ap.add_argument("--presets", default="default,week3")
    ap.add_argument("--taus", default="raw,0.05", help="raw 와 supports.G3_TAUS 의 값만 된다")
    ap.add_argument("--scopes", default="adj,all")
    ap.add_argument("--ids", default=None)
    ap.add_argument("--time-limit", type=float, default=120.0, help="정확해 호출 하나당 [s]")
    args = ap.parse_args()

    import numpy as np

    from paper_theater.graph.from_relation import graph_from_labels
    from paper_theater.graph.supports import tau_graphs

    out_root = Path(args.out_root)
    dst = out_root / "cycle_gap"
    dst.mkdir(parents=True, exist_ok=True)
    _setup_log(dst / "run.log")
    presets = args.presets.split(",")
    taus = args.taus.split(",")
    scopes = args.scopes.split(",")

    csv_path = dst / "cycle_gap.csv"
    done: set[tuple[str, str, str, str]] = set()
    rows: list[dict] = []
    if csv_path.exists():
        with csv_path.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != COLUMNS:
                raise SystemExit(
                    f"{csv_path} 의 열이 지금 스크립트와 다르다 — 섞지 않으려고 멈춘다. "
                    "옛 결과를 다른 이름으로 옮기고 다시 돌린다."
                )
            for r in reader:
                rows.append(r)
                done.add((r["sam_preset"], r["image_id"], r["tau"], r["edge_scope"]))
    new_file = not csv_path.exists()
    f = csv_path.open("a", encoding="utf-8", newline="")
    w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n")
    if new_file:
        w.writeheader()

    log.info(f"=== 시작: 프리셋 {presets}, τ {taus}, 범위 {scopes}, 시간 한도 {args.time_limit}s, 이미 있음 {len(done)}줄")
    failed = []
    for preset in presets:
        ids = args.ids.split(",") if args.ids else sorted(p.name for p in (out_root / preset).iterdir() if p.is_dir())
        for n, iid in enumerate(ids, 1):
            todo = [(t, s) for t in taus for s in scopes if (preset, iid, t, s) not in done]
            if not todo:
                continue
            try:
                labels = np.load(out_root / preset / iid / "labels.npy")
                depth = np.load(out_root / "_shared" / iid / "depth.npz")["depth"]
                raw = graph_from_labels(labels, depth, image_id=iid)
                graphs = {"raw": raw}
                if any(t != "raw" for t, _ in todo):
                    graphs = {str(t): g for t, _, g in tau_graphs(labels, depth, image_id=iid, raw_graph=raw)}
                for t, s in todo:
                    if t not in graphs:
                        raise ValueError(f"τ {t} 그래프가 없다 (가능: {list(graphs)})")
                    r = {"sam_preset": preset, "image_id": iid, "tau": t, "edge_scope": s,
                         **compare(graphs[t], s, args.time_limit)}
                    w.writerow(r)
                    f.flush()
                    rows.append(r)
                    log.info(
                        f"[{preset} {n}/{len(ids)}] {iid} τ={t} {s}: 성분 {r['n_components']} (최대 {r['max_component']})"
                        f" · 그리디 {r['greedy_cost']:.6f} · 정확해 {r['ilp_cost']:.6f} · 차이 {r['diff']:.3g}"
                        f" · 증명 {r['ilp_proven']} · {r['ilp_s']:.1f}s"
                    )
            except Exception as e:  # 한 장이 실패해도 나머지는 돈다
                failed.append((preset, iid, f"{type(e).__name__}: {e}"))
                log.exception(f"[{preset}] {iid} 실패")
    f.close()

    summary = {"time_limit_s": args.time_limit, "failed": failed, "by_preset_tau_scope": summarize(rows)}
    (dst / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for k, s in summary["by_preset_tau_scope"].items():
        log.info(
            f"{k}: {s['n_images']}장 (순환 {s['n_with_cycles']}) · 차이 난 사진 {s['n_diff_gt_tol']}"
            f" · 합계 상대 차이 {s['agg_rel_diff']:.3g} · 최대 차이 {s['max_diff']:.3g} ({s['max_diff_image']})"
            f" · 최대 상대 차이 {s['max_rel_diff']:.3g} ({s['max_rel_diff_image']})"
            f" · 증명 실패 {s['n_not_proven']} · 음수 차이 {s['n_negative_diff']}"
            f" | 증명된 {s['n_proven']}장만: 차이 난 사진 {s['n_diff_gt_tol_proven']}"
            f" · 합계 상대 차이 {s['agg_rel_diff_proven']:.3g} · 최대 {s['max_rel_diff_proven']:.3g} ({s['max_rel_diff_proven_image']})"
        )
    log.info(f"=== 끝: 실패 {len(failed)}건 -> {dst.as_posix()}/cycle_gap.csv, summary.json")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

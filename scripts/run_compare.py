#!/usr/bin/env python
"""시트 배정 방법 비교의 입력 — 방법별 배정 파일 (#131).

    python scripts/run_assign.py --cycles ilp   # 먼저 (20 분쯤) — 쓸 시트 수와 국소 탐색 해
    python scripts/run_compare.py               # 그다음 (10 장 3 분쯤)
    python scripts/run_compare.py p054_portrait_cc0

지표 (가림 위반 · 깊이 왜곡 · 지지 · 폭 · 최적성 갭 · 깊이 배치) 는 받는 쪽 (정아람) 이 같은
코드로 한꺼번에 계산한다. 여기서는 **같은 입력에서 방법별 시트 맵만** 만든다. 기준은
``docs/compare.md``.

입력
    ``data/out/assign_ilp/`` (``run_assign.py --cycles ilp``) — 장마다 쓸 시트 수 K 와 국소 탐색 해.
    그래프 · 라벨맵은 v1 (``tests/fixtures/v1``).

산출: ``data/out/compare/`` (커밋하지 않는다 — 각자 돌려서 만든다)

    manifest.json
    <id>/assignment_greedy.json      그리디 (``assign_greedy.greedy_assign``, k_max = K)
    <id>/assignment_local.json       국소 탐색 (파이프라인 기본, ``run_assign.py`` 와 같은 해)
    <id>/assignment_exact.json       정수계획 (``assign_ilp``), 연결성 없음
    <id>/assignment_exact_conn.json  정수계획, 연결성 있음 (제조 제약을 넣은 제한 문제 — 참고)

    간격 상한을 넣은 비교 (docs/compare.md §8 의 조건 맞추기). K 는 위 정수계획과 같다. 간격 상한은
    ``assign_cost(g, K, "all").max_gap`` 그대로 (``assign_ilp.gap_limits`` — 인접 간선만, #171)
    <id>/assignment_exact_gap.json       정수계획, 목적 violated_w, 간격 상한 있음, 연결성 없음
    <id>/assignment_exact_conn_gap.json  위와 같고 연결성 있음
    <id>/assignment_local_vw.json        국소 탐색 connected 모드, 목적 violated_w 만 (λ_d = λ_s = 0),
                                         간격 상한 · 연결성 있음 — exact_conn_gap 과 같은 K · 목적 · 제약.
                                         시작해는 같은 비용표의 Ishikawa 해 (``solve_local`` 과 같은 호출)

파일은 v1 · run_assign 의 assignment.json 과 같은 형식이다 (``scopes.all.regionToSheet``,
id 는 축약 전). ``scopes.all`` 에 아래 메타가 더 있다.

    status        optimal (최적 증명) · feasible (해는 있으나 증명 안 됨, 근사 방법은 연결성을 어기지 않는 한
                  이것) · timeout (시간 안에 해를 못 찾음 — regionToSheet 가 비어 있다) ·
                  infeasible (local_vw 만 — 국소 탐색이 떠 있는 조각을 남겨 연결성 제약을 어긴 해.
                  regionToSheet 는 그 해 그대로라 지표는 잴 수 있지만 exact_conn_gap 과 갭을 내지 않는다)
    nFloating     local_vw 만. 그 해에서 프레임에 이어지지 않는 조각 수 (``local_search`` 의 n_floating).
                  0 보다 크면 status 가 infeasible
    bound         정수계획의 최선 하한 (최적성 갭 B 의 LB). 근사 방법은 null
    timeSec       그 K 하나를 푸는 데 든 시간 [s] (순환 처리 · 비용표 준비는 빼고)
    lambdaD       깊이 왜곡 계수 λ_d. 0 이면 깊이 왜곡을 목적에 넣지 않았다
    connectivity  연결성 (시트마다 프레임까지 이어짐) 을 제약으로 넣었는지
    maxGap        간격 상한 (인접 간선 sheet[v] − sheet[u] ≤ G) 을 제약으로 넣었는지. greedy · local ·
                  exact · exact_conn 은 false, exact_gap · exact_conn_gap · local_vw 는 true
    objective     푼 목적. violated_w (같은 시트 가림 w 합) · full (국소 탐색의 전체 비용)
    cost          그 목적의 값 (축약 그래프 기준). 받는 쪽 계산과 맞춰 보는 용도
    K             쓸 수 있던 시트 수

풀이 시간은 돌릴 때마다 달라지므로 같은 컴퓨터에서도 timeSec 은 다르다. 시트 맵은 결정적이다.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from datetime import date
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.graph.acyclic import contract_merge_groups
from paper_theater.graph.acyclic_ilp import resolve_cycles_with
from paper_theater.graph.assign_cost import assign_cost
from paper_theater.graph.assign_greedy import greedy_assign
from paper_theater.graph.assign_ilp import expand_sheet, timed_solve_assign
from paper_theater.graph.assign_local import SupportLength, local_search
from paper_theater.graph.assign_penalty import WidthPenalty
from paper_theater.graph.connectivity import contract_connectivity, frame_connectivity
from paper_theater.graph.ishikawa import solve_ishikawa
from paper_theater.io.assign_out import load_assign
from paper_theater.io.fixtures import load_fixture_v1
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.metrics.optimality_gap import optimality_gap

IN_DIR = CFG.data_out_dir / "assign_ilp"
OUT_DIR = CFG.data_out_dir / "compare"
SCOPE = "all"
CYCLES = "ilp"
METHODS = (
    "greedy",
    "local",
    "exact",
    "exact_conn",
    "exact_gap",
    "exact_conn_gap",
    "local_vw",
)
ENV_PACKAGES = ("numpy", "scipy", "networkx", "mip", "PyMaxflow")


def write_json(path: Path, doc: dict) -> None:
    text = json.dumps(doc, ensure_ascii=False, indent=2) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def compact(sheet: dict[int, int]) -> dict[int, int]:
    """빈 시트를 지워 0..n-1 로 다시 번호를 매긴다."""
    order = {s: i for i, s in enumerate(sorted(set(sheet.values())))}
    return {v: order[s] for v, s in sheet.items()}


def status_of(proven: bool, sheet) -> str:
    if sheet is None:
        return "timeout"
    return "optimal" if proven else "feasible"


def assignment_doc(image_id, method, sheet, resolved, groups, meta) -> dict:
    """축약 그래프의 시트 맵 (없으면 None) → v1 형식 문서."""
    full = {} if sheet is None else expand_sheet(resolved, groups, compact(sheet))
    entry = {
        "imageId": image_id,
        "method": method,
        "scope": SCOPE,
        "nSheets": len(set(full.values())),
        "cycleMethod": CYCLES,
        **meta,
        "regionToSheet": {str(v): full[v] for v in sorted(full)},
    }
    return {"imageId": image_id, "method": method, "scopes": {SCOPE: entry}}


def solve_local(g, K, labels, groups, conn):
    """``run_assign.build_image`` 의 K 하나 — 비용표 → Ishikawa → 국소 탐색 (full)."""
    support = SupportLength(labels, conn, groups)
    width = WidthPenalty(labels, groups)
    t0 = time.perf_counter()
    cost = assign_cost(g, K, SCOPE)
    start = solve_ishikawa(
        cost.unary,
        cost.order,
        same_sheet_penalty=cost.same_sheet_penalty,
        max_gap=cost.max_gap,
    )
    found = local_search(cost, start.sheet, mode="full", support=support, width=width)
    return found, time.perf_counter() - t0


def solve_local_vw(cost, conn):
    """``cost`` (violated_w 만의 비용표) 로 Ishikawa 시작해 → 국소 탐색 (connected). ``solve_local`` 과 같은 시작해 호출."""
    t0 = time.perf_counter()
    start = solve_ishikawa(
        cost.unary,
        cost.order,
        same_sheet_penalty=cost.same_sheet_penalty,
        max_gap=cost.max_gap,
    )
    found = local_search(cost, start.sheet, mode="connected", connectivity=conn)
    return found, time.perf_counter() - t0


def build_image(image_id: str, out_dir: Path = OUT_DIR, in_dir: Path = IN_DIR) -> dict:
    """한 장의 방법별 배정을 ``out_dir/<id>/`` 에 쓰고 manifest 에 넣을 기록을 돌려준다."""
    pipeline = load_assign(image_id, root=in_dir)
    if pipeline.cycle_method != CYCLES:
        raise SystemExit(
            f"{in_dir}: --cycles {pipeline.cycle_method} 로 만든 결과다. "
            "`python scripts/run_assign.py --cycles ilp` 를 먼저 돌린다"
        )
    fx = load_fixture_v1(image_id, SCOPE)
    resolved, res = resolve_cycles_with(CYCLES, fx.graph, SCOPE)
    groups = res.merge_groups
    g = contract_merge_groups(resolved, groups)
    conn = contract_connectivity(frame_connectivity(fx.graph, fx.labels), groups)
    K = pipeline.n_sheets  # 비교 기준: 파이프라인이 실제로 쓴 시트 수 (docs/compare.md)
    lam_d = CFG.optimization.depth_distortion_weight

    out = Path(out_dir) / image_id
    out.mkdir(parents=True, exist_ok=True)
    rec = {"K": K, "n_regions": len(fx.graph), "n_vertices_contracted": len(g)}

    def save(method, sheet, meta):
        doc = assignment_doc(image_id, method, sheet, resolved, groups, meta)
        write_json(out / f"assignment_{method}.json", doc)
        rec[method] = {k: meta[k] for k in ("status", "cost", "bound", "timeSec")}
        rec[method]["n_sheets"] = doc["scopes"][SCOPE]["nSheets"]

    # 그리디 — 최장 경로 수준을 K 장으로 접는다
    t0 = time.perf_counter()
    gr = greedy_assign(g, SCOPE, k_max=K)
    t_greedy = time.perf_counter() - t0
    save(
        "greedy",
        gr.sheet,
        {
            "status": "feasible",
            "bound": None,
            "timeSec": t_greedy,
            "lambdaD": 0.0,
            "connectivity": False,
            "maxGap": False,
            "objective": "violated_w",
            "cost": gr.violated_w,
            "K": K,
        },
    )

    # 국소 탐색 — 파이프라인의 K (비용표 열 수) 그대로. run_assign 결과와 같은 해여야 한다
    found, t_local = solve_local(g, pipeline.K, fx.labels, groups, conn)
    local_full = expand_sheet(resolved, groups, compact(found.sheet))
    if local_full != pipeline.sheet:
        raise SystemExit(
            f"{image_id}: 국소 탐색 해가 {in_dir} 의 결과와 다르다 — run_assign.py 를 다시 돌린다"
        )
    save(
        "local",
        found.sheet,
        {
            "status": "feasible",
            "bound": None,
            "timeSec": t_local,
            "lambdaD": lam_d,
            "connectivity": False,
            "maxGap": False,
            "objective": "full",
            "cost": found.total,
            "K": pipeline.K,
        },
    )

    # 정수계획 — 같은 K, 같은 목적 (violated_w). 연결성 없이 / 있게
    for method, connectivity in (("exact", None), ("exact_conn", conn)):
        ex, t1, t2 = timed_solve_assign(
            g, K, SCOPE, connectivity=connectivity, max_vertices=len(g)
        )
        save(
            method,
            ex.sheet,
            {
                "status": status_of(ex.proven, ex.sheet),
                "bound": ex.lower_bound,
                "timeSec": t1 + t2,
                "lambdaD": 0.0,
                "connectivity": connectivity is not None,
                "maxGap": False,
                "objective": "violated_w",
                "cost": ex.cost if ex.sheet is not None else None,
                "K": K,
            },
        )
        if method == "exact":
            gap = optimality_gap(gr.violated_w, ex, image_id)
            rec["gap_greedy_vs_exact"] = {"main_b": gap.main_b, "ref_a": gap.ref_a}

    # 간격 상한을 넣은 비교 (docs/compare.md §8). 위 네 방법과 따로 둔다 — 그 결과는 바뀌지 않는다.
    # 비용표는 violated_w 만 (λ_d = 0, λ_s = 0). max_gap 은 비용표의 것 (gap_limits(g), 가중치와 무관)
    vw = assign_cost(g, K, SCOPE, weight=0.0, seam_weight=0.0)
    for method, connectivity in (("exact_gap", None), ("exact_conn_gap", conn)):
        ex, t1, t2 = timed_solve_assign(
            g,
            K,
            SCOPE,
            max_gap=vw.max_gap,
            connectivity=connectivity,
            max_vertices=len(g),
        )
        save(
            method,
            ex.sheet,
            {
                "status": status_of(ex.proven, ex.sheet),
                "bound": ex.lower_bound,
                "timeSec": t1 + t2,
                "lambdaD": 0.0,
                "connectivity": connectivity is not None,
                "maxGap": True,
                "objective": "violated_w",
                "cost": ex.cost if ex.sheet is not None else None,
                "K": K,
            },
        )
        if method == "exact_conn_gap":
            exact_conn_gap = ex

    # 국소 탐색 connected — exact_conn_gap 과 같은 K · 목적 (violated_w) · 제약 (순서 · 간격 상한 · 연결성)
    found, t_vw = solve_local_vw(vw, conn)
    save(
        "local_vw",
        found.sheet,
        {
            # 떠 있는 조각이 남으면 연결성 제약을 어긴 해다 (시트 맵은 그대로 싣는다)
            "status": "infeasible" if found.n_floating > 0 else "feasible",
            "nFloating": found.n_floating,
            "bound": None,
            "timeSec": t_vw,
            "lambdaD": 0.0,
            "connectivity": True,
            "maxGap": True,
            "objective": "violated_w",
            "cost": vw.pair_cost(found.sheet),
            "K": K,
        },
    )
    # 떠 있는 조각이 남으면 그 해는 연결성 제약을 어겨 exact_conn_gap 의 실행 가능 영역 밖이다 (status infeasible)
    rec["local_vw"]["n_floating"] = found.n_floating
    if found.n_floating > 0:  # 실행 가능 영역 밖의 해 — 갭이 정의되지 않는다 (LB ≤ C 여도)
        rec["gap_local_vw_vs_exact_conn_gap"] = {
            "main_b": None,
            "ref_a": None,
            "error": f"local_vw infeasible: 떠 있는 조각 {found.n_floating}",
        }
        return rec
    try:
        gap = optimality_gap(rec["local_vw"]["cost"], exact_conn_gap, image_id)
        rec["gap_local_vw_vs_exact_conn_gap"] = {"main_b": gap.main_b, "ref_a": gap.ref_a}
    except ValueError as e:  # LB > C — 근사 해가 제약 밖 (떠 있는 조각) 일 때 날 수 있다
        rec["gap_local_vw_vs_exact_conn_gap"] = {"main_b": None, "ref_a": None, "error": str(e)}
    return rec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="시트 배정 방법별 배정 파일")
    parser.add_argument("ids", nargs="*", help="이 장들만 (기본: 판정 표본 10 장)")
    args = parser.parse_args(argv)
    unknown = [i for i in args.ids if i not in JUDGED_SAMPLE]
    if unknown:
        raise SystemExit(f"표본에 없는 id: {unknown}")
    if not (IN_DIR / "manifest.json").exists():
        raise SystemExit(
            f"{IN_DIR} 가 없다. 먼저 `python scripts/run_assign.py --cycles ilp` 를 돌린다"
        )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = OUT_DIR / "manifest.json"
    images = {}
    if (
        args.ids and manifest_path.exists()
    ):  # 일부만 다시 만들 때는 나머지를 그대로 둔다
        images = json.loads(manifest_path.read_text(encoding="utf-8"))["images"]
    for image_id in args.ids or JUDGED_SAMPLE:
        r = images[image_id] = build_image(image_id)
        print(
            f"{image_id}: K {r['K']} · 그리디 {r['greedy']['cost']:.1f} · "
            f"정수계획 {r['exact']['cost']:.1f} ({r['exact']['status']}, {r['exact']['timeSec']:.1f}s) · "
            f"연결성 {r['exact_conn']['cost']} ({r['exact_conn']['status']}) · "
            f"갭 B {r['gap_greedy_vs_exact']['main_b']:.3f} | 간격 상한: "
            f"정수계획 {r['exact_gap']['cost']} ({r['exact_gap']['status']}) · "
            f"연결성 {r['exact_conn_gap']['cost']} ({r['exact_conn_gap']['status']}) · "
            f"국소 vw {r['local_vw']['cost']:.1f} (조각 {r['local_vw']['n_floating']}) · "
            f"갭 B {r['gap_local_vw_vs_exact_conn_gap']['main_b']}",
            flush=True,
        )

    o = CFG.optimization
    manifest = {
        "issue": "#131",
        "created": date.today().isoformat(),
        "basis": "docs/compare.md",
        "input": "data/out/assign_ilp (run_assign.py --cycles ilp) · tests/fixtures/v1",
        "scope": SCOPE,
        "cycle_method": CYCLES,
        "methods": list(METHODS),
        "K_rule": "파이프라인 (국소 탐색) 이 실제로 쓴 시트 수. 국소 탐색만 파이프라인의 K (비용표 열 수)",
        "config": {
            "depth_distortion_weight": o.depth_distortion_weight,
            "support_weight": o.support_weight,
            "min_width_weight": o.min_width_weight,
            "min_sheet_width_mm": o.min_sheet_width_mm,
            "exact_solve_timeout_s": o.exact_solve_timeout_s,
            "exact_solve_threads": o.exact_solve_threads,
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.system(),
            **{name: metadata.version(name) for name in ENV_PACKAGES},
        },
        "images": {i: images[i] for i in JUDGED_SAMPLE if i in images},
    }
    write_json(manifest_path, manifest)
    print(f"→ {manifest_path.relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

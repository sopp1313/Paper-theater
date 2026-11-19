#!/usr/bin/env python
"""파레토 스윕 (사전등록 E7, 이슈 #198) — 정수계획 λ_d × 연결성 × K 스윕과 구간 DP 점.

    python scripts/run_pareto.py                                   확인용 70장 (주 표본)
    python scripts/run_pareto.py --sample judged10 --time-only     시간 파일럿 (지표는 화면에 내지 않는다)
    python scripts/run_pareto.py --ids p054_portrait_cc0,p035_object_cc0
    python scripts/run_pareto.py --k-offsets 0                     K = m* 만 (사진당 16 풀이)

집계 (H7-a · H7-b 판정, 경계) 는 이 스크립트가 하지 않는다 — rows.csv 를 집계 스크립트가 읽는다.

입력 (분할 · 깊이는 다시 돌리지 않는다. SAM ``default`` 만)
    ``data/out/default/<id>/labels.npy`` (병합 전) · ``data/out/_shared/<id>/depth.npz``
        — ``run_assign_batch.load_inputs`` 그대로 (라벨의 SAM 설정 검사 포함).
    ``data/out/assign_batch/rows.csv`` (E2) — ``sam_preset = default``, ``method = greedy`` 행의
        ``n_used`` 가 기준 시트 수 m*. 그 행이 없거나 ``status ≠ ok`` 면 그 사진은 실패로 남긴다.

그래프 (E2 그리디 경로와 같은 함수 · 같은 순서, ``run_assign_batch.run_one`` 의 앞 세 단계)
    merge    pixel.merge.merge_regions(labels, depth, CFG.pixel.merge_depth_range_tau)
    graph    graph.from_relation.graph_from_labels
    cycles   stages.resolve_stage(method="greedy", split=False)   — acyclic.resolve_cycles (scope all)
                                                                  → contract_merge_groups
    준비     연결성 contract_connectivity(frame_connectivity(graph, labels), groups),
             분절 쌍 seam_pairs(resolved, groups), SupportLength(labels, conn, groups)
             — ``stages.solve_assignment_curve`` 와 같은 인자

한 사진의 점 (사전등록 E7 「3. 비교 조건」)
    ilp          λ_d ∈ LAMBDAS × 연결성 {0, 1} × K ∈ {m* + o | o ∈ --k-offsets}
                 목적 = 같은 시트 가림 w 합 + depth_unary(g, K, weight=λ_d) + 분절 (λ_s = CFG 기본)
                 — ``assign_cost(g, K, "all", weight=λ_d, seams=…)`` 의 unary · max_gap · seam_penalty
                 (각각 ``depth_unary(g, K, weight=λ_d)`` · ``gap_limits(g)`` · λ_s × seam_pairs, 파이프라인과 같다)
                 제약 = 순서 (scope all) · max_gap · 연결성 (켬일 때)
                 풀이 = ``assign_ilp.timed_solve_assign`` (CBC 1 스레드 · 시드 고정은 CFG.optimization),
                 풀이당 시간 한도 --time-limit (1 · 2 단계 합)
    interval_dp  ``solve_interval_dp(g, m*, "all", cost="depth_var")`` 한 번. lambda_d 는 빈 칸,
                 connectivity 0, K = m*

지표 — 어느 그래프로 재는가
    모든 점의 시트 맵을 ``expand_sheet(resolved, groups, compact_sheets(sheet))`` 로 원래 영역에
    펼친 뒤 (최종 시트 맵), **축약 그래프 g** 의 정점으로 읽어 잰다 (병합 그룹 구성원은 대표와 같은
    시트라 손실이 없다). 근거:
      - ``violated_w``: 축약 전 ``resolved`` 에는 병합 그룹 안의 순환 간선이 살아 있어, 그룹이 늘 한
        시트라 그 w 가 모든 점에 상수로 더해진다. 그 비용은 순환 처리가 ``merge_cost`` 로 이미 센다
        (``assign_ilp`` 모듈 설명 「입력」 — 이중 계산). g 에서 재면 정수계획의 가림 항과 같은 양이다.
      - ``depth_var``: 구간 DP 를 g 에서 푼다 (``assign_cost.sheet_centers`` 도 g). g 에서 재야 구간
        DP 점의 ``depth_var`` 가 DP 비용과 같고 (E7 1절 「깊이 쪽 끝점」 명제), 「구간 DP depth_var ×
        1.1」 문턱이 그룹 안 흩어짐 상수에 흔들리지 않는다 (``depth_unary`` 도 그 상수를 뺀다).
      - ``n_floating``: E2 는 ``local_search`` 가 축약 id 시트 맵에 ``SupportLength(labels, conn,
        groups).n_floating`` 을 쓴다 (``stages.solve_assignment_curve`` · ``assign_local``). 같은 객체 ·
        같은 축약 id 로 잰다.
      - ``docs/compare.md`` 의 지표 (``scripts/run_compare_metrics.measure``) 도 축약 그래프에서 잰다.
    ``n_used`` = 빈 시트를 뺀 실제 시트 수 (E2 의 ``n_used`` 와 같은 정의).

출력 — ``data/out/<--out-name>/`` (기본 ``pareto``, --time-only 면 ``pareto_pilot``. 커밋하지 않는다)
    rows.csv   한 점 = 한 줄. 열은 ``COLUMNS``. 해가 없으면 지표 칸은 비운다.
               사진 단위 실패 (m* 없음 · 입력 · 그래프) 는 method 등 키 칸이 빈 한 줄.
    run.log    진행 기록과 실패한 줄의 traceback

status
    ok                최적 증명 (구간 DP 는 늘 ok)
    timeout_feasible  시간 한도 안에 해는 찾았으나 증명 못 함 (지표는 그 해로)
    timeout_nosol     시간 한도 안에 해 없음 — 연결성 켬에서 연결된 해에 못 이른 경우 포함.
                      lower_bound 는 유효
    infeasible        연결성 켬인데 어떤 배정으로도 프레임에 이어질 수 없는 영역이 있음
                      (``connectivity.unreachable``) — 풀지 않는다
    failed            실행 실패. error 에 한 줄, traceback 은 run.log

열 메모
    proven · lower_bound · objective   ``ExactSolveResult`` 의 proven · lower_bound · cost (축약 그래프
                                       목적값: 가림 + 깊이 + 분절). 구간 DP 는 proven · lower_bound 를
                                       비우고 objective 에 DP 비용 (= depth_var)
    solve_s     정수계획 1 · 2 단계 풀이 시간 합 (``timed_solve_assign`` 의 t1 + t2. 비용표 준비는 뺀다).
                구간 DP 는 그 호출 시간
    n_vertices  축약 그래프 g 의 정점 수 (모든 점이 같은 그래프)

정점 수 상한 — 정수계획은 ``max_vertices = len(g)`` 로 부른다. ``CFG.optimization.exact_solve_max_vertices``
(60) 를 그대로 쓰면 그보다 큰 사진은 풀지 않고 「해 없음」 이 되는데, E7 은 시간 한도 (60 s) 만
정했다 (``run_compare.py`` 와 같은 처리).

이어 돌리기 — 키 (image_id, method, lambda_d, connectivity, K) 로 rows.csv 에 이미 있는 줄은 건너뛴다.
``failed`` 줄만 다시 돈다 (``run_assign_batch.todo`` 와 같은 규칙. 새 결과로 바꾼다). 한 줄 끝날
때마다 rows.csv 를 통째로 다시 쓴다. 기존 파일의 열이 지금 스크립트와 다르면 멈춘다.

병렬로 돌리지 않는다 — solve_s 가 오염된다.
"""

from __future__ import annotations

import argparse
import csv
import functools
import importlib.util
import logging
import sys
import time
import traceback
from pathlib import Path
from typing import Any, NamedTuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

OUT_NAME = "pareto"
PILOT_NAME = "pareto_pilot"
PRESET = "default"
SCOPE = "all"
LAMBDAS = (0.0, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0)
"""λ_d 스윕 (E7 「3. 비교 조건」, 0.1 이 파이프라인 기본값)."""
SAMPLES = ("confirm70", "judged10", "all")
CONFIRM_N = 70
"""시간 파일럿의 외삽 대상 (확인용 70장)."""

KEY = ("image_id", "method", "lambda_d", "connectivity", "K")
COLUMNS = [
    "image_id", "category", "sample", "m_star", "method", "lambda_d", "connectivity", "K",
    "status", "proven", "lower_bound", "objective", "n_used",
    "violated_w", "depth_var", "n_floating", "solve_s", "n_vertices", "error",
]
METRICS = ("n_used", "violated_w", "depth_var", "n_floating")
"""해가 없으면 비우는 지표 칸."""

log = logging.getLogger("pareto")


@functools.cache
def _batch():
    """``scripts/run_assign_batch.py`` (E2) — 입력 읽기 · 표본 · CSV 도구를 같이 쓴다."""
    spec = importlib.util.spec_from_file_location(
        "run_assign_batch", ROOT / "scripts" / "run_assign_batch.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _setup_log(path: Path, *, console: bool) -> None:
    """run.log (+ console 이면 표준 오류). 같은 프로세스에서 다시 부르면 앞 핸들러를 닫는다."""
    for h in list(log.handlers):
        h.close()
        log.removeHandler(h)
    log.propagate = False
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    log.setLevel(logging.INFO)
    handlers: list[logging.Handler] = [logging.FileHandler(path, encoding="utf-8")]
    if console:
        handlers.append(logging.StreamHandler())
    for h in handlers:
        h.setFormatter(fmt)
        log.addHandler(h)


def _close_log() -> None:
    for h in list(log.handlers):
        h.close()
        log.removeHandler(h)


def fmt_lambda(x: float) -> str:
    """λ_d 를 키 · CSV 에 쓰는 문자열 (``0.01`` · ``1`` · ``10``). 이어 돌리기의 키 비교가 이 형식이다."""
    return f"{float(x):g}"


def one_line(e: BaseException) -> str:
    msg = " ".join(str(e).split())
    return f"{type(e).__name__}: {msg}"[:300]


# ---------------------------------------------------------------------------
# 기준 시트 수 m*
# ---------------------------------------------------------------------------


def m_star_table(path: Path) -> dict[str, int | str]:
    """E2 rows.csv → ``{image_id: m*}``. 쓸 수 없는 사진은 값이 오류 문자열.

    ``sam_preset = default`` · ``method = greedy`` 행의 ``n_used`` (E7 「2. 표본」). 행이 없는 사진은
    결과에 없다 (부르는 쪽이 「없음」 으로 처리).
    """
    if not path.exists():
        raise SystemExit(f"{path} 가 없다 — E2 (scripts/run_assign_batch.py) 결과가 필요하다")
    out: dict[str, int | str] = {}
    with path.open(encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            if r.get("sam_preset") != PRESET or r.get("method") != "greedy":
                continue
            iid = r["image_id"]
            if r.get("status") != "ok":
                out[iid] = f"E2 행 status = {r.get('status')!r}"
            elif not r.get("n_used"):
                out[iid] = "E2 행 n_used 가 비었다"
            else:
                out[iid] = int(float(r["n_used"]))
    return out


# ---------------------------------------------------------------------------
# 한 사진 준비 · 한 점 풀이
# ---------------------------------------------------------------------------


class Prepared(NamedTuple):
    """한 사진의 그래프와 지표 도구. 모든 점이 이것 하나를 쓴다.

    (스크립트를 ``spec_from_file_location`` 으로 읽어도 되게 dataclass 대신 NamedTuple.)
    """

    g: Any
    """축약 그래프 (풀이 · 지표)."""
    resolved: Any
    """순환을 푼 축약 전 그래프 (``expand_sheet``)."""
    groups: Any
    conn: Any
    """축약 그래프의 연결성."""
    seams: dict
    """``seam_pairs(resolved, groups)`` (축약 id)."""
    support: Any
    """``SupportLength(labels, conn, groups)`` — n_floating."""


def prepare(labels, depth, image_id: str) -> Prepared:
    """E2 그리디 경로 (``run_assign_batch.run_one`` 의 merge · graph · cycles) 와
    ``stages.solve_assignment_curve`` 의 준비 단계를 그대로 따른다."""
    from paper_theater.config import CFG
    from paper_theater.graph.assign_cost import seam_pairs
    from paper_theater.graph.assign_local import SupportLength
    from paper_theater.graph.connectivity import contract_connectivity, frame_connectivity
    from paper_theater.graph.from_relation import graph_from_labels
    from paper_theater.pixel.merge import merge_regions
    from paper_theater.stages import resolve_stage

    m = merge_regions(labels, depth, CFG.pixel.merge_depth_range_tau)
    g = graph_from_labels(m.labels, depth, image_id=image_id)
    st = resolve_stage(g, m.labels, depth, split=False, method="greedy", time_limit_s=None)
    groups = st.merge_groups
    conn = contract_connectivity(frame_connectivity(st.graph, st.labels), groups)
    return Prepared(
        g=st.contracted,
        resolved=st.resolved,
        groups=groups,
        conn=conn,
        seams=seam_pairs(st.resolved, groups),
        support=SupportLength(st.labels, conn, groups),
    )


def measure(p: Prepared, sheet: dict[int, int]) -> dict[str, Any]:
    """축약 id 시트 맵 → 지표. 최종 시트 맵 (펼친 것) 을 축약 그래프 정점으로 읽어 잰다 (모듈 설명)."""
    from paper_theater.baselines.interval_dp import interval_cost
    from paper_theater.graph.assign_cost import compact_sheets
    from paper_theater.graph.assign_ilp import expand_sheet

    full = expand_sheet(p.resolved, p.groups, compact_sheets(sheet))
    s = {v.region_id: full[v.region_id] for v in p.g.vertices}
    return {
        "n_used": len(set(s.values())),
        "violated_w": interval_cost(p.g, s, SCOPE, "violated_w"),
        "depth_var": interval_cost(p.g, s, SCOPE, "depth_var"),
        "n_floating": p.support.n_floating(s),
    }


def solve_ilp_point(
    p: Prepared, K: int, lam: float, connectivity: bool, time_limit_s: float
) -> dict[str, Any]:
    """정수계획 한 점 → 지표 · 상태 칸."""
    from paper_theater.graph.assign_cost import assign_cost
    from paper_theater.graph.assign_ilp import timed_solve_assign
    from paper_theater.graph.connectivity import unreachable

    blank = dict.fromkeys(METRICS, "")
    if connectivity and unreachable(p.conn):
        return {
            "status": "infeasible", "proven": 0, "lower_bound": "", "objective": "",
            "solve_s": 0.0, **blank,
        }
    cost = assign_cost(p.g, K, SCOPE, weight=lam, seams=p.seams)
    res, t1, t2 = timed_solve_assign(
        p.g,
        K,
        SCOPE,
        unary=cost.unary,
        max_gap=cost.max_gap,
        seam=cost.seam_penalty,
        connectivity=p.conn if connectivity else None,
        time_limit_s=time_limit_s,
        max_vertices=len(p.g),
    )
    row = {
        "proven": int(res.proven),
        "lower_bound": res.lower_bound,
        "solve_s": round(t1 + t2, 3),
    }
    if res.sheet is None:
        return {**row, "status": "timeout_nosol", "objective": "", **blank}
    return {
        **row,
        "status": "ok" if res.proven else "timeout_feasible",
        "objective": res.cost,
        **measure(p, res.sheet),
    }


def solve_dp_point(p: Prepared, m_star: int) -> dict[str, Any]:
    """구간 DP 한 점 (``cost="depth_var"``, 시트 상한 m*)."""
    from paper_theater.baselines.interval_dp import solve_interval_dp

    t = time.perf_counter()
    dp = solve_interval_dp(p.g, m_star, SCOPE, cost="depth_var")
    solve_s = time.perf_counter() - t
    return {
        "status": "ok",
        "proven": "",
        "lower_bound": "",
        "objective": dp.cost,
        "solve_s": round(solve_s, 3),
        **measure(p, dp.sheet),
    }


def point_keys(
    image_id: str, m_star: int, lambdas, k_offsets
) -> list[tuple[str, str, str, str, str]]:
    """한 사진의 점 키 (CSV 문자열). 정수계획 (K → 연결성 → λ_d 순) 다음에 구간 DP."""
    keys = [
        (image_id, "ilp", fmt_lambda(lam), str(c), str(m_star + o))
        for o in k_offsets
        for c in (0, 1)
        for lam in lambdas
    ]
    keys.append((image_id, "interval_dp", "", "0", str(m_star)))
    return keys


# ---------------------------------------------------------------------------
# 이어 돌리기
# ---------------------------------------------------------------------------


def _key(r: dict) -> tuple[str, ...]:
    return tuple(str(r[k]) for k in KEY)


def todo(keys: list[tuple], rows: list[dict]) -> list[tuple]:
    """돌릴 키. 이미 있는 줄은 빼고 ``failed`` 줄은 다시 돈다."""
    done = {_key(r) for r in rows if r["status"] != "failed"}
    return [k for k in keys if k not in done]


def put(rows: list[dict], row: dict) -> list[dict]:
    """같은 키 줄을 ``row`` 로 바꾼다 (없으면 덧붙인다). 새 목록."""
    k = _key(row)
    return [r for r in rows if _key(r) != k] + [row]


def photo_key(image_id: str) -> tuple[str, ...]:
    """사진 단위 실패 줄의 키 (method 등이 빈 칸)."""
    return (image_id, "", "", "", "")


# ---------------------------------------------------------------------------
# 시간 파일럿 출력
# ---------------------------------------------------------------------------


def _time_report(rows: list[dict], ids: list[str], sample_of) -> list[str]:
    """사진별 · 전체 풀이 시간 합과 확인용 70장 예상 시간. 지표 값은 넣지 않는다."""
    lines, per = [], {}
    for iid in ids:
        mine = [r for r in rows if r["image_id"] == iid and r["method"]]
        failed_photo = any(
            r["image_id"] == iid and not r["method"] and r["status"] == "failed" for r in rows
        )
        if failed_photo or not mine:
            lines.append(f"{iid} ({sample_of(iid)}): 실패 — run.log")
            continue
        total = sum(float(r["solve_s"] or 0.0) for r in mine)
        n_fail = sum(r["status"] == "failed" for r in mine)
        per[iid] = total
        extra = f", 실패 {n_fail}점" if n_fail else ""
        lines.append(f"{iid} ({sample_of(iid)}): 풀이 {total:.1f} s ({len(mine)}점{extra})")
    grand = sum(per.values())
    lines.append(f"전체 풀이 시간 합: {grand:.1f} s ({grand / 3600:.2f} h, {len(per)}장)")
    judged = [t for iid, t in per.items() if sample_of(iid) == "judged10"]
    if judged:
        mean = sum(judged) / len(judged)
        est = mean * CONFIRM_N
        lines.append(
            f"확인용 {CONFIRM_N}장 예상 시간 = 판정 {len(judged)}장 평균 {mean:.1f} s × {CONFIRM_N}"
            f" = {est:.0f} s ({est / 3600:.2f} h)"
        )
    else:
        lines.append(f"확인용 {CONFIRM_N}장 예상 시간: 판정 10장 사진이 없어 내지 않는다")
    return lines


# ---------------------------------------------------------------------------


def _parse_floats(text: str, name: str, ap) -> list[float]:
    try:
        return [float(x) for x in text.split(",") if x.strip()]
    except ValueError:
        ap.error(f"{name} 는 쉼표로 구분한 수: {text!r}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--ids", default=None, help="쉼표로 구분한 image_id 만 (기본 data/raw 전체에서 --sample)")
    ap.add_argument(
        "--sample",
        choices=SAMPLES,
        default=None,
        help="표본 (기본 confirm70). --ids 를 주면 이 옵션을 줬을 때만 거른다",
    )
    ap.add_argument("--out-name", default=None, help=f"산출 폴더 이름 (기본 {OUT_NAME}, --time-only 면 {PILOT_NAME})")
    ap.add_argument("--time-limit", type=float, default=60.0, help="풀이당 시간 한도 [s] (기본 60)")
    ap.add_argument("--k-offsets", default="0,1", help="K = m* + o 의 o 목록 (쉼표, 기본 0,1)")
    ap.add_argument(
        "--time-only",
        action="store_true",
        help="시간 파일럿: 화면에는 사진별 · 전체 풀이 시간과 70장 예상 시간만 낸다",
    )
    ap.add_argument(
        "--lambdas",
        default=",".join(fmt_lambda(x) for x in LAMBDAS),
        help="λ_d 목록 (쉼표, 기본 E7 의 8단계). 테스트 · 점검용 — 본 실행에서는 바꾸지 않는다",
    )
    ap.add_argument("--out-root", default=None, help="입력 · 산출 루트 (기본 data/out)")
    ap.add_argument(
        "--e2-rows", default=None, help="E2 rows.csv (기본 <out-root>/assign_batch/rows.csv)"
    )
    args = ap.parse_args(argv)

    from paper_theater.config import CFG
    from paper_theater.io.sources import load_categories

    B = _batch()
    lambdas = _parse_floats(args.lambdas, "--lambdas", ap)
    if not lambdas or any(x < 0 for x in lambdas):
        ap.error("--lambdas 는 0 이상의 수가 하나 이상")
    offsets = [int(x) for x in _parse_floats(args.k_offsets, "--k-offsets", ap)]
    if not offsets or any(o < 0 for o in offsets):
        ap.error("--k-offsets 는 0 이상의 정수가 하나 이상")
    offsets = list(dict.fromkeys(offsets))
    if not args.time_limit > 0:
        ap.error("--time-limit 는 양수")

    out_root = Path(args.out_root) if args.out_root else CFG.data_out_dir
    out_name = args.out_name or (PILOT_NAME if args.time_only else OUT_NAME)
    dst = out_root / out_name
    dst.mkdir(parents=True, exist_ok=True)
    rows_path = dst / "rows.csv"
    rows = B.read_csv(rows_path, COLUMNS)
    e2_path = Path(args.e2_rows) if args.e2_rows else out_root / "assign_batch" / "rows.csv"
    m_stars = m_star_table(e2_path)

    if args.ids:
        ids = list(dict.fromkeys(x.strip() for x in args.ids.split(",") if x.strip()))
        sample = args.sample or "all"
    else:
        ids = B._image_ids(CFG.data_raw_dir)
        sample = args.sample or "confirm70"
    if sample != "all":
        ids = [i for i in ids if B.sample_of(i) == sample]
    categories = load_categories(CFG.data_raw_dir)

    _setup_log(dst / "run.log", console=not args.time_only)
    log.info(
        f"=== 시작: {len(ids)}장 ({sample}), λ_d {[fmt_lambda(x) for x in lambdas]},"
        f" K = m* + {offsets}, 시간 한도 {args.time_limit}s, 산출 {dst.as_posix()}"
        f"{' (시간 파일럿)' if args.time_only else ''}"
    )

    def save() -> None:
        B.write_csv(rows_path, COLUMNS, rows)

    n_new = 0
    try:
        for n, iid in enumerate(ids, 1):
            base = {"image_id": iid, "category": categories.get(iid, ""), "sample": B.sample_of(iid)}
            head = f"[{n}/{len(ids)}] {iid}"
            ms = m_stars.get(iid, "E2 rows.csv 에 default · greedy 행이 없다")
            if isinstance(ms, str):
                row = {**base, **dict(zip(KEY, photo_key(iid))), "status": "failed",
                       "error": f"m* 없음: {ms}"}
                rows = put(rows, row)
                save()
                n_new += 1
                log.error(f"{head}: 실패 — m* 없음 ({ms})")
                continue
            keys = point_keys(iid, ms, lambdas, offsets)
            plan = todo(keys, rows)
            if not plan:
                log.info(f"{head}: m* {ms} — 할 일 없음 ({len(keys)}점 모두 있음)")
                continue
            log.info(f"{head}: m* {ms} — {len(keys)}점 중 할 일 {len(plan)}")
            try:
                labels, depth = B.load_inputs(out_root, PRESET, iid)
                p = prepare(labels, depth, iid)
            except Exception as e:
                row = {**base, **dict(zip(KEY, photo_key(iid))), "m_star": ms,
                       "status": "failed", "error": f"준비 실패: {one_line(e)}"}
                rows = put(rows, row)
                save()
                n_new += 1
                log.error(f"{head}: 준비 실패 {one_line(e)}\n{traceback.format_exc()}")
                continue
            # 준비가 됐으면 앞서 남긴 사진 단위 실패 줄은 지운다
            rows = [r for r in rows if _key(r) != photo_key(iid)]
            for j, key in enumerate(plan, 1):
                _, method, lam, conn, K = key
                row = {**base, **dict(zip(KEY, key)), "m_star": ms, "n_vertices": len(p.g),
                       "error": ""}
                tag = (
                    f"{head} ({j}/{len(plan)}) {method}"
                    + (f" λ_d={lam} conn={conn}" if method == "ilp" else "")
                    + f" K={K}"
                )
                try:
                    if method == "ilp":
                        got = solve_ilp_point(p, int(K), float(lam), conn == "1", args.time_limit)
                    else:
                        got = solve_dp_point(p, ms)
                except Exception as e:
                    row.update(status="failed", error=one_line(e))
                    log.error(f"{tag}: 실패 {one_line(e)}\n{traceback.format_exc()}")
                else:
                    row.update(got)
                    log.info(
                        f"{tag}: {row['status']}"
                        + (f" · 증명 {row['proven']}" if row["proven"] != "" else "")
                        + f" · {row['solve_s']:.2f}s"
                    )
                rows = put(rows, row)
                save()
                n_new += 1
    finally:
        wanted = set(ids)
        failed = [r for r in rows if r["image_id"] in wanted and r["status"] == "failed"]
        log.info(
            f"=== 끝: 새로 쓴 줄 {n_new}, rows.csv {len(rows)}줄, 이번 범위 실패 {len(failed)}줄"
            f" -> {rows_path.as_posix()}"
        )
        if args.time_only:
            for line in _time_report(rows, ids, B.sample_of):
                print(line, flush=True)
        _close_log()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

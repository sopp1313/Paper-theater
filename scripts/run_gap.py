#!/usr/bin/env python
"""사전등록 E1 — 시트 배정 최적성 갭 (connected 국소 탐색 대 정수계획 + 연결성, #181).

    python scripts/build_fixtures_v3.py          # 먼저 (20 분쯤) — 입력 · 장별 K
    python scripts/run_gap.py                    # 판정 10 장
    python scripts/run_gap.py --ids p054_portrait_cc0,p035_object_cc0
    python scripts/run_gap.py --summary-only     # gap.csv 에서 summary.json 만 다시

기준은 ``docs/preregistration.md`` 「E1 — 시트 배정 최적성 갭」. 두 방법이 **같은 K · 같은 목적 ·
같은 제약**을 푼다.

입력 — ``data/out/fixtures_v3`` (``io.fixtures.load_fixture_v3``, 순환 처리 정확해 · scope ``all``).
K 는 그 manifest 의 장별 ``K`` (파이프라인이 고른 K, 비용표 열 수).

한 장 처리 (:func:`run_image` → :func:`solve_pair`)
    1. 준비 — ``stages.solve_assignment_curve`` 와 같다. 축약 그래프
       ``contract_merge_groups(fx.resolved, fx.merge_groups)``, 연결성
       ``contract_connectivity(frame_connectivity(fx.graph, fx.labels), groups)``, 분절 쌍
       ``seam_pairs(fx.resolved, groups)`` (축약 전에 센다), ``cost = assign_cost(축약, K, "all", seams=)``.
    2. 근사 — 파이프라인과 같은 Ishikawa 시작해 → ``local_search(mode="connected")``. ``C_g`` 는 그 ``cost``.
    3. 정수계획 — ``solve_assign(축약, K, "all", unary=cost.unary, max_gap=cost.max_gap,
       seam=cost.seam_penalty, connectivity=연결성, time_limit_s=)``. 정점 상한은
       ``CFG.optimization.exact_solve_max_vertices``.
    4. 일관성 확인 — 두 풀이가 같은 목적 · 제약인지 해에서 다시 센다 (``check_*`` 열).
       근사 해: ``cost.total == C_g``, 순서 · 간격 상한 (``assign_local.violations``), 연결성
       (``find_unanchored``). 정수계획 해 (있으면): ``cost.total ≈ ExactSolveResult.cost``, 순서 · 간격
       상한, 연결성. 어긋나면 갭 요약에서 뺀다 (아래 「제외」).
    5. 갭 — ``metrics.optimality_gap(C_g, exact, id)`` 의 B · A. ``LB > C_g`` 라 그 함수가 거부하면
       ``inconsistent`` (E1 「6. 제외 기준」 — 원인을 찾기 전에는 쓰지 않는다).

제외 (``excluded`` 열, :func:`exclusion` — 위에서부터 먼저 맞는 것)
    over_cap       정점 수가 상한을 넘어 정수계획을 시도하지 않았다 (``cost = inf``). id 와 정점 수를 적는다
    ls_infeasible  확인 실패가 ``check_ls_connected`` 하나뿐 (``LB > C_g`` 여부와 무관) — 근사 해가 연결성만
                   어겨 정수계획의 실행 가능 영역 밖이라 C_g 를 같은 조건의 값으로 볼 수 없다.
                   summary 의 ``ls_infeasible_ids``
    inconsistent   ``LB > C_g`` 인데 근사 해가 연결성을 지켰거나 다른 확인도 실패, 또는 그 밖의 확인 실패
                   (두 풀이의 목적 · 제약이 다르다는 뜻)
    ``excluded`` 는 같은 줄의 다른 열에서 정해진다. 규칙이 바뀐 뒤 옛 gap.csv 를 읽으면 다시 매겨 쓴다
    (:func:`reclassify`, ``--summary-only`` 에서도).
    실행 실패는 ``status = failed`` 와 ``error``. 시간 안에 연결된 해를 못 찾은 장 (상한 이내인데
    ``cost = inf``) 은 하한이 유효해 B 에는 남는다 (A 에서는 미증명으로 빠진다). summary 의
    ``no_solution_ids`` 에 적는다.

시간 — ``ls_s`` 는 Ishikawa 시작해 + 국소 탐색, ``ilp_s`` 는 ``solve_assign`` 한 번 (모델 구축 · 절단면
되풀이 · 2 단계 포함). 준비 단계 (축약 · 연결성 · 비용표) 는 둘 다 뺀다. 병렬로 돌리지 않는다.

산출: ``data/out/gap/`` (커밋하지 않는다)
    gap.csv       한 줄 = 한 장. 열은 ``COLUMNS``
    summary.json  ``aggregate_gap`` 결과와 미증명 · 상한 초과 · 해 없음 · 불일치 · 실패 id
    run.log       진행 기록과 실패한 장의 traceback

이어 돌리기 — ``status = ok`` 이고 시간 한도 · 정점 상한이 지금 인자와 같은 줄은 건너뛴다. 나머지
(실패 · 다른 한도) 는 다시 돌아 그 줄을 바꾼다. 기존 gap.csv 의 열이 ``COLUMNS`` 와 다르면 멈춘다.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import sys
import time
import traceback
from dataclasses import asdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.config import CFG
from paper_theater.io.fixtures import FIXTURE_V3_DIR
from paper_theater.io.sources import JUDGED_SAMPLE
from paper_theater.metrics.optimality_gap import (
    ExactSolveResult,
    aggregate_gap,
    optimality_gap,
)

OUT_DIR = CFG.data_out_dir / "gap"
SCOPE = "all"
COST_TOL = dict(rel_tol=1e-9, abs_tol=1e-6)
"""정수계획 cost 와 비용표로 다시 센 값의 비교 여유. 둘 다 같은 항을 더한 값이라 합산 순서 차이만 남는다."""

# fmt: off
COLUMNS = [
    "image_id", "K", "n_vertices", "ilp_n_vertices",
    "C_g", "LB", "C_star", "ilp_cost", "proven", "gap_B", "gap_A", "ref_status",
    "ls_s", "ilp_s", "n_cuts", "n_rounds",
    "ls_n_floating", "ls_converged",
    "check_ls_cost", "check_ls_order_gap", "check_ls_connected",
    "check_ilp_cost", "check_ilp_order_gap", "check_ilp_connected", "consistent",
    "excluded", "time_limit_s", "max_vertices", "status", "error",
]
# fmt: on
CHECKS = [c for c in COLUMNS if c.startswith("check_")]

log = logging.getLogger("gap")


def _blank(x):
    """CSV 빈 칸 규약: None → ""."""
    return "" if x is None else x


def _flag(x: bool | None):
    """확인 결과 → 1 · 0, 하지 않았으면 ""."""
    return "" if x is None else int(bool(x))


# ---------------------------------------------------------------------------
# 한 장
# ---------------------------------------------------------------------------


def solve_pair(
    g,
    cost,
    conn,
    *,
    image_id: str | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> dict:
    """같은 비용표 ``cost`` · 연결성 ``conn`` 으로 근사와 정수계획을 풀어 한 줄 (``COLUMNS`` 의 값) 을 돌려준다.

    ``g`` 는 풀이에 넘기는 그래프 (축약 후), ``cost`` 는 ``assign_cost(g, K, "all", ...)``,
    ``conn`` 은 ``g`` 와 정점이 같은 연결성. ``status`` · ``error`` 는 넣지 않는다 (부르는 쪽 몫).
    """
    from paper_theater.graph.assign_ilp import solve_assign
    from paper_theater.graph.assign_local import local_search, violations
    from paper_theater.graph.connectivity import find_unanchored
    from paper_theater.graph.ishikawa import solve_ishikawa

    opt = CFG.optimization
    limit = opt.exact_solve_timeout_s if time_limit_s is None else time_limit_s
    cap = opt.exact_solve_max_vertices if max_vertices is None else max_vertices
    K = cost.K

    # 근사 — 파이프라인과 같은 Ishikawa 시작해 (stages.solve_assignment_curve) → connected
    t0 = time.perf_counter()
    start = solve_ishikawa(
        cost.unary,
        cost.order,
        same_sheet_penalty=cost.same_sheet_penalty,
        max_gap=cost.max_gap,
    )
    found = local_search(cost, start.sheet, mode="connected", connectivity=conn)
    ls_s = time.perf_counter() - t0
    c_g = found.cost

    # 정수계획 — 같은 K · 목적 · 제약
    t0 = time.perf_counter()
    exact = solve_assign(
        g,
        K,
        SCOPE,
        unary=cost.unary,
        max_gap=cost.max_gap,
        seam=cost.seam_penalty,
        connectivity=conn,
        time_limit_s=limit,
        max_vertices=cap,
    )
    ilp_s = time.perf_counter() - t0

    # 일관성 — 두 해를 같은 비용표 · 제약으로 다시 센다
    checks = {
        "check_ls_cost": math.isclose(cost.total(found.sheet), c_g, **COST_TOL),
        "check_ls_order_gap": not violations(cost, found.sheet),
        "check_ls_connected": not find_unanchored(found.sheet, conn),
        "check_ilp_cost": None,
        "check_ilp_order_gap": None,
        "check_ilp_connected": None,
    }
    if exact.sheet is not None:
        checks["check_ilp_cost"] = math.isclose(cost.total(exact.sheet), exact.cost, **COST_TOL)
        checks["check_ilp_order_gap"] = not violations(cost, exact.sheet)
        checks["check_ilp_connected"] = not find_unanchored(exact.sheet, conn)
    consistent = all(v for v in checks.values() if v is not None)

    over_cap = exact.n_vertices > cap  # 시도하지 않았다 — cost = inf, 하한 0
    row = {
        "image_id": _blank(image_id),
        "K": K,
        "n_vertices": len(g),
        "ilp_n_vertices": exact.n_vertices,
        "C_g": c_g,
        "LB": exact.lower_bound,
        "C_star": exact.cost if exact.proven else "",
        "ilp_cost": exact.cost,
        "proven": int(exact.proven),
        "gap_B": "",
        "gap_A": "",
        "ref_status": "",
        "ls_s": round(ls_s, 3),
        "ilp_s": round(ilp_s, 3),
        "n_cuts": exact.n_cuts,
        "n_rounds": exact.n_rounds,
        "ls_n_floating": _blank(found.n_floating),
        "ls_converged": int(found.converged),
        **{k: _flag(v) for k, v in checks.items()},
        "consistent": int(consistent),
        "excluded": "",
        "time_limit_s": limit,
        "max_vertices": cap,
        "error": "",
    }
    if over_cap:
        row["excluded"] = "over_cap"
        return row
    try:
        gap = optimality_gap(c_g, exact, image_id)
    except ValueError as e:  # LB > C_g — 근사 해가 연결성만 어겼으면 ls_infeasible (exclusion)
        row.update(excluded=exclusion(row), error=str(e))
        return row
    row.update(gap_B=gap.main_b, gap_A=_blank(gap.ref_a), ref_status=gap.ref_status)
    row["excluded"] = exclusion(row)
    return row


def failed_checks(row: dict) -> list[str]:
    """어긋난 확인 열 (값이 0). 하지 않은 확인 (빈 칸) 은 넣지 않는다. CSV 문자열이어도 된다."""
    return [c for c in CHECKS if str(row[c]) == "0"]


def exclusion(row: dict) -> str:
    """한 줄의 ``excluded`` 사유. ``solve_pair`` 와 ``--summary-only`` 가 같은 규칙을 쓴다.

    순서: 정점 상한 초과 → ``over_cap``. 확인 실패가 ``check_ls_connected`` 하나뿐 → ``ls_infeasible``
    (``LB > C_g`` 여부와 무관 — 근사 해가 연결성만 어겨 정수계획의 실행 가능 영역 밖이라 C_g 가 최적값보다
    작을 수 있다). ``LB > C_g`` (``optimality_gap`` 이 거부) → ``inconsistent``. 그 밖의 확인 실패 →
    ``inconsistent``. 없으면 ``""``.
    """
    if int(float(row["ilp_n_vertices"])) > int(float(row["max_vertices"])):
        return "over_cap"
    bad = failed_checks(row)
    if bad == ["check_ls_connected"]:
        return "ls_infeasible"
    try:
        optimality_gap(
            float(row["C_g"]),
            ExactSolveResult(
                cost=float(row["ilp_cost"]),
                lower_bound=float(row["LB"]),
                proven=str(row["proven"]) == "1",
            ),
        )
    except ValueError:
        return "inconsistent"
    return "inconsistent" if bad else ""


def manifest_k(image_id: str, root: Path = FIXTURE_V3_DIR) -> int:
    """fixtures v3 manifest 의 그 장 K (파이프라인이 고른 K)."""
    path = Path(root) / "manifest.json"
    if not path.exists():
        raise SystemExit(f"{path} 가 없다. 먼저 `python scripts/build_fixtures_v3.py` 를 돌린다")
    images = json.loads(path.read_text(encoding="utf-8"))["images"]
    if image_id not in images:
        raise KeyError(f"{path} 에 {image_id} 가 없다")
    return int(images[image_id]["K"])


def run_image(
    image_id: str,
    *,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
    root: Path = FIXTURE_V3_DIR,
) -> dict:
    """한 장: fixture v3 → 준비 (``stages.solve_assignment_curve`` 와 같다) → :func:`solve_pair`."""
    from paper_theater.graph.acyclic import contract_merge_groups
    from paper_theater.graph.assign_cost import assign_cost, seam_pairs
    from paper_theater.graph.connectivity import contract_connectivity, frame_connectivity
    from paper_theater.io.fixtures import load_fixture_v3

    K = manifest_k(image_id, root)
    fx = load_fixture_v3(image_id, root)
    if fx.scope != SCOPE:
        raise ValueError(f"{image_id}: fixture scope {fx.scope} ≠ {SCOPE}")
    groups = fx.merge_groups
    g = contract_merge_groups(fx.resolved, groups)
    conn = contract_connectivity(frame_connectivity(fx.graph, fx.labels), groups)
    seams = seam_pairs(fx.resolved, groups)  # 축약 전에 센다 (assign_cost 설명)
    cost = assign_cost(g, K, SCOPE, seams=seams)
    return solve_pair(
        g, cost, conn, image_id=image_id, time_limit_s=time_limit_s, max_vertices=max_vertices
    )


# ---------------------------------------------------------------------------
# 이어 돌리기
# ---------------------------------------------------------------------------


def read_csv(path: Path) -> list[dict]:
    """``path`` 의 줄 (없으면 빈 목록). 열이 ``COLUMNS`` 와 다르면 섞지 않으려고 멈춘다."""
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != COLUMNS:
            raise SystemExit(
                f"{path} 의 열이 지금 스크립트와 다르다 — 섞지 않으려고 멈춘다. "
                "옛 결과를 다른 이름으로 옮기고 다시 돌린다."
            )
        return list(reader)


def write_csv(path: Path, rows: list[dict]) -> None:
    """임시 파일에 쓰고 바꿔 넣는다 (쓰다가 멈춰도 이전 파일이 남는다). 줄은 표본 순서."""
    order = {i: n for n, i in enumerate(JUDGED_SAMPLE)}
    rows = sorted(rows, key=lambda r: (order.get(r["image_id"], len(order)), r["image_id"]))
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, lineterminator="\n", extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def _same(a, b) -> bool:
    return float(a) == float(b)


def todo(ids: list[str], rows: list[dict], time_limit_s: float, max_vertices: int) -> list[str]:
    """돌릴 장. ``status = ok`` 이고 같은 시간 한도 · 정점 상한으로 푼 장은 뺀다."""
    done = {
        r["image_id"]
        for r in rows
        if r["status"] == "ok"
        and _same(r["time_limit_s"], time_limit_s)
        and _same(r["max_vertices"], max_vertices)
    }
    return [i for i in ids if i not in done]


def put(rows: list[dict], row: dict) -> list[dict]:
    """같은 장의 줄을 ``row`` 로 바꾼다 (없으면 덧붙인다). 새 목록."""
    return [r for r in rows if r["image_id"] != row["image_id"]] + [row]


# ---------------------------------------------------------------------------
# 요약 (E1 「5. 판정 규칙」 · 「6. 제외 기준」)
# ---------------------------------------------------------------------------


def summarize(rows: list[dict]) -> dict:
    """gap.csv 의 줄 (문자열이어도 된다) → summary.json.

    갭은 ``status = ok`` 이고 ``excluded`` 가 빈 줄만 ``optimality_gap`` → ``aggregate_gap`` 으로 다시 센다
    (CSV 의 C_g · LB · ilp_cost · proven 에서).
    """
    ok = [r for r in rows if r["status"] == "ok"]
    stale = [r["image_id"] for r in ok if r["excluded"] != exclusion(r)]
    if stale:  # 규칙이 바뀐 뒤 옛 gap.csv — 부르는 쪽이 reclassify 로 고친 뒤 넘긴다
        raise ValueError(f"excluded 가 지금 규칙과 다른 줄: {stale}")
    used = [r for r in ok if r["excluded"] == ""]
    ls_infeasible = sorted(r["image_id"] for r in ok if r["excluded"] == "ls_infeasible")
    gaps = [
        optimality_gap(
            float(r["C_g"]),
            ExactSolveResult(
                cost=float(r["ilp_cost"]),
                lower_bound=float(r["LB"]),
                proven=str(r["proven"]) == "1",
            ),
            r["image_id"],
        )
        for r in used
    ]
    agg = aggregate_gap(gaps)
    by_id = {
        r["image_id"]: {
            "K": int(r["K"]),
            "C_g": float(r["C_g"]),
            "LB": float(r["LB"]),
            "proven": str(r["proven"]) == "1",
            "gap_B": g.main_b,
            "gap_A": g.ref_a,
            "ref_status": g.ref_status,
        }
        for r, g in zip(used, gaps)
    }
    return {
        "experiment": "E1",
        "issue": "#181",
        "basis": "docs/preregistration.md 「E1 — 시트 배정 최적성 갭」",
        "created": date.today().isoformat(),
        "scope": SCOPE,
        "approx": "local_search(mode='connected'), Ishikawa 시작해",
        "exact": "assign_ilp.solve_assign (unary · max_gap · seam · connectivity)",
        "time_limit_s": sorted({float(r["time_limit_s"]) for r in ok}),
        "max_vertices": sorted({int(float(r["max_vertices"])) for r in ok}),
        "n_rows": len(rows),
        "n_ok": len(ok),
        "n_used": len(used),
        "aggregate": asdict(agg),
        "images": by_id,
        "unproven_ids": sorted(r["image_id"] for r in used if str(r["proven"]) != "1"),
        "no_solution_ids": sorted(
            r["image_id"] for r in used if math.isinf(float(r["ilp_cost"]))
        ),
        "over_cap": [
            {"image_id": r["image_id"], "ilp_n_vertices": int(r["ilp_n_vertices"])}
            for r in ok
            if r["excluded"] == "over_cap"
        ],
        "n_ls_infeasible": len(ls_infeasible),
        "ls_infeasible_ids": ls_infeasible,
        "inconsistent": [
            {
                "image_id": r["image_id"],
                "failed_checks": failed_checks(r),
                "error": r["error"],
            }
            for r in ok
            if r["excluded"] == "inconsistent"
        ],
        "failed": [
            {"image_id": r["image_id"], "error": r["error"]}
            for r in rows
            if r["status"] != "ok"
        ],
    }


def reclassify(rows: list[dict]) -> tuple[list[dict], list[str]]:
    """ok 줄의 ``excluded`` 를 지금 규칙 (:func:`exclusion`) 으로 다시 매긴다. (새 목록, 바뀐 id).

    ``excluded`` 는 같은 줄의 다른 열에서 정해지는 값이라, 규칙이 바뀌어도 다시 풀지 않고 고칠 수 있다.
    """
    out, changed = [], []
    for r in rows:
        if r["status"] == "ok":
            new = exclusion(r)
            if new != r["excluded"]:
                r = {**r, "excluded": new}
                changed.append(r["image_id"])
        out.append(r)
    return out, changed


def write_summary(path: Path, rows: list[dict]) -> dict:
    s = summarize(rows)
    text = json.dumps(s, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
    return s


# ---------------------------------------------------------------------------
# 실행
# ---------------------------------------------------------------------------


def _setup_log(out: Path) -> None:
    log.setLevel(logging.INFO)
    log.propagate = False
    for h in list(log.handlers):  # 다시 부르면 (테스트) 이전 파일을 닫는다
        h.close()
        log.removeHandler(h)
    fmt = logging.Formatter("%(asctime)s %(message)s", "%H:%M:%S")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(out / "run.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)


def _fmt(x, spec: str) -> str:
    return "-" if x == "" else format(float(x), spec)


def _line(row: dict) -> str:
    """진행 기록 한 줄."""
    out = (
        f"K {row['K']} · 정점 {row['n_vertices']} (ILP {row['ilp_n_vertices']}) · "
        f"C_g {_fmt(row['C_g'], '.3f')} · LB {_fmt(row['LB'], '.3f')} · proven {row['proven']} · "
        f"B {_fmt(row['gap_B'], '.4f')} · A {_fmt(row['gap_A'], '.4f')} · 일관 {row['consistent']}"
    )
    if row["excluded"]:
        out += f" · 제외 {row['excluded']}"
    return out + f" · 국소 {_fmt(row['ls_s'], '.1f')}s · ILP {_fmt(row['ilp_s'], '.1f')}s"


def _failed_row(image_id: str, time_limit_s: float, max_vertices: int, err: str) -> dict:
    row = {c: "" for c in COLUMNS}
    row.update(
        image_id=image_id,
        time_limit_s=time_limit_s,
        max_vertices=max_vertices,
        status="failed",
        error=err,
    )
    return row


def main(argv=None) -> int:
    opt = CFG.optimization
    p = argparse.ArgumentParser(description="E1 시트 배정 최적성 갭 (connected 국소 탐색 대 정수계획)")
    p.add_argument("--ids", default="", help="쉼표로 나눈 id (기본: 판정 10 장)")
    p.add_argument(
        "--time-limit",
        type=float,
        default=opt.exact_solve_timeout_s,
        help=f"정수계획 시간 한도 [s] (기본 {opt.exact_solve_timeout_s})",
    )
    p.add_argument("--summary-only", action="store_true", help="gap.csv 에서 summary.json 만 다시 쓴다")
    p.add_argument("--out", type=Path, default=OUT_DIR, help=argparse.SUPPRESS)
    args = p.parse_args(argv)

    ids = [i.strip() for i in args.ids.split(",") if i.strip()] or list(JUDGED_SAMPLE)
    unknown = [i for i in ids if i not in JUDGED_SAMPLE]
    if unknown:
        raise SystemExit(f"판정 표본에 없는 id: {unknown}")
    if not args.time_limit > 0:
        raise SystemExit(f"--time-limit 은 0 보다 커야 한다: {args.time_limit}")
    cap = opt.exact_solve_max_vertices

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    csv_path, summary_path = out / "gap.csv", out / "summary.json"
    rows = read_csv(csv_path)
    _setup_log(out)
    # 제외 사유 규칙이 바뀐 뒤의 옛 줄 — 같은 줄의 열에서 다시 매겨 gap.csv 와 summary 를 맞춘다
    rows, changed = reclassify(rows)
    if changed:
        write_csv(csv_path, rows)
        log.info(f"excluded 를 지금 규칙으로 다시 매김: {changed}")

    if not args.summary_only:
        plan = todo(ids, rows, args.time_limit, cap)
        log.info(
            f"E1 갭: {len(ids)} 장 중 {len(plan)} 장 실행 (건너뜀 {len(ids) - len(plan)}) · "
            f"시간 한도 {args.time_limit}s · 정점 상한 {cap}"
        )
        for n, iid in enumerate(plan, 1):
            head = f"[{n}/{len(plan)}] {iid}"
            try:
                row = run_image(iid, time_limit_s=args.time_limit, max_vertices=cap)
                row["status"] = "ok"
            except Exception as e:  # 한 장이 실패해도 나머지는 돈다
                row = _failed_row(iid, args.time_limit, cap, f"{type(e).__name__}: {e}")
                log.info(f"{head}: 실패 {row['error']}")
                log.info(traceback.format_exc())
            rows = put(rows, row)
            write_csv(csv_path, rows)  # 장마다 써서 멈춰도 이어 돌린다
            if row["status"] == "ok":
                log.info(f"{head}: {_line(row)}")

    s = write_summary(summary_path, rows)
    a = s["aggregate"]
    log.info(
        f"요약: 쓴 장 {s['n_used']}/{s['n_rows']} · B {a['main_b']} · A {a['ref_a']} · "
        f"미증명 {len(s['unproven_ids'])} · 상한 초과 {len(s['over_cap'])} · "
        f"근사 연결성 위반 {s['n_ls_infeasible']} · 불일치 {len(s['inconsistent'])} · "
        f"실패 {len(s['failed'])}"
    )
    log.info(f"→ {csv_path.relative_to(ROOT).as_posix() if csv_path.is_relative_to(ROOT) else csv_path}")
    for h in list(log.handlers):
        h.close()
        log.removeHandler(h)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

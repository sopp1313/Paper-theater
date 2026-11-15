#!/usr/bin/env python
"""시트 배정 방법 비교의 지표 — 방법마다 **같은 코드로** 잰다 (J6-4, docs/compare.md §2 · §7).

    python scripts/run_assign.py --cycles ilp    # 먼저 (20 분쯤)
    python scripts/run_compare.py                # 그다음 (3 분쯤)
    python scripts/build_fixtures_v3.py          # 순환 처리 결과 (축약 그래프) — 이미 있으면 생략
    python scripts/run_compare_metrics.py        # 지표 (구간 DP 포함, 1 분 안쪽)
    python scripts/run_compare_metrics.py p054_portrait_cc0

입력
    ``data/out/compare/<id>/assignment_{greedy,local,exact,exact_conn,exact_gap,exact_conn_gap,local_vw}.json``
        (``run_compare.py``. 뒤 셋은 간격 상한을 넣은 비교)
    ``data/out/compare/manifest.json``  장마다 쓴 시트 수 K
    ``data/out/fixtures_v3/<id>/``  순환 처리를 마친 그래프 · 병합 그룹 (``build_fixtures_v3.py``).
        ``run_compare.py`` 와 같은 순환 처리 (정확해, scope = all) 라 같은 축약 그래프다.
        정확해를 장마다 다시 풀지 않으려고 이 결과를 읽는다 (p049 는 10 분쯤 걸린다).

방법
    greedy · local · exact · exact_conn · exact_gap · exact_conn_gap · local_vw   위 파일
    interval_dp                           ``baselines.interval_dp`` (cost = violated_w, K = 위 K)

지표 (축약 그래프 · 같은 함수. 방법마다 지표 코드가 다르면 비교가 아니다)
    violated_w     가림 위반 [px] — 주 지표 (``interval_cost(..., "violated_w")``)
    depth_var      면적 가중 깊이 분산 (``interval_cost(..., "depth_var")``)
    n_floating     프레임에도 아래 시트에도 지지되지 않는 조각 수 (``SupportLength``)
    support_px     지지 길이 [px]
    width_px       최소 폭 위반 [px] (``WidthPenalty``)
    place_ok       깊이 배치 가능 여부 (``place``), z_max [mm]. 가림 순서를 어긴 배정은 배치가 정의되지 않아
                   False 이고 ``place_reason`` 이 "order: …" 다 (가림 위반 최소화 방법은 순서를 어길 수 있다)
    time_s         그 K 하나를 푸는 시간 (``run_compare.py`` 의 ``timeSec``. 구간 DP 는 여기서 잰다)

구간 DP 에만 더 적는 것 (docs/compare.md §7: 갭 B 를 내지 않는다)
    minus_exact    C_DP − C*  (구간 제약의 대가, 정수계획이 증명된 장만)
    n_reversed · reversed_w   깊이 순서와 거꾸로 된 간선 수 · w 합 — 어떤 구간 분할도 못 지키는 몫

산출: ``data/out/compare/`` (커밋하지 않는다)
    metrics.json   장 × 방법 지표 + 방법별 표본 합
    metrics.csv    장 × 방법 한 줄
그림은 ``scripts/plot_compare.py``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from paper_theater.baselines.interval_dp import interval_cost, solve_interval_dp
from paper_theater.config import CFG
from paper_theater.geometry.place import PlacementInfeasible, place
from paper_theater.graph.acyclic import contract_merge_groups
from paper_theater.graph.assign_local import SupportLength
from paper_theater.graph.assign_penalty import WidthPenalty
from paper_theater.graph.connectivity import contract_connectivity, frame_connectivity
from paper_theater.graph.cycles import scope_graph
from paper_theater.io.fixtures import load_fixture_v3
from paper_theater.io.sources import JUDGED_SAMPLE

COMPARE_DIR = CFG.data_out_dir / "compare"
SCOPE = "all"
METHODS = (
    "greedy",
    "local",
    "exact",
    "exact_conn",
    "exact_gap",
    "exact_conn_gap",
    "local_vw",
    "interval_dp",
)
FILE_METHODS = METHODS[:-1]
FIELDS = (
    "image_id",
    "method",
    "status",
    "K",
    "n_sheets",
    "violated_w",
    "depth_var",
    "n_floating",
    "support_px",
    "width_px",
    "place_ok",
    "z_max_mm",
    "time_s",
)


def load_method(image_id: str, method: str) -> tuple[dict, dict] | None:
    """방법별 배정 파일 → (축약 전 id 시트 맵, 메타). 해가 없으면 None."""
    path = COMPARE_DIR / image_id / f"assignment_{method}.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    entry = doc["scopes"][SCOPE]
    if not entry["regionToSheet"]:
        return None
    return {int(k): int(v) for k, v in entry["regionToSheet"].items()}, entry


def compact(sheet: dict[int, int]) -> dict[int, int]:
    order = {s: i for i, s in enumerate(sorted(set(sheet.values())))}
    return {v: order[s] for v, s in sheet.items()}


def measure(g, resolved, full, support, width) -> dict:
    """축약 그래프 ``g`` 위의 지표. ``full`` 은 축약 전 id 시트 맵 (병합 그룹은 같은 시트)."""
    sheet = {v.region_id: full[v.region_id] for v in g.vertices}
    reason = None
    try:
        z = place(full, resolved, scope=SCOPE)
        placed, z_max = True, max(z.values())
    except PlacementInfeasible as e:
        placed, z_max, reason = False, None, f"infeasible: {e.reason}"
    except ValueError as e:
        # 가림 순서를 어긴 배정 (뒤 시트가 앞 영역을 가린다) 은 place 가 ValueError 로 거절한다.
        # 가림 위반을 최소화하는 방법은 순서를 어길 수 있다 — 그 배정은 깊이 배치가 정의되지 않는다
        placed, z_max, reason = False, None, f"order: {e}"
    return {
        "n_sheets": len(set(sheet.values())),
        "violated_w": interval_cost(g, sheet, SCOPE, "violated_w"),
        "depth_var": interval_cost(g, sheet, SCOPE, "depth_var"),
        "n_floating": support.n_floating(sheet),
        "support_px": support.total_px(sheet),
        "width_px": width.total_px(sheet),
        "place_ok": placed,
        "place_reason": reason,
        "z_max_mm": z_max,
    }


def reversed_edges(g) -> tuple[int, float]:
    """깊이 순서 (대표 깊이, region_id) 와 거꾸로 된 살아 있는 간선 수 · w 합."""
    pos = {
        v.region_id: i
        for i, v in enumerate(
            sorted(g.vertices, key=lambda v: (v.depth_repr, v.region_id))
        )
    }
    n, w = 0, 0.0
    for u, v in scope_graph(g, SCOPE).edges:
        if pos[u] > pos[v]:
            n += 1
            w += float(g.nx.edges[u, v]["edge"].w)
    return n, w


def run_image(image_id: str, K: int) -> list[dict]:
    from paper_theater.graph.assign_ilp import expand_sheet

    fx = load_fixture_v3(image_id)
    groups = fx.merge_groups
    g = contract_merge_groups(fx.resolved, groups)
    conn = contract_connectivity(frame_connectivity(fx.graph, fx.labels), groups)
    support = SupportLength(fx.labels, conn, groups)
    width = WidthPenalty(fx.labels, groups)

    rows, exact_cost, exact_proven = [], None, False
    for method in FILE_METHODS:
        loaded = load_method(image_id, method)
        row = {"image_id": image_id, "method": method, "K": K}
        if loaded is None:
            rows.append(row | {"status": "timeout"})
            continue
        full, entry = loaded
        rows.append(
            row
            | {"status": entry["status"], "time_s": entry["timeSec"]}
            | measure(g, fx.resolved, full, support, width)
        )
        if method == "exact":
            exact_cost, exact_proven = (
                rows[-1]["violated_w"],
                entry["status"] == "optimal",
            )

    t0 = time.perf_counter()
    dp = solve_interval_dp(g, K, SCOPE, cost="violated_w")
    t_dp = time.perf_counter() - t0
    full = expand_sheet(fx.resolved, groups, compact(dp.sheet))
    n_rev, rev_w = reversed_edges(g)
    row = (
        {"image_id": image_id, "method": "interval_dp", "K": K, "status": "feasible"}
        | {"time_s": t_dp}
        | measure(g, fx.resolved, full, support, width)
        | {"n_reversed": n_rev, "reversed_w": rev_w}
    )
    if exact_proven:
        row["minus_exact"] = row["violated_w"] - exact_cost
    rows.append(row)
    return rows


def totals(rows: list[dict]) -> dict:
    """방법별 표본 합. 해가 없는 장 (timeout) 이 있는 방법은 그 장 수를 적는다."""
    out = {}
    for m in METHODS:
        mine = [r for r in rows if r["method"] == m and "violated_w" in r]
        out[m] = {
            "n_images": len(mine),
            "violated_w": sum(r["violated_w"] for r in mine),
            "depth_var": sum(r["depth_var"] for r in mine),
            "n_floating": sum(r["n_floating"] for r in mine),
            "width_px": sum(r["width_px"] for r in mine),
            "n_place_ok": sum(bool(r["place_ok"]) for r in mine),
            "time_s": sum(r["time_s"] for r in mine),
        }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("ids", nargs="*", help="이 장들만 (기본: 판정 표본 10 장)")
    args = p.parse_args(argv)
    unknown = [i for i in args.ids if i not in JUDGED_SAMPLE]
    if unknown:
        raise SystemExit(f"표본에 없는 id: {unknown}")
    manifest = COMPARE_DIR / "manifest.json"
    if not manifest.exists():
        raise SystemExit(
            f"{manifest} 가 없다. 먼저 `run_assign.py --cycles ilp` → `run_compare.py` 를 돌린다"
        )
    ks = {
        k: v["K"]
        for k, v in json.loads(manifest.read_text(encoding="utf-8"))["images"].items()
    }

    rows = []
    for image_id in args.ids or JUDGED_SAMPLE:
        got = run_image(image_id, ks[image_id])
        rows += got
        by = {r["method"]: r for r in got}
        dp = by["interval_dp"]
        print(
            f"{image_id}: K {ks[image_id]} · "
            + " · ".join(
                f"{m} {by[m]['violated_w']:.0f}"
                for m in METHODS
                if "violated_w" in by[m]
            )
            + f" · 구간DP 거꾸로 {dp['n_reversed']}개",
            flush=True,
        )

    doc = {
        "workItem": "J6-4",
        "basis": "docs/compare.md",
        "scope": SCOPE,
        "methods": list(METHODS),
        "rows": rows,
        "totals": totals(rows),
    }
    COMPARE_DIR.mkdir(parents=True, exist_ok=True)
    (COMPARE_DIR / "metrics.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    with (COMPARE_DIR / "metrics.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"→ {(COMPARE_DIR / 'metrics.json').relative_to(ROOT).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

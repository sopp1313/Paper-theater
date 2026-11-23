"""순환 처리 · 배정 · 배치 (+재검사) 단계 함수.

``scripts/run_pipeline.py`` 의 ``cycles`` · ``assign`` · ``place`` 단계 본문이다. 관통 파이프라인과
일괄 실행 스크립트가 **같은 코드**로 재도록 패키지로 옮겼다. 그래프 (``graph``) 와 배치
(``geometry``) 를 함께 묶는 단계라 어느 한 하위 패키지가 아닌 패키지 바로 아래에 둔다.

함수는 파일을 쓰지 않고 관통 기록 (``Report``) 에 의존하지 않는다. 값과 기록 dict 만 돌려주고,
파일 쓰기 · 계약 검사 · 기록은 부르는 쪽이 한다.

id 규약 (``docs/pipeline-interfaces.md`` 「id 의 두 가지 뜻」): 돌려주는 시트 맵은 모두 **축약 전** id 다.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from paper_theater.config import CFG
from paper_theater.graph.acyclic import CycleResolution, contract_merge_groups, resolve_cycles
from paper_theater.graph.cycles import EdgeScope
from paper_theater.graph.structures import RegionGraph

if TYPE_CHECKING:
    # 배정 쪽 (assign_cost → assign_ilp) 은 mip 를 import 한다. 순환 처리만 쓰는 쪽
    # (resolve_stage 그리디) 이 mip 없이 돌도록 함수 안에서 import 한다.
    from paper_theater.graph.assign_cost import AssignCost
    from paper_theater.graph.assign_local import LocalSearchResult

__all__ = [
    "REASSIGN_METRICS",
    "Assignment",
    "Placement",
    "StageCycles",
    "cycle_metrics",
    "place_with_recheck",
    "resolve_stage",
    "solve_assignment",
    "solve_assignment_curve",
]

SCOPE: EdgeScope = "all"

REASSIGN_METRICS = (
    "pair_cost", "depth_cost", "seam_cost", "n_floating", "support_px", "width_px",
)
"""재배정 배정에서 ``*_after`` 로 기록하는 곡선 행 키 (:class:`Placement` ``record``).
``total`` · ``n_used`` 는 기존 ``total_cost_after`` · ``n_sheets_after`` 로 남긴다."""

CycleMethod = Literal["greedy", "ilp"]
"""순환 처리 방법 (``acyclic_ilp.CycleMethod`` 와 같은 값. 그쪽은 mip 를 import 해서 따로 둔다)."""


@dataclass(frozen=True)
class StageCycles:
    """순환 처리 결과. 분할했으면 ``labels`` · ``graph`` 는 자른 것이다 (뒤 단계는 이것을 쓴다)."""

    resolved: RegionGraph
    """순환을 푼 그래프 (축약 전)."""
    resolution: CycleResolution
    contracted: RegionGraph
    """병합 그룹을 축약한 그래프."""
    merge_groups: Any
    """``resolution.merge_groups``."""
    labels: np.ndarray
    """뒤 단계 기준 라벨맵. 분할하지 않았으면 입력 그대로."""
    graph: RegionGraph
    """뒤 단계 기준 그래프 (연결성 · id 검사). 분할하지 않았으면 입력 그대로, 했으면 ``resolved``."""

    @property
    def split_applied(self) -> bool:
        return bool(self.resolution.splits)


def resolve_stage(
    graph: RegionGraph,
    labels: np.ndarray,
    depth: np.ndarray,
    *,
    split: bool,
    method: CycleMethod = "greedy",
    time_limit_s: float | None = None,
    scope: EdgeScope = SCOPE,
) -> StageCycles:
    """순환 처리 → 병합 그룹 축약. ``split`` 이면 분할 선택지를 켠다.

    method
        ``"greedy"`` 는 :func:`acyclic.resolve_cycles`, ``"ilp"`` 는 정확해
        :func:`acyclic_ilp.resolve_cycles_ilp` (``mip`` 이 필요해 이때만 import 한다).
    time_limit_s
        ilp 의 시간 한도 [s] (모든 성분 합). None 이면 그 함수 기본값
        (``CFG.optimization.exact_solve_timeout_s``). greedy 에서는 쓰지 않는다.

    잘못된 ``method`` 는 ``ValueError``, 해소되지 않은 순환이 남으면 ``RuntimeError``.
    """
    from paper_theater.graph.acyclic_split import SplitInput

    if method not in ("greedy", "ilp"):
        raise ValueError(f"method must be 'greedy' or 'ilp', got {method!r}")
    split_in = SplitInput(labels, depth) if split else None
    if method == "greedy":
        resolved, res = resolve_cycles(graph, scope, split=split_in)
    else:
        from paper_theater.graph.acyclic_ilp import resolve_cycles_ilp

        resolved, res = resolve_cycles_ilp(graph, scope, time_limit_s=time_limit_s, split=split_in)
    if res.has_unresolved:
        raise RuntimeError(f"해소되지 않은 순환 {res.unresolved}")
    g = contract_merge_groups(resolved, res.merge_groups)
    if res.splits:
        labels, graph = res.labels, resolved
    return StageCycles(
        resolved=resolved,
        resolution=res,
        contracted=g,
        merge_groups=res.merge_groups,
        labels=labels,
        graph=graph,
    )


def cycle_metrics(before: RegionGraph, st: StageCycles) -> dict:
    """순환 처리 기록의 사전등록 E2 4-1 지표 (``docs/preregistration.md``).

    ``n_deleted_adj`` · ``n_deleted_nonadj``
        지운 간선 (``CycleResolution.deleted``) 을 간선 type 으로 나눠 센다. type 은
        ``st.resolved`` 에 ``deleted=True`` 로 남은 간선에서 읽는다 (분할로 생긴 조각 id 의
        간선도 있어서 입력 그래프가 아니다).
    ``has_cycle_adj`` · ``max_scc_adj``
        순환 처리 **전** 그래프 ``before`` (병합 후) 에 ``cycle_stats.cycle_row(before, "adj")``
        를 쓴 ``has_scc_ge3`` (0/1, G1 규칙) · ``max_scc_size``.
    """
    from paper_theater.graph.cycle_stats import cycle_row

    dead = {(e.u, e.v): e.type for e in st.resolved.edges if e.deleted}
    types = [dead[e] for e in st.resolution.deleted]
    row = cycle_row(before, "adj")
    return {
        "n_deleted_adj": types.count("adj"),
        "n_deleted_nonadj": types.count("nonadj"),
        "has_cycle_adj": row["has_scc_ge3"],
        "max_scc_adj": row["max_scc_size"],
    }


@dataclass(frozen=True)
class Assignment:
    """:func:`solve_assignment_curve` 결과. 고른 K 의 풀이와 K 곡선."""

    cost: AssignCost
    """고른 K 의 비용표."""
    found: LocalSearchResult
    """고른 K 의 국소 탐색 결과 (축약 후 id)."""
    sheet: dict[int, int]
    """고른 배정 (축약 전 id, ``expand_sheet`` 결과)."""
    curve: list[dict]
    """푼 K (기본 1..``max_sheets_by_thickness``) 마다 한 행 (사전등록 E2 4-2 ``curve``). 키: ``K`` ·
    ``total`` · ``cost`` · ``pair_cost`` · ``depth_cost`` · ``seam_cost`` · ``n_used`` ·
    ``n_floating`` · ``support_px`` · ``width_px`` · ``seconds`` (그 K 하나 — 비용표 · Ishikawa ·
    국소 탐색). 시트 맵은 없다."""

    @property
    def chosen(self) -> dict:
        """고른 K 의 곡선 행."""
        return next(r for r in self.curve if r["K"] == self.cost.K)


def solve_assignment(
    graph: RegionGraph,
    resolved: RegionGraph,
    merge_groups,
    labels: np.ndarray,
    *,
    scope: EdgeScope = SCOPE,
) -> tuple[AssignCost, LocalSearchResult, dict[int, int]]:
    """순환 처리 후 그래프 → (비용표, 국소 탐색 결과, 축약 전 id 시트 맵).

    :func:`solve_assignment_curve` 에서 곡선만 뺀 것이다. 입력은 그쪽 설명.
    """
    a = solve_assignment_curve(graph, resolved, merge_groups, labels, scope=scope)
    return a.cost, a.found, a.sheet


def solve_assignment_curve(
    graph: RegionGraph,
    resolved: RegionGraph,
    merge_groups,
    labels: np.ndarray,
    *,
    scope: EdgeScope = SCOPE,
    ks: Iterable[int] | None = None,
) -> Assignment:
    """순환 처리 후 그래프 → 고른 배정과 K 곡선.

    assign_cost → Ishikawa → 국소 탐색을 K = 1..``max_sheets_by_thickness`` 로 돌려 총비용이 가장
    작은 K 를 고른다 (``run_assign`` 과 같다. 동률이면 앞선 K — 기본 순서에서는 작은 K).

    입력
        graph: 연결성 (``frame_connectivity``) 을 셀 그래프 — :class:`StageCycles` 의 ``graph``.
        resolved: 배정할 그래프 (축약 전). 재검사 재배정에서는 간선을 뺀 그래프다.
        merge_groups: 병합 그룹. labels: 기준 라벨맵.
        ks: 풀 K 목록. None 이면 1..``max_sheets_by_thickness``. 재검사 재배정은 첫 배정의 K
            하나만 준다. 준비 단계 · K 마다의 절차는 목록과 무관하게 같고, ``curve`` 는 이 목록
            순서의 행이다. 비면 ``ValueError``.
    """
    from paper_theater.graph.assign_cost import assign_cost, compact_sheets, seam_pairs
    from paper_theater.graph.assign_ilp import expand_sheet
    from paper_theater.graph.assign_local import SupportLength, local_search
    from paper_theater.graph.assign_penalty import WidthPenalty
    from paper_theater.graph.connectivity import (
        contract_connectivity,
        frame_connectivity,
    )
    from paper_theater.graph.ishikawa import solve_ishikawa

    ks = list(range(1, CFG.max_sheets_by_thickness + 1) if ks is None else ks)
    if not ks:
        raise ValueError("ks 가 비었다")
    groups = merge_groups
    g = contract_merge_groups(resolved, groups)
    conn = contract_connectivity(frame_connectivity(graph, labels), groups)
    support = SupportLength(labels, conn, groups)
    width = WidthPenalty(labels, groups)
    seams = seam_pairs(resolved, groups)  # 축약 전에 센다 (assign_cost 설명)
    best = None
    curve = []
    for K in ks:
        t0 = time.perf_counter()
        cost = assign_cost(g, K, scope, seams=seams)
        start = solve_ishikawa(
            cost.unary,
            cost.order,
            same_sheet_penalty=cost.same_sheet_penalty,
            max_gap=cost.max_gap,
        )
        found = local_search(cost, start.sheet, mode="full", support=support, width=width)
        seconds = time.perf_counter() - t0
        curve.append(
            {
                "K": K,
                "total": found.total,
                "cost": cost.total(found.sheet),
                "pair_cost": cost.pair_cost(found.sheet),
                "depth_cost": cost.depth_cost(found.sheet),
                "seam_cost": cost.seam_cost(found.sheet),
                "n_used": len(set(found.sheet.values())),
                "n_floating": found.n_floating,
                "support_px": found.support_px,
                "width_px": found.width_px,
                "seconds": round(seconds, 3),
            }
        )
        if best is None or found.total < best[1].total:
            best = (cost, found)
    cost, found = best
    sheet = expand_sheet(resolved, groups, compact_sheets(found.sheet))
    return Assignment(cost=cost, found=found, sheet=sheet, curve=curve)


@dataclass(frozen=True)
class Placement:
    """배치 (+재검사) 결과."""

    z: dict[int, float]
    """시트 → z [mm]. 스텁이면 ``g_min`` 간격."""
    stub: bool
    sheet: dict[int, int]
    """최종 시트 맵 (축약 전 id). 재배정했으면 새 배정."""
    reassigned: bool
    """재검사로 다시 배정 · 배치했는지. 참이면 ``sheet`` 를 다시 써야 한다."""
    record: dict
    """place 단계 기록에 넣는 키 그대로 (``stub`` · ``infeasible`` · ``n_redundant`` · ``redundant`` ·
    ``reassigned`` · ``reassign_infeasible`` · ``K_after`` · ``n_sheets_after`` · ``total_cost_after`` ·
    ``pair_cost_after`` · ``depth_cost_after`` · ``seam_cost_after`` · ``n_floating_after`` ·
    ``support_px_after`` · ``width_px_after`` ·
    ``n_reviolated`` · ``reviolated`` · ``reassign_s`` · ``z_max_mm``). ``z_mm`` 은 넣지 않는다.
    ``reassign_s`` 는 재검사 재배정 (첫 배정의 K 하나로 :func:`solve_assignment_curve` 다시 풀기)
    시간 [s], 재배정이 없으면 0. ``K_after`` 는 재배정의 K (늘 첫 배정의 K 와 같다).
    ``*_after`` 는 재배정했을 때만 있고, 재배정 배정 (그 ``Assignment.chosen`` 행) 의 값이다 —
    ``n_sheets_after`` 는 ``n_used``, ``total_cost_after`` 는 ``total``, 나머지는 같은 이름의 열
    (사전등록 E2 4-2 「기록 시점」: 최종 시트 맵 기준). 재배정하지 않았으면 최종 시트 맵이 첫 배정이라
    부르는 쪽이 첫 배정의 ``chosen`` 을 쓴다.
    ``z_max_mm`` 은 돌려주는 ``z`` 의 최대 (스텁이면 스텁 z 의 최대)."""
    infeasible: str | None = None
    """첫 배치가 안 된 이유 (스텁일 때)."""
    reassign_infeasible: str | None = None
    """재검사 재배치가 안 된 이유 (첫 배치를 씀)."""


def place_with_recheck(
    sheet: dict[int, int],
    resolved: RegionGraph,
    merge_groups,
    graph: RegionGraph,
    labels: np.ndarray,
    *,
    K: int,
    scope: EdgeScope = SCOPE,
) -> Placement:
    """배치 → 비인접 간선 재검사 (#171) → 불필요 간선이 있으면 빼고 재배정 · 재배치 1회.

    첫 배치가 안 되면 시트 간격을 ``g_min`` 으로 고르게 둔 스텁 z 를 돌려주고 재검사는 하지 않는다.
    재배정은 첫 배정에서 고른 ``K`` (``Assignment.cost.K``) 하나로만 다시 푼다 —
    :func:`solve_assignment_curve` 에 ``ks=[K]`` (``graph`` · ``labels`` 는 그 입력).
    ``docs/assign-cost.md`` 「비인접 간선 (#171)」.
    """
    from paper_theater.geometry.place import PlacementInfeasible, place
    from paper_theater.geometry.recheck import redundant_nonadj, reviolated, without_edges

    rec: dict = {}
    try:
        z = place(sheet, resolved, scope=scope)
        rec["stub"] = False
    except PlacementInfeasible as e:
        K = max(sheet.values()) + 1
        z = {k: k * float(CFG.output.g_min_mm) for k in range(K)}
        rec.update(stub=True, infeasible=str(e), reassign_s=0.0, z_max_mm=_z_max(z))
        return Placement(
            z=z, stub=True, sheet=sheet, reassigned=False, record=rec, infeasible=str(e)
        )

    drop = redundant_nonadj(sheet, resolved, z, merge_groups)
    rec.update(n_redundant=len(drop), redundant=[list(e) for e in drop], reassigned=False)
    if not drop:
        rec.update(reassign_s=0.0, z_max_mm=_z_max(z))
        return Placement(z=z, stub=False, sheet=sheet, reassigned=False, record=rec)
    trimmed = without_edges(resolved, drop)
    t0 = time.perf_counter()
    a = solve_assignment_curve(graph, trimmed, merge_groups, labels, scope=scope, ks=[K])
    cost, found, full = a.cost, a.found, a.sheet
    reassign_s = round(time.perf_counter() - t0, 3)
    try:
        z2 = place(full, trimmed, scope=scope)
    except PlacementInfeasible as e:
        rec["reassign_infeasible"] = str(e)
        rec.update(reassign_s=reassign_s, z_max_mm=_z_max(z))
        return Placement(
            z=z, stub=False, sheet=sheet, reassigned=False, record=rec, reassign_infeasible=str(e)
        )
    again = reviolated(full, resolved, z2, drop)
    chosen = a.chosen
    rec.update(
        reassigned=True,
        K_after=cost.K,
        n_sheets_after=len(set(full.values())),
        total_cost_after=found.total,
        **{f"{k}_after": chosen[k] for k in REASSIGN_METRICS},
        n_reviolated=len(again),
        reviolated=[list(e) for e in again],
        reassign_s=reassign_s,
        z_max_mm=_z_max(z2),
    )
    return Placement(z=z2, stub=False, sheet=full, reassigned=True, record=rec)


def _z_max(z: dict[int, float]) -> float:
    """z 최대 [mm] (``z_mm`` 과 같은 4 자리 반올림)."""
    return round(max(z.values()), 4)

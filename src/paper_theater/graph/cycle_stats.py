"""순환 통계와 G1 판정 (Y2-2 ~ Y2-7).

입력은 :class:`RegionGraph` 다 (Y2-7 τ 스윕만 라벨맵·깊이맵을 받아 병합부터 한다).
간선 범위(adj / all)는 ``cycles.scope_graph`` 하나로 정한다 — JSON 의 ``scc_id_*``,
뷰의 ``scc.ts``, 여기 CSV 가 같은 규칙을 쓰므로 J2-4 대조에서 기준 차이가 생기지 않는다.

CSV 열 정의는 ``docs/handoff-week2.md`` 「② 순환 통계 CSV」를 그대로 따른다
(:data:`CSV_COLUMNS`). 원인 분류와 최소 시트 수는 그 정의에 없는 열이라
:data:`EXTRA_COLUMNS` 로 따로 낸다.

G1 기준은 ``docs/gates.md`` 에 고정돼 있다 — 인접 간선, 크기 3 이상 SCC 를
포함한 이미지 비율 10 % 이상.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

import networkx as nx

from paper_theater.graph.bounds import condensed_min_sheets
from paper_theater.graph.cycles import EdgeScope, cyclic_components, scope_graph
from paper_theater.graph.structures import RegionGraph

if TYPE_CHECKING:
    import numpy as np

MIN_SCC = 3
"""docs/gates.md G1 — 이보다 작은 강결합 성분은 판정에 세지 않는다."""

G1_MIN_PCT = 10.0
"""docs/gates.md G1 — 크기 MIN_SCC 이상 SCC 를 포함한 이미지 비율 기준 [%]."""

JUDGED_SCOPE: EdgeScope = "adj"
"""G1 판정값의 간선 범위. all 은 참고값이다."""

CSV_COLUMNS = (
    "image_id",
    "edge_scope",
    "n_vertices",
    "n_edges",
    "n_scc_ge2",
    "n_scc_ge3",
    "max_scc_size",
    "scc_sizes",
    "scc_members",
    "has_scc_ge3",
    "has_cycle_ge3",
)
"""handoff-week2.md 의 cycle_stats.csv 열. 순서도 같다."""

EXTRA_COLUMNS = (
    "image_id",
    "edge_scope",
    "min_sheets",
    "longest_path",
    "cause_tau",
    "n_region_depth_variation",
    "n_estimation",
    "scc_causes",
    "scc_max_range_area_pct",
)
"""cycle_extra.csv 열 (Y2-5, Y2-6). handoff 열 정의를 건드리지 않으려고 따로 둔다."""

REGION_DEPTH_VARIATION = "region_depth_variation"
"""영역 내부 깊이 변화 기인 — 성분 안에 내부 깊이 범위가 τ 를 넘는 영역이 있다.

분할 입도 문제라고 단정하지 않는다. 범위 필터와 같은 기준이라 진짜 물체(합성 표본의
손바닥, 범위 0.505, 면적 8.3 %)도 분할 실패(p041 영역 5, 범위 0.569, 면적 52.3 %)도
여기에 들어간다. 둘을 가른 것은 면적이라 ``max_range_area_pct`` 를 함께 기록한다.
"""

ESTIMATION = "estimation"
"""추정 오류 기인 — 성분 안 모든 영역의 내부 깊이 범위가 τ 이하다."""


class CycleInvariantError(AssertionError):
    """크기 3 이상 SCC 와 길이 3 이상 순환이 어긋났다 (평행 간선 버그)."""


# ---------------------------------------------------------------------------
# 필터 (참고값용. 판정값은 필터를 끈 값이다)
# ---------------------------------------------------------------------------


def region_depth_range(g: RegionGraph, region_id: int) -> float:
    """영역 내부 깊이 범위 p90 - p10. vertices_from_labels 가 min/max 에 p10/p90 을 넣는다."""
    v = g.nx.nodes[region_id]["vertex"]
    return v.depth_max - v.depth_min


def filter_graph(
    g: RegionGraph,
    *,
    min_boundary: int = 0,
    max_range: float | None = None,
    max_area_pct: float | None = None,
) -> RegionGraph:
    """영역과 간선을 걸러 낸 사본. 기본값이면 전부 끄기라 원본과 같은 그래프가 된다.

    - ``min_boundary``  공유 경계가 이 화소 수 미만인 adj 간선을 뺀다 (nonadj 는 경계가 없어 남긴다)
    - ``max_range``     내부 깊이 범위가 이 값을 넘는 영역을 뺀다 (그 영역의 간선도)
    - ``max_area_pct``  화면의 이 % 를 넘는 영역을 뺀다

    깊이 범위 필터는 진짜 순환도 지운다 (tests/fixtures 의 손바닥). 분할 실패를
    골라내려면 면적 필터가 맞다 — scripts/gates/g1_cycles.py 머리말 참고.
    """
    limit_px = None if max_area_pct is None else max_area_pct / 100 * g.width * g.height
    kept = [
        v
        for v in g.vertices
        if (max_range is None or v.depth_max - v.depth_min <= max_range)
        and (limit_px is None or v.area <= limit_px)
    ]
    ids = {v.region_id for v in kept}

    def short(length: int | None) -> bool:
        return length is not None and length < min_boundary

    out = RegionGraph(g.width, g.height, g.image_id)
    for v in kept:
        out.add_vertex(v)
    for e in g.edges:
        if e.u in ids and e.v in ids and not short(e.boundary_len):
            out.add_edge(e)
    for p in g.undecided:
        if p.a in ids and p.b in ids and not short(p.boundary_len):
            out.add_undecided(p)
    return out


# ---------------------------------------------------------------------------
# 한 장 (Y2-2, Y2-3, Y2-4)
# ---------------------------------------------------------------------------


def _has_cycle_ge3(sub: nx.DiGraph, components: list[list[int]]) -> bool:
    """길이 3 이상 순환이 있는지. SCC 크기와 **따로** 구해 서로 검산한다."""
    two_cycles = [(u, v) for u, v in sub.edges if u < v and sub.has_edge(v, u)]
    if two_cycles:
        raise CycleInvariantError(
            f"pair has edges in both directions: {two_cycles[:5]} — "
            "RegionGraph should allow only one live edge per pair"
        )
    # 2-순환이 없으니 찾은 순환은 전부 길이 3 이상이다. 그래도 길이를 직접 본다
    return any(len(nx.find_cycle(sub.subgraph(c))) >= MIN_SCC for c in components)


def cycle_row(g: RegionGraph, scope: EdgeScope) -> dict[str, Any]:
    """cycle_stats.csv 한 줄. 성분 순서는 JSON scc_id_* 번호와 같다 (최솟값 오름차순)."""
    sub = scope_graph(g, scope)
    components = cyclic_components(sub)
    sizes = [len(c) for c in components]
    has_scc_ge3 = any(s >= MIN_SCC for s in sizes)
    has_cycle_ge3 = _has_cycle_ge3(sub, components)
    if has_scc_ge3 != has_cycle_ge3:
        raise CycleInvariantError(
            f"{g.image_id} {scope}: has_scc_ge3={has_scc_ge3} but has_cycle_ge3={has_cycle_ge3}"
        )
    return {
        "image_id": g.image_id,
        "edge_scope": scope,
        "n_vertices": len(g),
        "n_edges": sub.number_of_edges(),
        "n_scc_ge2": len(components),
        "n_scc_ge3": sum(1 for s in sizes if s >= MIN_SCC),
        # 순환이 없어도 정점이 있으면 SCC 는 크기 1 이다
        "max_scc_size": max(sizes, default=1 if len(g) else 0),
        "scc_sizes": ";".join(map(str, sizes)),
        "scc_members": "|".join(",".join(map(str, c)) for c in components),
        "has_scc_ge3": int(has_scc_ge3),
        "has_cycle_ge3": int(has_cycle_ge3),
    }


def cycle_rows(g: RegionGraph) -> list[dict[str, Any]]:
    """한 이미지의 adj / all 두 줄."""
    return [cycle_row(g, "adj"), cycle_row(g, "all")]


# ---------------------------------------------------------------------------
# 원인 분류와 최소 시트 수 (Y2-5, Y2-6)
# ---------------------------------------------------------------------------


def classify_cycles(g: RegionGraph, scope: EdgeScope, tau: float | None) -> list[dict[str, Any]]:
    """순환 성분마다 원인. tau 가 None 이면 분류하지 않고 빈 목록.

    성분 안에 내부 깊이 범위가 τ 를 **넘는** 영역이 하나라도 있으면 영역 내부 깊이 변화
    기인 (한 영역에 깊이가 여럿이라 이웃마다 다르게 비교됐을 수 있다), 없으면 추정 오류 기인.
    ``max_range_area_pct`` 는 max_range 를 낸 영역이 이미지에서 차지하는 비율 [%] 이다.
    면적으로 분류를 나누지는 않는다 (근거 표본이 둘뿐) — 기록만 한다.
    τ 는 병합 기준과 같은 값을 쓴다 (merge.py — 병합 후 범위 ≤ τ).
    범위는 정확한 백분위다. merge.py 는 히스토그램 근사라 병합 영역이 여기서 τ 를 살짝 넘을 수 있다.
    """
    if tau is None:
        return []
    out = []
    for c in cyclic_components(scope_graph(g, scope)):
        widest_id = max(c, key=lambda rid: region_depth_range(g, rid))
        widest = region_depth_range(g, widest_id)
        area = g.nx.nodes[widest_id]["vertex"].area
        out.append(
            {
                "members": c,
                "size": len(c),
                "max_range": round(widest, 5),
                "max_range_area_pct": round(100 * area / (g.width * g.height), 2),
                "cause": REGION_DEPTH_VARIATION if widest > tau else ESTIMATION,
            }
        )
    return out


def extra_row(g: RegionGraph, scope: EdgeScope, tau: float | None) -> dict[str, Any]:
    """cycle_extra.csv 한 줄. 원인 열은 tau 가 없으면 비운다."""
    sheets = condensed_min_sheets(scope_graph(g, scope))
    causes = classify_cycles(g, scope, tau)
    return {
        "image_id": g.image_id,
        "edge_scope": scope,
        "min_sheets": sheets,
        "longest_path": max(sheets - 1, 0),
        "cause_tau": tau,
        "n_region_depth_variation": None
        if tau is None
        else sum(c["cause"] == REGION_DEPTH_VARIATION for c in causes),
        "n_estimation": None if tau is None else sum(c["cause"] == ESTIMATION for c in causes),
        "scc_causes": None if tau is None else "|".join(c["cause"] for c in causes),
        "scc_max_range_area_pct": None
        if tau is None
        else "|".join(str(c["max_range_area_pct"]) for c in causes),
    }


# ---------------------------------------------------------------------------
# 여러 장 (Y2-2, Y2-3, Y2-4 요약)
# ---------------------------------------------------------------------------


def scc_size_hist(rows: Iterable[dict[str, Any]], scope: EdgeScope) -> dict[int, int]:
    """순환 성분 크기 → 개수 (크기 2 이상). Y2-2."""
    counts: Counter[int] = Counter()
    for row in rows:
        if row["edge_scope"] == scope and row["scc_sizes"]:
            counts.update(int(s) for s in row["scc_sizes"].split(";"))
    return dict(sorted(counts.items()))


def g1_summary(rows: Iterable[dict[str, Any]], scope: EdgeScope = JUDGED_SCOPE) -> dict[str, Any]:
    """크기 3 이상 SCC / 길이 3 이상 순환을 가진 이미지 비율. Y2-3, Y2-4.

    ``passed`` 는 scope 가 판정 범위(adj)일 때만 채운다. all 은 참고값이라 None.
    """
    picked = [row for row in rows if row["edge_scope"] == scope]
    n = len(picked)
    n_scc = sum(row["has_scc_ge3"] for row in picked)
    n_cycle = sum(row["has_cycle_ge3"] for row in picked)
    pct = 100 * n_scc / n if n else None
    return {
        "edge_scope": scope,
        "num_images": n,
        "num_scc_ge3": n_scc,
        "pct_scc_ge3": pct,
        "num_cycle_ge3": n_cycle,
        "pct_cycle_ge3": 100 * n_cycle / n if n else None,
        "passed": (pct >= G1_MIN_PCT) if scope == JUDGED_SCOPE and pct is not None else None,
    }


# ---------------------------------------------------------------------------
# Y2-7 — 병합 전·후 비교 (τ 스윕)
# ---------------------------------------------------------------------------


def merge_comparison(
    before: RegionGraph, after: RegionGraph, scope: EdgeScope = JUDGED_SCOPE
) -> dict[str, Any]:
    """병합 전·후 비교 (docs/gates.md G1 「함께 기록할 것」).

    - ``n0`` / ``n1``  병합 전·후 정점 수 N₀ / N₁
    - ``c0`` / ``c1``  병합 전·후 크기 3 이상 SCC 수 C₀ / C₁ (``cycle_row`` 의 ``n_scc_ge3``)

    기본 범위는 adj 다. all 은 참고값으로 scope 를 바꿔 따로 낸다.
    """
    if before.image_id != after.image_id:
        raise ValueError(f"병합 전·후 image_id 가 다르다: {before.image_id!r} vs {after.image_id!r}")
    row0, row1 = cycle_row(before, scope), cycle_row(after, scope)
    return {
        "image_id": before.image_id,
        "edge_scope": scope,
        "n0": row0["n_vertices"],
        "c0": row0["n_scc_ge3"],
        "n1": row1["n_vertices"],
        "c1": row1["n_scc_ge3"],
    }


MERGE_SWEEP_COLUMNS = (
    "image_id",
    "edge_scope",
    "tau",
    "n0",
    "c0",
    "n1",
    "c1",
    "n_merges",
    "t0_s",
    "t1_s",
)
"""merge_sweep.csv 열 (Y2-7, Y2-8). handoff-week2.md 「τ 스윕 CSV」와 순서가 같다.

**참고 표다.** G1 판정값은 병합 전 그래프(τ 없음, adj)로 고정돼 있고, 이 표로
판정용 τ 를 고르지 않는다 (docs/gates.md G1).

``t0_s`` / ``t1_s`` 는 병합 전·후 그래프의 그리디 배정 풀이 시간 [s] 이다 (Y2-8,
``graph/assign_greedy.py``). 그 줄의 edge_scope 간선만 쓴다.
"""


def merge_sweep_rows(
    labels: np.ndarray,
    depth: np.ndarray,
    *,
    image_id: str,
    taus: Iterable[float] | None = None,
) -> list[dict[str, Any]]:
    """병합 전 라벨맵 하나를 τ 마다 병합해 merge_sweep.csv 줄을 만든다 (τ 마다 adj / all 두 줄).

    병합 전·후 그래프는 둘 다 ``graph_from_labels`` 로 만든다 — 경계를 라벨맵에서
    세므로 τ 폴더마다 boundary.npz 가 따로 필요 없다. ``taus`` 가 None 이면
    ``config.merge_tau_sweep``.

    병합 전 풀이 시간 t0 는 범위마다 한 번만 재서 모든 τ 줄에 같은 값을 넣는다.
    """
    from paper_theater.graph.assign_greedy import timed_greedy_assign
    from paper_theater.graph.from_relation import graph_from_labels
    from paper_theater.pixel.merge import sweep_tau

    before = graph_from_labels(labels, depth, image_id=image_id)
    t0 = {scope: timed_greedy_assign(before, scope)[1] for scope in ("adj", "all")}
    rows = []
    for r in sweep_tau(labels, depth, None if taus is None else list(taus)):
        after = graph_from_labels(r.labels, depth, image_id=image_id)
        if len(after) != r.n_after:
            raise ValueError(f"{image_id} τ={r.tau}: 정점 {len(after)}개 ≠ 병합 결과 {r.n_after}개")
        for scope in ("adj", "all"):
            row = {
                **merge_comparison(before, after, scope),
                "tau": r.tau,
                "n_merges": r.n_merges,
                "t0_s": round(t0[scope], 6),
                "t1_s": round(timed_greedy_assign(after, scope)[1], 6),
            }
            rows.append({col: row[col] for col in MERGE_SWEEP_COLUMNS})
    return rows

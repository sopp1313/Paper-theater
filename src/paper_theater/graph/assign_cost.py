"""배정 비용 — 영역별 · 시트별 비용표와 시트 수 고르기 (Y5-7, 제안서 3.2).

담당: 이예은 · 작업 항목: Y5-7 · 받는 쪽: 이윤교 (L6-5 Ishikawa, L6-6 비용표)

정의는 docs/assign-cost.md 가 정본이다. 여기는 그 정의를 그대로 옮긴 것이다.

    cost(sheet) = Σ_{u→v, sheet[u] = sheet[v]} w_uv        같은 시트에 놓인 가림 쌍 [px]
                + λ_d · Σ_v area_v · (d_v − c_{sheet[v]})²    깊이 왜곡
                + λ_s · Σ_{(a,b) ∈ P, sheet[a] ≠ sheet[b]} L_ab 분절 [px]

    제약  sheet[u] ≤ sheet[v]              (u 가 v 를 가린다)
          sheet[v] − sheet[u] ≤ G_uv      (간격 상한, 인접 간선만, ``assign_ilp.gap_limits``)

``P`` 는 가림이 아닌데 시트가 갈라지면 절단선이 보이는 인접 쌍이다 (:func:`seam_pairs`) —
방향 미정 인접 쌍과 분할로 생긴 형제 조각 쌍. ``L`` 은 그 경계 길이 [px] 다.

``c_k`` 는 시트 k 의 중심 깊이다. 같은 K 로 깊이 구간 제약 동적 계획법 비교군
(``baselines/interval_dp.py``, ``cost="depth_var"``) 을 풀어 나온 구간마다의 면적 가중 평균
깊이로 둔다. 그래서 그 비교군의 배정에 이 깊이 왜곡을 재면 비교군의 비용과 정확히 같고
(λ_d = 1 일 때), 두 방법을 같은 잣대로 잰 것이 된다.

:func:`assign_cost` 가 돌려주는 네 가지 (``unary`` · ``order`` · ``same_sheet_penalty`` ·
``max_gap``) 는 ``graph/ishikawa.py`` ``solve_ishikawa`` 의 입력과 이름 · 형식이 같다.
``graph/assign_ilp.py`` ``solve_assign`` 에는 ``unary`` · ``max_gap`` · ``seam`` (= ``seam_penalty``)
을 그대로 넣는다 (``order`` 와 ``same_sheet_penalty`` 는 거기서 그래프의 간선과 w 로 읽는다).
분절 항 ``seam_penalty`` 는 Ishikawa 에는 아직 넣지 않는다 — 「다르면 벌점」 은 시트 차의 볼록
함수가 아니라 그 정확해가 성립하지 않는다.

시트 수
-------
K 는 미리 정하지 않는다. 중심 깊이가 K 에 따라 달라지므로 K 마다 비용표가 다르고,
K = 1 부터 올리며 풀어 총비용이 가장 낮은 K 를 고른다 (:func:`cost_curve` · :func:`best_k`).
연결성과 간격 상한 때문에 실제로 쓸 수 있는 시트가 K 보다 적으면, K 장을 다 쓴다고 보고 놓은
중심과 어긋나 깊이 왜곡이 커진다 — 곡선이 다시 오르는 지점이 「그 그림이 쓸 수 있는 시트 수」다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from paper_theater.baselines.interval_dp import solve_interval_dp
from paper_theater.config import CFG
from paper_theater.graph.assign_ilp import gap_limits, timed_solve_assign
from paper_theater.graph.connectivity import Connectivity
from paper_theater.graph.cycles import EdgeScope, scope_graph
from paper_theater.graph.structures import RegionGraph

__all__ = [
    "AssignCost",
    "CurveRow",
    "assign_cost",
    "best_k",
    "compact_sheets",
    "cost_curve",
    "depth_unary",
    "seam_pairs",
    "sheet_centers",
]


def _weight(weight: float | None) -> float:
    lam = CFG.optimization.depth_distortion_weight if weight is None else weight
    if not lam >= 0:
        raise ValueError(f"weight must be >= 0, got {lam}")
    return float(lam)


def _seam_weight(weight: float | None) -> float:
    lam = CFG.optimization.seam_weight if weight is None else weight
    if not lam >= 0:
        raise ValueError(f"seam_weight must be >= 0, got {lam}")
    return float(lam)


def seam_pairs(
    graph: RegionGraph, groups: Iterable[Iterable[int]] = ()
) -> dict[tuple[int, int], int]:
    """분절 쌍 ``{(a, b): L}`` (a < b, L 은 경계 길이 px).

    대상은 인접 쌍 가운데 (가) 방향 미정 쌍과 (나) 두 정점의 ``split_from`` 이 같은 쌍 (분할로
    생긴 형제 조각) 이다. (나) 는 간선이 살아 있든 지워졌든 미정이든 센다. 두 조건에 모두
    해당해도 한 번만 센다. ``metrics/seam_length.py`` 가 분자로 세는 쌍과 같다.

    ``graph`` 는 **병합 그룹을 축약하기 전** 그래프다. ``contract_merge_groups`` 는 병합한 정점의
    ``split_from`` 을 지우고 다른 간선과 겹치는 미정 쌍을 버리므로, 축약 뒤 그래프에서 세면 쌍을
    잃는다. ``groups`` (보통 ``CycleResolution.merge_groups``) 를 주면 쌍의 끝점을 그룹 대표
    (최솟값 id — ``contract_merge_groups`` 와 같다) 로 옮겨 축약 뒤 id 로 돌려준다. 같은 그룹
    안의 쌍은 늘 같은 시트라 빼고, 같은 쌍이 된 것은 L 을 더한다.
    """
    to_rep = {v.region_id: v.region_id for v in graph.vertices}
    for group in groups:
        members = sorted(int(v) for v in group)
        for v in members:
            if v not in to_rep:
                raise ValueError(f"merge group has unknown vertex {v}")
            to_rep[v] = members[0]

    origin = {v.region_id: v.split_from for v in graph.vertices}
    found: dict[tuple[int, int], int] = {}
    for e in graph.edges:  # 살아 있는 간선과 지운 간선 모두
        if e.type != "adj":
            continue
        a, b = min(e.u, e.v), max(e.u, e.v)
        if origin[a] is not None and origin[a] == origin[b]:
            found[(a, b)] = int(e.boundary_len)
    for p in graph.undecided:
        if p.kind == "adj":
            found[(p.a, p.b)] = int(p.boundary_len)

    out: dict[tuple[int, int], int] = {}
    for (a, b), length in sorted(found.items()):
        ra, rb = to_rep[a], to_rep[b]
        if ra == rb:
            continue
        key = (min(ra, rb), max(ra, rb))
        out[key] = out.get(key, 0) + length
    return dict(sorted(out.items()))


def sheet_centers(graph: RegionGraph, K: int) -> list[float]:
    """시트 0..K-1 의 중심 깊이 (길이 K, 오름차순 — 시트 0 이 맨 앞이고 깊이는 클수록 멀다).

    깊이 구간 제약 동적 계획법 (``depth_var``) 이 K 장 이하로 자른 구간마다의 면적 가중 평균
    ``depth_repr`` 이다. 그 풀이가 K 보다 적은 시트를 쓰면 (정점이 K 개보다 적거나, 더 잘라도
    분산이 줄지 않을 때) 남는 뒤쪽 시트는 마지막 중심을 그대로 쓴다.
    """
    result = solve_interval_dp(graph, K, cost="depth_var")
    area = {v.region_id: float(v.area) for v in graph.vertices}
    depth = {v.region_id: float(v.depth_repr) for v in graph.vertices}
    total = [0.0] * result.n_sheets
    moment = [0.0] * result.n_sheets
    for rid in result.order:  # 줄 세운 순서로 더한다 — 같은 입력이면 같은 값
        k = result.sheet[rid]
        total[k] += area[rid]
        moment[k] += area[rid] * depth[rid]
    centers = [m / a for m, a in zip(moment, total, strict=True)]
    return centers + [centers[-1]] * (K - len(centers))


def depth_unary(
    graph: RegionGraph, K: int, *, weight: float | None = None
) -> dict[int, list[float]]:
    """영역별 · 시트별 깊이 왜곡 비용표 ``{region_id: [cost_0, …, cost_{K-1}]}``.

    ``cost_k = λ_d · area · (depth_repr − c_k)²``, ``c_k`` 는 :func:`sheet_centers`.
    ``weight`` (λ_d) 기본값은 ``CFG.optimization.depth_distortion_weight``. 값은 모두 0 이상이다.

    병합 그룹을 축약한 그래프를 넣으면 그룹은 합친 면적과 면적 가중 평균 깊이로 한 영역처럼
    센다. 그룹 안의 깊이 흩어짐은 어느 시트에 놓든 같은 상수라 뺐다.
    """
    lam = _weight(weight)
    centers = sheet_centers(graph, K)
    return {
        v.region_id: [
            lam * float(v.area) * (float(v.depth_repr) - c) ** 2 for c in centers
        ]
        for v in graph.vertices
    }


@dataclass(frozen=True)
class AssignCost:
    """배정 문제 하나의 비용 입력. ``solve_ishikawa`` 의 인자와 이름 · 형식이 같다."""

    K: int
    scope: EdgeScope
    weight: float
    """λ_d."""
    centers: tuple[float, ...]
    """시트별 중심 깊이 (길이 K)."""
    unary: dict[int, list[float]]
    """``{region_id: [K 개]}`` — 깊이 왜곡."""
    order: tuple[tuple[int, int], ...]
    """``(u, v)`` — u 가 앞. ``sheet[u] ≤ sheet[v]``. scope 범위의 살아 있는 간선 전부."""
    same_sheet_penalty: dict[tuple[int, int], float]
    """``{(u, v): w}`` — 그 쌍이 같은 시트에 놓이면 내는 값 [px]. ``order`` 와 같은 쌍."""
    max_gap: dict[tuple[int, int], int]
    """``{(u, v): G}`` — ``sheet[v] − sheet[u] ≤ G``. ``order`` 중 인접 간선만 (``assign_ilp.gap_limits``)."""
    seam_weight: float = 0.0
    """λ_s."""
    seam_penalty: dict[tuple[int, int], float] = field(default_factory=dict)
    """``{(a, b): λ_s · L}`` (a < b) — 그 쌍이 **다른** 시트에 놓이면 내는 값 [px].
    :func:`seam_pairs` 에 λ_s 를 곱한 것. λ_s = 0 이면 비어 있다."""

    def pair_cost(self, sheet: Mapping[int, int]) -> float:
        """같은 시트에 놓인 가림 쌍의 w 합 [px]."""
        return sum(
            (
                w
                for (u, v), w in self.same_sheet_penalty.items()
                if sheet[u] == sheet[v]
            ),
            0.0,
        )

    def seam_cost(self, sheet: Mapping[int, int]) -> float:
        """다른 시트에 놓인 분절 쌍의 ``λ_s · L`` 합 [px]."""
        return sum(
            (p for (a, b), p in self.seam_penalty.items() if sheet[a] != sheet[b]),
            0.0,
        )

    def depth_cost(self, sheet: Mapping[int, int]) -> float:
        """깊이 왜곡 (λ_d 를 곱한 값)."""
        return sum((self.unary[v][sheet[v]] for v in sorted(sheet)), 0.0)

    def total(self, sheet: Mapping[int, int]) -> float:
        """배정 ``sheet`` 의 비용을 정의대로 센다 (제약은 보지 않는다)."""
        return self.pair_cost(sheet) + self.depth_cost(sheet) + self.seam_cost(sheet)


def assign_cost(
    graph: RegionGraph,
    K: int,
    scope: EdgeScope = "all",
    *,
    weight: float | None = None,
    seam_weight: float | None = None,
    seams: Mapping[tuple[int, int], int] | None = None,
) -> AssignCost:
    """그래프와 K 에서 배정 비용 입력 한 벌을 만든다.

    ``graph`` 는 풀이에 넘기는 그래프다 (순환을 풀고 병합 그룹을 축약한 뒤). 키가 그 그래프의
    region_id 와 간선이라, 축약 전 그래프로 만들면 풀이와 맞지 않는다.

    ``seams`` 는 분절 쌍 ``{(a, b): L}`` (:func:`seam_pairs`). 안 주면 ``seam_pairs(graph)`` 다 —
    병합 그룹이 없으면 그것으로 맞다. 병합 그룹이 있으면 축약 전 그래프에서
    ``seam_pairs(resolved, groups)`` 로 세어 넘긴다 (축약하면 쌍을 잃는다).
    ``seam_weight`` (λ_s) 기본값은 ``CFG.optimization.seam_weight``.
    """
    lam = _weight(weight)
    lam_s = _seam_weight(seam_weight)
    sub = scope_graph(graph, scope)
    order = tuple(sorted(sub.edges))
    if seams is None:
        seams = seam_pairs(graph)
    ids = set(graph.nx.nodes)
    seam_penalty: dict[tuple[int, int], float] = {}
    if lam_s > 0:
        for (a, b), length in sorted(seams.items()):
            if a not in ids or b not in ids:
                raise ValueError(f"seam pair ({a}, {b}) has a vertex not in graph")
            if a == b:
                raise ValueError(f"seam pair ({a}, {b}) is a self pair")
            key = (min(a, b), max(a, b))
            if length > 0:
                seam_penalty[key] = seam_penalty.get(key, 0.0) + lam_s * float(length)
    return AssignCost(
        K=K,
        scope=scope,
        weight=lam,
        centers=tuple(sheet_centers(graph, K)),
        unary=depth_unary(graph, K, weight=lam),
        order=order,
        same_sheet_penalty={
            (u, v): float(graph.nx.edges[u, v]["edge"].w) for u, v in order
        },
        max_gap=gap_limits(graph),
        seam_weight=lam_s,
        seam_penalty=dict(sorted(seam_penalty.items())),
    )


@dataclass(frozen=True)
class CurveRow:
    """시트 수 K 하나에서 정수계획을 푼 결과."""

    K: int
    cost: float
    """총비용. 해를 못 찾았으면 inf."""
    pair_cost: float
    """그중 같은 시트에 놓인 가림 쌍의 w 합 [px]."""
    depth_cost: float
    """그중 깊이 왜곡 (λ_d 를 곱한 값)."""
    seam_cost: float
    """그중 분절 (λ_s 를 곱한 값)."""
    n_used: int
    """실제로 쓴 시트 수. 해가 없으면 0."""
    proven: bool
    lower_bound: float
    seconds: float
    sheet: dict[int, int] | None


def cost_curve(
    graph: RegionGraph,
    scope: EdgeScope = "all",
    *,
    ks: Iterable[int] | None = None,
    connectivity: Connectivity | None = None,
    weight: float | None = None,
    seam_weight: float | None = None,
    seams: Mapping[tuple[int, int], int] | None = None,
    time_limit_s: float | None = None,
    max_vertices: int | None = None,
) -> list[CurveRow]:
    """K 마다 비용표를 만들고 정수계획으로 풀어 총비용 곡선을 낸다.

    ``ks`` 기본값은 ``1 .. CFG.max_sheets_by_thickness``. K 마다 :func:`assign_cost` 의
    ``unary`` · ``max_gap`` · ``seam_penalty`` 와 ``connectivity`` 를 ``timed_solve_assign`` 에
    넣는다. ``seam_weight`` · ``seams`` 는 :func:`assign_cost` 와 같다.
    ``time_limit_s`` 는 K 하나당 제한이다.
    """
    if ks is None:
        ks = range(1, CFG.max_sheets_by_thickness + 1)
    if seams is None:
        seams = seam_pairs(graph)
    rows = []
    for K in ks:
        cost = assign_cost(
            graph, K, scope, weight=weight, seam_weight=seam_weight, seams=seams
        )
        res, t1, t2 = timed_solve_assign(
            graph,
            K,
            scope,
            unary=cost.unary,
            max_gap=cost.max_gap,
            seam=cost.seam_penalty,
            connectivity=connectivity,
            time_limit_s=time_limit_s,
            max_vertices=max_vertices,
        )
        if res.sheet is None:
            pair = depth = seam = float("inf")
            used = 0
        else:
            pair = cost.pair_cost(res.sheet)
            seam = cost.seam_cost(res.sheet)
            depth = res.cost - pair - seam
            used = len(set(res.sheet.values()))
        rows.append(
            CurveRow(
                K=K,
                cost=res.cost,
                pair_cost=pair,
                depth_cost=depth,
                seam_cost=seam,
                n_used=used,
                proven=res.proven,
                lower_bound=res.lower_bound,
                seconds=t1 + t2,
                sheet=res.sheet,
            )
        )
    return rows


def compact_sheets(sheet: Mapping[int, int]) -> dict[int, int]:
    """빈 시트를 지우고 번호를 앞으로 당긴다 (쓴 시트가 ``0..n-1`` 이 되게).

    고른 K 보다 적은 시트를 쓴 배정을 ``geometry.place`` 나 도면 쪽에 넘기기 전에 쓴다.
    영역끼리 같은 시트인지 · 앞뒤인지는 그대로라 순서와 연결성이 유지되고, 시트 차는 줄기만
    하므로 간격 상한도 유지된다. 깊이 왜곡은 번호에 매인 값이라 이 뒤에는 다시 재지 않는다.
    """
    renumber = {k: i for i, k in enumerate(sorted(set(sheet.values())))}
    return {v: renumber[k] for v, k in sorted(sheet.items())}


def best_k(rows: Iterable[CurveRow]) -> CurveRow | None:
    """총비용이 가장 낮은 행. 동률이면 K 가 작은 쪽. 해가 있는 행이 없으면 None.

    증명되지 않은 행 (``proven=False``) 도 후보다 — 그 비용은 찾은 해의 값이라 실제로 얻을 수
    있다. 다만 증명된 최솟값이라고 보고하려면 고른 행과 그보다 비용이 낮을 수 있는 행
    (``lower_bound`` 가 더 작은 행) 이 모두 증명됐는지 따로 봐야 한다.
    """
    solved = [r for r in rows if r.sheet is not None]
    return min(solved, key=lambda r: (r.cost, r.K)) if solved else None

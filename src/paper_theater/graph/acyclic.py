"""순환 해소 — 간선 삭제 · 병합 중 싼 쪽을 고르는 그리디 근사 (Y4-2, Y4-3, Y4-4).

담당: 이예은 · 작업 항목: Y4-2 (merge_loss), Y4-3 (resolve_cycles), Y4-4 (merge_all_sccs)

순환 성분(SCC)마다 두 가지 처리의 비용을 재서 낮은 쪽을 고른다 (제안서 3.1).

- 삭제: w 가 낮은 간선부터 지워 성분을 비순환으로 만든다. 비용은 지운 간선의 w 합 [px].
  다 지운 뒤 다시 넣어도 순환이 생기지 않는 간선은 복원한다.
- 병합: 간선을 지우지 않고 성분을 남겨 둔다. 남은 SCC 가 곧 병합 그룹이다.
  비용은 ``λ · 병합 손실`` 이고 병합 손실 = 성분의 내부 깊이 범위 × 내부 가림 경계 길이
  (깊이 × px). λ 는 ``CFG.optimization.merge_loss_scale`` (1.0) 로 두 단위를 맞춘다.

병합 비용이 삭제 비용보다 **작을 때만** 병합한다 (동률은 삭제 — 정점을 보존한다).

``split=`` 을 주면 세 번째 선택지 **분할** 이 더해진다 (Y6-5, ``graph/acyclic_split.py``). 성분 안의
영역 하나를 둘 이상으로 잘라, 「λ_s · 절단선 길이 + 자른 뒤 남은 순환의 삭제 비용」 이 삭제 · 병합
보다 **작을 때만** 자른다. 자르면 정점과 라벨맵이 바뀌므로 반환 그래프의 정점이 입력과 달라지고,
새 라벨맵은 :attr:`CycleResolution.labels` 에 담긴다.

내부 adj 경계 길이 합이 0 인 성분 (nonadj 간선만으로 이룬 순환) 은 병합 후보에서 **제외하고
삭제로 처리한다** (2026-10-06 확정). 병합 손실이 0 이라 항상 병합이 이기게 되는데, 비인접
간선은 보수적 추정이라 먼저 끊는 것이 원래 설계이기 때문이다 (``from_relation.edge_weight``,
ε·|Δd|). 이렇게 삭제가 강제된 성분은 :attr:`ComponentResolution.forced_delete` 가 True 다.
adj 와 nonadj 가 섞여 경계 합이 0 보다 크면 보통 규칙대로 비용을 비교한다.

간선 범위
--------
``scope`` 는 순환을 찾고 지우는 범위다. 기본은 ``"all"`` 이다. ``"adj"`` 는 인접 간선만
보고 해소하며 nonadj 간선은 건드리지 않는다 — 그래서 all 범위에는 순환이 남을 수 있고,
그것은 병합을 고른 성분(의도한 순환)과 달리 :attr:`CycleResolution.unresolved` 에 담긴다.

병합 그룹이 있으면 반환 그래프의 살아 있는 간선은 DAG 가 아니다. 순서 제약을 DAG 로
받는 쪽 (``assign_ilp.assign`` 등) 에는 :func:`contract_merge_groups` 로 그룹을 정점
하나로 축약해서 넘긴다.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal

import networkx as nx

from paper_theater.config import CFG
from paper_theater.graph.bounds import condensed_levels
from paper_theater.graph.cycles import EdgeScope, cyclic_components, scope_graph
from paper_theater.graph.structures import Edge, RegionGraph, Vertex

if TYPE_CHECKING:
    import numpy as np

    from paper_theater.graph.acyclic_split import SplitInput

__all__ = [
    "ComponentResolution",
    "CycleResolution",
    "contract_merge_groups",
    "merge_all_sccs",
    "merge_loss",
    "resolve_cycles",
]


# ---------------------------------------------------------------------------
# 병합 손실 (Y4-2)
# ---------------------------------------------------------------------------


def _check_members(g: RegionGraph, component: Iterable[int]) -> list[int]:
    members = sorted(set(component))
    if not members:
        raise ValueError("component must not be empty")
    for rid in members:
        if rid not in g.nx:
            raise ValueError(f"unknown vertex {rid}")
    return members


def _depth_range(g: RegionGraph, members: Sequence[int]) -> float:
    """성분 정점들의 max(depth_max) − min(depth_min). 두 값은 p10 / p90 이다."""
    vs = [g.nx.nodes[rid]["vertex"] for rid in members]
    return max(v.depth_max for v in vs) - min(v.depth_min for v in vs)


def _internal_boundary_len(g: RegionGraph, members: Sequence[int]) -> int:
    """양 끝이 모두 성분 안인 살아 있는 adj 간선의 boundary_len 합.

    nonadj 는 boundary_len 이 None 이라 빠진다. 방향 미정 쌍과 삭제된 간선은 g.nx 에
    없으므로 저절로 빠진다 (가림이 확정되지 않았거나 이미 버린 관계다).
    """
    inside = set(members)
    return sum(
        d["edge"].boundary_len
        for u, v, d in g.nx.edges(data=True)
        if u in inside and v in inside and d["edge"].type == "adj"
    )


def _undecided_boundary_len(g: RegionGraph, members: Sequence[int]) -> int:
    inside = set(members)
    return sum(
        p.boundary_len or 0 for p in g.undecided if p.a in inside and p.b in inside
    )


def merge_loss(
    g: RegionGraph, component: Iterable[int], *, scale: float | None = None
) -> float:
    """성분을 한 시트로 병합할 때의 손실 ``scale · 깊이 범위 × 내부 가림 경계 길이``.

    - 깊이 범위: 성분 정점들의 ``max(depth_max) − min(depth_min)``. 두 값은 p10 / p90 이다.
    - 경계 길이: 양 끝이 모두 성분 안인 살아 있는 adj 간선의 ``boundary_len`` 합 [px].
      nonadj (boundary_len=None) 와 방향 미정 쌍은 넣지 않는다.
    - ``scale`` (λ): 기본은 ``CFG.optimization.merge_loss_scale``. 인자로 바꾸는 것은
      민감도 확인 (참고값) 용이고 판정값은 항상 config 값이다. ``scale=1`` 이면 정의 그대로
      깊이 × px 다.
    """
    lam = CFG.optimization.merge_loss_scale if scale is None else scale
    members = _check_members(g, component)
    return lam * _depth_range(g, members) * _internal_boundary_len(g, members)


# ---------------------------------------------------------------------------
# 순환 해소 (Y4-3)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComponentResolution:
    """순환 성분 하나에서 무엇을 골랐고 비용이 얼마였는지."""

    members: tuple[int, ...]
    """성분의 region_id (오름차순). 분할을 골라도 자르기 **전** id 다."""
    choice: Literal["delete", "merge", "split"]
    deleted: tuple[tuple[int, int], ...]
    """삭제를 고르면 지운 간선 (u, v) (복원 후 최종, (u, v) 순). 병합이면 빈 튜플.
    분할이면 자른 **뒤** 그래프에서 남은 순환을 끊으려고 지운 간선 (조각 id 가 낄 수 있다)."""
    delete_cost: float
    """삭제를 골랐을 때의 비용 — 지운 간선의 w 합 [px]. 고르지 않았어도 계산해 둔다."""
    merge_cost: float
    """병합을 골랐을 때의 비용 — ``λ · depth_range × boundary_len``."""
    depth_range: float
    boundary_len: int
    """병합 손실의 두 인자. 방향 미정 쌍은 넣지 않았다."""
    undecided_boundary_len: int
    """참고값 — 성분 안 방향 미정 쌍의 boundary_len 합. 비용에는 넣지 않았다."""
    forced_delete: bool = False
    """내부 adj 경계 합이 0 이라 병합 후보에서 빠지고 삭제가 강제됐는지."""
    proven: bool | None = None
    """정확해로 풀었을 때 최적이 증명됐는지 (``acyclic_ilp``). 그리디는 None — 증명을 시도하지 않았다."""
    lower_bound: float | None = None
    """이 성분의 최적 비용 (삭제 · 병합 · 분할 중 싼 쪽) 의 하한. 증명되면 :attr:`cost` 와 같다. 그리디는 None."""
    split_cost: float | None = None
    """분할을 골랐을 때의 비용 — ``λ_s · cut_len + 자른 뒤 지운 간선의 w 합``. 분할 선택지를 보지
    않았거나 자를 수 있는 영역이 없으면 None. 분할을 골랐으면 실제로 지운 간선으로 다시 센 값이다."""
    split_region: int | None = None
    """가장 싼 분할 후보 (고르지 않았어도 적는다). 후보가 없으면 None."""
    cut_len: int = 0
    """그 후보의 절단선 길이 [px] (``pixel.split.split_region`` 의 ``cut_visible_len``)."""
    pieces: tuple[int, ...] = ()
    """분할을 골랐으면 자른 조각의 region_id (첫째가 원래 id). 아니면 빈 튜플."""

    @property
    def cost(self) -> float:
        """고른 쪽의 비용."""
        if self.choice == "split":
            assert self.split_cost is not None
            return self.split_cost
        return self.merge_cost if self.choice == "merge" else self.delete_cost


@dataclass(frozen=True)
class CycleResolution:
    """:func:`resolve_cycles` 의 기록. 성분 순서는 ``cycles.cyclic_components`` 와 같다."""

    scope: EdgeScope
    scale: float
    """병합 손실에 쓴 λ."""
    components: tuple[ComponentResolution, ...]
    merge_groups: tuple[tuple[int, ...], ...]
    """병합을 고른 성분. 반환 그래프에 SCC 로 그대로 남아 있다 (의도한 순환)."""
    deleted: tuple[tuple[int, int], ...]
    """삭제한 간선 전부 (u, v) 순."""
    total_cost: float
    """고른 쪽의 비용 합."""
    unresolved: tuple[tuple[int, ...], ...]
    """범위 밖이라 처리하지 않은 순환 성분 — 반환 그래프의 all 범위 SCC 중 병합 그룹이
    아닌 것. ``scope="all"`` 이면 항상 비어 있다."""
    method: Literal["greedy", "ilp"] = "greedy"
    """성분마다 삭제할 간선을 무엇으로 골랐는지. ilp 는 :func:`acyclic_ilp.resolve_cycles_ilp`."""
    labels: np.ndarray | None = field(default=None, compare=False, repr=False)
    """분할 선택지를 봤으면 (``split=``) 자른 뒤의 라벨맵. 아무것도 자르지 않았으면 입력 라벨맵
    그대로다. 분할 선택지를 보지 않았으면 None. 비교 (``==``) 에서는 뺀다 — 같은 입력이면 같은
    배열이고, 그래프 정점이 이미 그 결과를 담는다."""

    @property
    def splits(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """자른 영역마다 (원래 region_id, 조각 id 들)."""
        return tuple(
            (c.split_region, c.pieces)
            for c in self.components
            if c.choice == "split" and c.split_region is not None
        )

    @property
    def has_unresolved(self) -> bool:
        return bool(self.unresolved)

    @property
    def lower_bound(self) -> float | None:
        """성분별 하한의 합. 그리디 (하한 없음) 면 None."""
        if any(c.lower_bound is None for c in self.components):
            return None
        return sum((c.lower_bound for c in self.components), 0.0)

    @property
    def proven(self) -> bool | None:
        """모든 성분의 최적이 증명됐는지. 그리디면 None."""
        if any(c.proven is None for c in self.components):
            return None
        return all(c.proven for c in self.components)


def _delete_min_w(
    sub: nx.DiGraph, w: dict[tuple[int, int], float]
) -> list[tuple[int, int]]:
    """sub 를 비순환으로 만들 때까지 w 가 가장 낮은 간선부터 지운다 (동률은 (u, v) 오름차순).

    sub 는 제자리에서 바뀐다. 지운 간선을 지운 순서대로 돌려준다.
    """
    removed = []
    while True:
        cyc = [(w[e], e) for c in cyclic_components(sub) for e in sub.subgraph(c).edges]
        if not cyc:
            return removed
        _, (u, v) = min(cyc)
        sub.remove_edge(u, v)
        removed.append((u, v))


def _restore_harmless(
    sub: nx.DiGraph, removed: list[tuple[int, int]], w: dict[tuple[int, int], float]
) -> list[tuple[int, int]]:
    """다시 넣어도 순환이 생기지 않는 간선을 복원한다 (w 내림차순, 동률은 (u, v) 오름차순).

    sub 는 제자리에서 바뀐다. 끝까지 지운 채로 남은 간선을 (u, v) 순으로 돌려준다.
    """
    kept_deleted = []
    for u, v in sorted(removed, key=lambda e: (-w[e], e)):
        if nx.has_path(sub, v, u):
            kept_deleted.append((u, v))
        else:
            sub.add_edge(u, v)
    return sorted(kept_deleted)


def _resolve_component(
    g: RegionGraph, sub: nx.DiGraph, members: list[int], lam: float
) -> ComponentResolution:
    inside = sub.subgraph(members)
    w = {(u, v): g.nx.edges[u, v]["edge"].w for u, v in inside.edges}
    work = nx.DiGraph(inside)  # 사본 — sub 는 건드리지 않는다
    removed = _delete_min_w(work, w)
    deleted = _restore_harmless(work, removed, w)

    delete_cost = sum((w[e] for e in deleted), 0.0)
    depth_range = _depth_range(g, members)
    boundary = _internal_boundary_len(g, members)
    merge_cost = lam * depth_range * boundary
    forced = boundary == 0
    choice: Literal["delete", "merge"] = (
        "merge" if not forced and merge_cost < delete_cost else "delete"
    )
    return ComponentResolution(
        members=tuple(members),
        choice=choice,
        deleted=tuple(deleted) if choice == "delete" else (),
        delete_cost=delete_cost,
        merge_cost=merge_cost,
        depth_range=depth_range,
        boundary_len=boundary,
        undecided_boundary_len=_undecided_boundary_len(g, members),
        forced_delete=forced,
    )


def resolve_cycles(
    g: RegionGraph,
    scope: EdgeScope = "all",
    *,
    scale: float | None = None,
    split: SplitInput | None = None,
) -> tuple[RegionGraph, CycleResolution]:
    """순환 성분마다 「간선 삭제」와 「병합」 (과 「분할」) 중 비용이 낮은 쪽을 고른다.

    입력
        g: 순환이 있어도 되는 영역 그래프. 고치지 않는다.
        scope: 순환을 찾고 지울 간선 범위. ``"adj"`` 면 nonadj 는 건드리지 않는다.
        scale: λ. 기본은 ``CFG.optimization.merge_loss_scale`` (민감도 확인용 인자).
        split: 분할 선택지의 입력 (라벨맵 · 깊이맵, ``acyclic_split.SplitInput``). 없으면
            분할을 보지 않는다 (지금까지와 같다). 주면 ``g`` 는 그 라벨맵에서 만든 그래프여야 한다
            (병합 그룹을 축약하기 전, 정점 = 라벨맵의 영역).

    출력
        ``(새 RegionGraph, CycleResolution)``. 새 그래프는 width / height / image_id 와
        정점 · 방향 미정 쌍이 입력과 같고, 삭제를 고른 성분의 지운 간선은
        ``replace(e, deleted=True)`` 로 기록한다. 병합을 고른 성분은 간선을 그대로 둔다 —
        축약하지 않는다 (축약은 :func:`contract_merge_groups`).

        분할을 고른 성분이 있으면 새 그래프의 정점은 자른 뒤의 것이고 (조각의 ``split_from`` 이
        원래 영역), 자른 라벨맵은 ``CycleResolution.labels`` 다.

    보장
        - DAG 를 넣으면 간선이 하나도 지워지지 않는다.
        - 삭제 · 분할을 고른 성분은 scope 범위에서 비순환이 된다.
        - 같은 입력이면 같은 결과다 (동률은 (u, v) 오름차순, 분할 후보는 면적 큰 순 → id 순).
        - 입력 그래프와 라벨맵은 바뀌지 않는다.
    """
    lam = CFG.optimization.merge_loss_scale if scale is None else scale
    sub = scope_graph(g, scope)
    comps = tuple(_resolve_component(g, sub, c, lam) for c in cyclic_components(sub))
    if split is not None:
        from paper_theater.graph.acyclic_split import greedy_delete, with_splits

        return with_splits(g, scope, lam, comps, split, greedy_delete, "greedy")
    return _assemble(g, scope, lam, comps, "greedy")


def _assemble(
    g: RegionGraph,
    scope: EdgeScope,
    lam: float,
    comps: tuple[ComponentResolution, ...],
    method: Literal["greedy", "ilp"],
) -> tuple[RegionGraph, CycleResolution]:
    """성분별 선택으로 새 그래프와 기록을 만든다. 그리디와 정확해 (``acyclic_ilp``) 가 함께 쓴다."""
    deleted = sorted(e for c in comps for e in c.deleted)
    dead = set(deleted)
    out = RegionGraph(g.width, g.height, g.image_id)
    for v in g.vertices:
        out.add_vertex(v)
    for e in g.edges:
        out.add_edge(replace(e, deleted=True) if (e.u, e.v) in dead else e)
    for p in g.undecided:
        out.add_undecided(p)

    merge_groups = tuple(c.members for c in comps if c.choice == "merge")
    unresolved = tuple(
        tuple(c)
        for c in cyclic_components(scope_graph(out, "all"))
        if tuple(c) not in merge_groups
    )
    return out, CycleResolution(
        scope=scope,
        scale=lam,
        components=comps,
        merge_groups=merge_groups,
        deleted=tuple(deleted),
        total_cost=sum((c.cost for c in comps), 0.0),
        unresolved=unresolved,
        method=method,
    )


# ---------------------------------------------------------------------------
# 비교군 — SCC 전부 병합 (Y4-4)
# ---------------------------------------------------------------------------


def merge_all_sccs(g: RegionGraph, scope: EdgeScope = "all") -> dict[int, int]:
    """비교군 「SCC 전부 병합」 — region_id → 시트 수준 (0 이 맨 앞).

    ``bounds.condensed_levels`` 를 scope 범위의 살아 있는 간선 위에서 부르는 얇은 래퍼다.
    ablation 비교군이라 이후 동작이 바뀌면 안 된다 (tests/graph/test_acyclic.py 의 스냅샷).
    """
    return condensed_levels(scope_graph(g, scope))


# ---------------------------------------------------------------------------
# 병합 그룹 축약 — 순서 제약을 DAG 로 받는 쪽 (assign_ilp 등) 에 넘기기 전
# ---------------------------------------------------------------------------


def _merge_vertices(vs: list[Vertex], rid: int) -> Vertex:
    area = sum(v.area for v in vs)
    lo = min(v.depth_min for v in vs)
    hi = max(v.depth_max for v in vs)
    repr_ = sum(v.depth_repr * v.area for v in vs) / area
    return Vertex(
        region_id=rid,
        # 부동소수 오차로 범위를 벗어나지 않게 자른다
        depth_repr=min(max(repr_, lo), hi),
        area=area,
        depth_min=lo,
        depth_max=hi,
        touches_frame=any(v.touches_frame for v in vs),
    )


def _merge_edges(es: list[Edge], u: int, v: int) -> Edge:
    if len(es) == 1:
        # 합칠 것이 없으면 id 만 옮긴다 (순환 없는 그래프는 간선이 그대로 나온다)
        return replace(es[0], u=u, v=v)
    adj = [e for e in es if e.type == "adj"]
    w = sum(e.w for e in es)
    if not adj:
        return Edge(u, v, w, "nonadj", None)
    boundary_len = sum(e.boundary_len for e in adj)
    measured = [e for e in adj if e.confidence is not None]
    confidence = None
    if measured:
        c = sum(e.confidence * e.boundary_len for e in measured) / sum(
            e.boundary_len for e in measured
        )
        # 가중 평균이 부동소수 오차로 [0, 1] 을 벗어나지 않게 자른다
        lo = min(e.confidence for e in measured)
        hi = max(e.confidence for e in measured)
        confidence = min(max(c, lo), hi)
    return Edge(u, v, w, "adj", boundary_len, confidence=confidence)


def contract_merge_groups(
    g: RegionGraph, groups: Iterable[Iterable[int]]
) -> RegionGraph:
    """병합 그룹마다 정점 하나로 축약한 새 영역 그래프.

    ``groups`` 는 보통 ``CycleResolution.merge_groups`` 다. 그룹이 살아 있는 간선의 순환을
    전부 덮으면 결과는 DAG 다 (``scope="adj"`` 에서 ``unresolved`` 가 있으면 덮지 못한다).

    - 정점: 그룹마다 하나로 병합한다. region_id 는 그룹의 최솟값, area 는 합,
      depth_min / depth_max 는 최소 / 최대, depth_repr 은 면적 가중 평균,
      touches_frame 은 하나라도 True 면 True, split_from 은 None. 그룹에 들지 않은
      정점은 그대로 옮긴다.
    - 살아 있는 간선: 끝점을 병합 후 id 로 옮기고, 같은 (u, v) 가 된 간선들은 하나로
      합친다. w 는 합, adj 가 하나라도 있으면 type="adj" 이고 boundary_len 은 adj 간선의
      합, confidence 는 confidence 가 있는 adj 간선의 boundary_len 가중 평균 (없으면
      None). 하나뿐이면 id 만 바꾼다. 그룹 내부 간선은 없앤다.
    - 삭제된 간선 · 방향 미정 쌍: 병합 후 id 로 옮긴다. 그룹 내부가 된 것과 RegionGraph
      제약 (같은 쌍에 살아 있는 간선, 삭제 간선과 미정 쌍의 공존, 중복) 에 걸리는 것은
      버린다. 삭제 간선을 미정 쌍보다 먼저 넣는다.

    입력 그래프는 바뀌지 않는다. 그룹이 서로 겹치거나 모르는 정점이 있으면 ValueError,
    그룹이 순환을 덮지 못해 한 쌍에 양방향 간선이 생겨도 ValueError 다.
    """
    to_new = {rid: rid for rid in g.nx.nodes}
    seen: set[int] = set()
    for group in groups:
        members = _check_members(g, group)
        if seen.intersection(members):
            raise ValueError(
                f"merge groups overlap: {sorted(seen.intersection(members))}"
            )
        seen.update(members)
        for rid in members:
            to_new[rid] = members[0]  # members 는 오름차순이라 [0] 이 최솟값

    out = RegionGraph(g.width, g.height, g.image_id)

    by_new: dict[int, list[Vertex]] = {}
    for v in g.vertices:
        by_new.setdefault(to_new[v.region_id], []).append(v)
    for rid, vs in by_new.items():
        out.add_vertex(vs[0] if len(vs) == 1 else _merge_vertices(vs, rid))

    live: dict[tuple[int, int], list[Edge]] = {}
    deleted: list[Edge] = []
    for e in g.edges:
        if e.deleted:
            deleted.append(e)
            continue
        u, v = to_new[e.u], to_new[e.v]
        if u != v:
            live.setdefault((u, v), []).append(e)
    for (u, v), es in sorted(live.items()):
        if (v, u) in live:
            raise ValueError(
                f"edges in both directions between {u} and {v} after contraction: "
                "merge groups do not cover every cycle"
            )
        out.add_edge(_merge_edges(es, u, v))

    def has_live(a: int, b: int) -> bool:
        return out.nx.has_edge(a, b) or out.nx.has_edge(b, a)

    kept_deleted: set[tuple[int, int]] = set()
    for e in deleted:
        u, v = to_new[e.u], to_new[e.v]
        if u == v or has_live(u, v) or (u, v) in kept_deleted:
            continue
        out.add_edge(replace(e, u=u, v=v))
        kept_deleted.add((u, v))

    kept_undecided: set[tuple[int, int]] = set()
    for p in g.undecided:
        a, b = sorted((to_new[p.a], to_new[p.b]))
        if (
            a == b
            or has_live(a, b)
            or (a, b) in kept_deleted
            or (b, a) in kept_deleted
            or (a, b) in kept_undecided
        ):
            continue
        out.add_undecided(replace(p, a=a, b=b))
        kept_undecided.add((a, b))

    return out

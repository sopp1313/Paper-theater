"""순환 처리의 분할 선택지 — 영역을 잘라 순환을 끊는 세 번째 선택지 (Y6-5, 제안서 3.1).

담당: 이예은 · 작업 항목: Y6-5 · 쓰는 것: 이윤교 ``pixel.split.split_region`` (L5-1),
``graph.split_graph.graph_after_split`` (#142)

삭제 · 병합 (``acyclic`` · ``acyclic_ilp``) 은 영역을 그대로 두고 간선을 버리거나 성분을 한 시트로
묶는다. 그런데 순환의 원인이 **한 영역 안에서 깊이가 크게 바뀌는 것** 이면 (p041 영역 5 — 탁자부터
벽까지 걸친 한 라벨) 그 영역을 깊이가 바뀌는 자리에서 자르는 편이 싸다. 이 모듈이 그 선택지를 더한다.

분할 비용
---------
성분 C 의 영역 r 을 자르면::

    split_cost(r) = λ_s · cut_len(r) + Σ_{C' ⊆ C\\{r} ∪ 조각} 최소 삭제 비용(C')

- ``cut_len`` 은 ``split_region`` 이 돌려주는 절단선 길이 [px] (영역 안에서 라벨이 달라진 4-인접
  화소 쌍 수). 가림이 아닌 곳에 새로 생기는 선이라 배정의 분절 쌍 (``assign_cost.seam_pairs`` —
  ``split_from`` 이 같은 형제) 과 같은 것이고, 그래서 같은 λ_s
  (``CFG.optimization.seam_weight``) 를 곱한다. 삭제 비용 w 도 px 라서 단위가 맞는다.
- 자른 뒤에도 남는 순환은 **자른 뒤 그래프의 C\\{r} ∪ 조각** 위에서 찾아 그리디 / 정확해 삭제로
  끊는다 (``resolve_cycles`` 면 그리디, ``resolve_cycles_ilp`` 면 정확해 — 같은 방법을 쓴다).
- 병합과 같은 규칙으로, 분할 비용이 삭제 · 병합 중 고른 쪽보다 **작을 때만** 자른다 (동률은 자르지
  않는다 — 정점과 라벨맵을 보존한다).

후보
----
성분 안의 영역 가운데 내부 깊이 범위 (``depth_max − depth_min`` = p90 − p10) 가
``CFG.pixel.split_min_depth_gap`` 을 넘는 것을 면적 큰 순 (같으면 id 순) 으로
``CFG.optimization.split_max_candidates`` 개까지 본다. 깊이 범위 기준은 순환 원인 분류 (Y2-5,
「영역 내부 깊이 변화 기인」) 와 같은 τ 이고, 자르는 쪽 (``split_region`` 의 두 쪽 깊이 차 하한) 과도
같은 값이다. 후보 수 상한은 시간 때문이다 — 후보마다 자르기 + 그래프 갱신 + 삭제 풀이를 한다.
``split_region`` 이 None (자를 수 없음) 이면 그 후보는 없는 것으로 친다.

적용
----
1. 성분마다 삭제 · 병합 (기존) 과 가장 싼 분할 후보를 견줘 고른다. 성분끼리는 정점이 겹치지 않으므로
   후보 비용은 **입력 그래프** 에서 따로 잰다.
2. 분할을 고른 성분의 영역을 차례로 다시 자른다 (``split_region`` 은 영역 화소와 깊이만 보므로 같은
   절단이 나오고 새 id 만 차례로 붙는다). 그래프는 ``graph_after_split`` 으로 고친다.
3. 삭제를 고른 성분의 간선을 지운다 (자른 영역이 끼지 않아 그대로 있다).
4. **마무리 삭제** — 병합 그룹을 한 정점으로 묶은 몫 그래프에서 남은 순환을 찾아 같은 삭제 방법으로
   끊는다. 1 에서 잰 순환 외에 조각의 새 간선이 성분 바깥과 만든 순환도 여기서 끊긴다. 새 순환은
   조각의 간선을 지나야만 생기므로 그 조각을 낸 성분의 몫으로 적는다. 분할 비용은 실제로 지운
   간선으로 다시 센다 (1 의 값 이상이다).

병합 그룹은 몫 그래프에서 정점 하나라 그 안의 순환은 건드리지 않는다. 몫 그래프의 간선 하나는
두 그룹 (또는 정점) 사이의 같은 방향 간선 전부이고, 지우면 그 전부를 지운다 (w 는 합).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Literal

import networkx as nx
import numpy as np

from paper_theater.config import CFG
from paper_theater.graph.acyclic import (
    ComponentResolution,
    CycleResolution,
    _delete_min_w,
    _restore_harmless,
)
from paper_theater.graph.cycles import EdgeScope, cyclic_components, scope_graph
from paper_theater.graph.split_graph import graph_after_split
from paper_theater.graph.structures import RegionGraph

__all__ = [
    "DeleteResult",
    "SplitInput",
    "greedy_delete",
    "split_candidates",
    "with_splits",
]

_Edge = tuple[int, int]


@dataclass(frozen=True, eq=False)
class SplitInput:
    """분할 선택지에 필요한 화소 입력. ``resolve_cycles(..., split=SplitInput(labels, depth))``."""

    labels: np.ndarray
    """그래프를 만든 라벨맵 (int, H×W). 값이 region_id. 고치지 않는다."""
    depth: np.ndarray
    """깊이맵 (H×W, [0, 1], 클수록 멀다). 그래프를 만들 때 쓴 것."""
    nonadjacent: bool = True
    """조각의 비인접 간선도 만들지 (``graph_after_split``). 그래프를 비인접 없이 만들었으면 False."""
    max_candidates: int | None = None
    """성분마다 볼 후보 수. 기본 ``CFG.optimization.split_max_candidates``."""
    seam_weight: float | None = None
    """절단선 길이에 곱하는 λ_s. 기본 ``CFG.optimization.seam_weight``. 민감도 확인용 —
    배정 쪽 (``assign_cost(seam_weight=)``) 과 같은 값을 넘겨야 앞뒤가 맞는다."""


@dataclass(frozen=True)
class DeleteResult:
    """성분 하나를 비순환으로 만드는 삭제. 그리디는 하한 · 증명이 None."""

    deleted: tuple[_Edge, ...]
    cost: float
    lower_bound: float | None
    proven: bool | None


DeleteFn = Callable[[nx.DiGraph, Mapping[_Edge, float], float], DeleteResult]
"""``(성분 부분 그래프, w, 남은 초) → DeleteResult``."""


def greedy_delete(
    inside: nx.DiGraph, w: Mapping[_Edge, float], seconds: float = math.inf
) -> DeleteResult:
    """그리디 삭제 (``acyclic._resolve_component`` 의 삭제 쪽과 같다). ``seconds`` 는 쓰지 않는다."""
    work = nx.DiGraph(inside)
    removed = _delete_min_w(work, dict(w))
    deleted = _restore_harmless(work, removed, dict(w))
    return DeleteResult(tuple(deleted), sum((w[e] for e in deleted), 0.0), None, None)


def split_candidates(
    g: RegionGraph, members: Sequence[int], max_candidates: int | None = None
) -> list[int]:
    """성분 ``members`` 안의 분할 후보. 깊이 범위가 τ 를 넘는 영역, 면적 큰 순 → id 순."""
    limit = (
        CFG.optimization.split_max_candidates
        if max_candidates is None
        else max_candidates
    )
    if limit < 0:
        raise ValueError(f"max_candidates must be >= 0, got {limit}")
    gap = CFG.pixel.split_min_depth_gap
    vs = [g.nx.nodes[r]["vertex"] for r in members]
    wide = [v for v in vs if v.depth_max - v.depth_min > gap]
    wide.sort(key=lambda v: (-v.area, v.region_id))
    return [v.region_id for v in wide[:limit]]


@dataclass(frozen=True)
class _Cut:
    region: int
    labels: np.ndarray
    cut_len: int
    graph: RegionGraph
    pieces: tuple[int, ...]


def _cut(
    g: RegionGraph, labels: np.ndarray, split: SplitInput, region: int
) -> _Cut | None:
    from paper_theater.pixel.split import split_region

    out = split_region(labels, region, split.depth)
    if out is None:
        return None
    new_labels, cut_len = out
    after = graph_after_split(
        g, new_labels, split.depth, region, nonadjacent=split.nonadjacent
    )
    added = sorted(v.region_id for v in after.vertices if v.region_id not in g.nx)
    return _Cut(region, new_labels, int(cut_len), after, (region, *added))


def _check_input(g: RegionGraph, split: SplitInput) -> None:
    labels = np.asarray(split.labels)
    depth = np.asarray(split.depth)
    if labels.shape != (g.height, g.width):
        raise ValueError(
            f"라벨맵 {labels.shape} 이 그래프 크기 {(g.height, g.width)} 와 다르다"
        )
    if depth.shape != labels.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    found = {int(x) for x in np.unique(labels)}
    if found != set(g.nx.nodes):
        raise ValueError(
            "라벨맵의 영역과 그래프 정점이 다르다 — 병합 그룹을 축약하기 전 그래프를 넘길 것"
        )


def _delete_inside(
    g: RegionGraph,
    scope: EdgeScope,
    vertices: set[int],
    delete: DeleteFn,
    remaining: Callable[[], float],
) -> tuple[float, float | None, bool | None]:
    """``vertices`` 가 이루는 부분 그래프의 순환을 모두 끊는 비용 (합, 하한 합, 모두 증명)."""
    sub = scope_graph(g, scope).subgraph(vertices)
    cost, lower, proven = 0.0, 0.0, True
    exact = True
    for comp in cyclic_components(sub):
        inside = sub.subgraph(comp)
        w = {(u, v): g.nx.edges[u, v]["edge"].w for u, v in inside.edges}
        res = delete(inside, w, remaining())
        cost += res.cost
        if res.lower_bound is None:
            exact = False
        else:
            lower += res.lower_bound
            proven = proven and bool(res.proven)
    return cost, (lower if exact else None), (proven if exact else None)


def _quotient(
    g: RegionGraph, scope: EdgeScope, groups: Sequence[Sequence[int]]
) -> tuple[
    nx.DiGraph, dict[_Edge, float], dict[_Edge, list[_Edge]], dict[int, tuple[int, ...]]
]:
    """병합 그룹을 정점 하나 (최솟값 id) 로 묶은 몫 그래프. 그룹 안 간선은 뺀다.

    (몫 그래프, 몫 간선 w 합, 몫 간선 → 원래 간선들, 몫 정점 → 원래 정점들).
    """
    rep = {v: v for v in g.nx.nodes}
    for group in groups:
        for v in group:
            rep[v] = min(group)
    members: dict[int, list[int]] = {}
    for v, r in rep.items():
        members.setdefault(r, []).append(v)
    q = nx.DiGraph()
    q.add_nodes_from(sorted(members))
    w: dict[_Edge, float] = {}
    orig: dict[_Edge, list[_Edge]] = {}
    for u, v in sorted(scope_graph(g, scope).edges):
        a, b = rep[u], rep[v]
        if a == b:
            continue
        q.add_edge(a, b)
        w[a, b] = w.get((a, b), 0.0) + g.nx.edges[u, v]["edge"].w
        orig.setdefault((a, b), []).append((u, v))
    return q, w, orig, {r: tuple(sorted(vs)) for r, vs in members.items()}


def _rebuild(g: RegionGraph, dead: set[_Edge]) -> RegionGraph:
    out = RegionGraph(g.width, g.height, g.image_id)
    for v in g.vertices:
        out.add_vertex(v)
    for e in g.edges:
        out.add_edge(replace(e, deleted=True) if (e.u, e.v) in dead else e)
    for p in g.undecided:
        out.add_undecided(p)
    return out


def with_splits(
    g: RegionGraph,
    scope: EdgeScope,
    lam: float,
    comps: Sequence[ComponentResolution],
    split: SplitInput,
    delete: DeleteFn,
    method: Literal["greedy", "ilp"],
    *,
    remaining: Callable[[], float] | None = None,
) -> tuple[RegionGraph, CycleResolution]:
    """삭제 · 병합으로 고른 ``comps`` 에 분할 선택지를 더해 새 그래프와 기록을 만든다 (모듈 설명).

    ``comps`` 는 ``g`` 의 순환 성분마다 삭제 · 병합을 고른 기록 (``resolve_cycles`` ·
    ``resolve_cycles_ilp`` 가 만든 것). ``delete`` 는 그 방법의 삭제 풀이, ``remaining`` 은 남은 시간
    [s] 을 돌려주는 함수 (정확해의 시간 한도. 없으면 무한).
    """
    _check_input(g, split)
    if remaining is None:

        def remaining() -> float:
            return math.inf

    lam_s = (
        CFG.optimization.seam_weight if split.seam_weight is None else split.seam_weight
    )
    if not lam_s >= 0:
        raise ValueError(f"seam_weight must be >= 0, got {lam_s}")
    tol = CFG.optimization.exact_solve_stage2_tol

    # 1. 성분마다 가장 싼 분할 후보와 비교
    chosen: list[ComponentResolution] = []
    for comp in comps:
        best: tuple[float, int, int, float | None] | None = (
            None  # (비용, 영역, 절단선, 하한)
        )
        for region in split_candidates(g, comp.members, split.max_candidates):
            cut = _cut(g, split.labels, split, region)
            if cut is None:
                continue
            inside = (set(comp.members) - {region}) | set(cut.pieces)
            rest, rest_lower, _ = _delete_inside(
                cut.graph, scope, inside, delete, remaining
            )
            cost = lam_s * cut.cut_len + rest
            lower = None if rest_lower is None else lam_s * cut.cut_len + rest_lower
            if best is None or (cost, region) < (best[0], best[1]):
                best = (cost, region, cut.cut_len, lower)
        if best is None:
            chosen.append(comp)
            continue
        cost, region, cut_len, lower = best
        update = {"split_cost": cost, "split_region": region, "cut_len": cut_len}
        if comp.lower_bound is not None and lower is not None:
            update["lower_bound"] = min(comp.lower_bound, lower)
        if cost < comp.cost:
            update["choice"] = "split"
            update["deleted"] = ()
        chosen.append(replace(comp, **update))

    # 2. 고른 영역을 차례로 자른다
    cur, labels = g, np.asarray(split.labels)
    pieces: dict[int, tuple[int, ...]] = {}  # 성분 번호 → 조각
    for i, comp in enumerate(chosen):
        if comp.choice != "split":
            continue
        assert comp.split_region is not None
        cut = _cut(cur, labels, split, comp.split_region)
        if cut is None or cut.cut_len != comp.cut_len:
            raise RuntimeError(f"영역 {comp.split_region} 을 다시 자르니 결과가 다르다")
        cur, labels = cut.graph, cut.labels
        pieces[i] = cut.pieces

    # 3. 삭제를 고른 성분의 간선을 지운다
    dead = {e for c in chosen if c.choice == "delete" for e in c.deleted}
    missing = [e for e in dead if not cur.nx.has_edge(*e)]
    if missing:
        raise RuntimeError(f"지울 간선이 자른 뒤 그래프에 없다: {missing[:3]}")
    out = _rebuild(cur, dead)

    # 4. 마무리 삭제 — 남은 순환 (병합 그룹 안은 빼고) 을 끊어 분할 성분 몫으로 적는다
    merge_groups = tuple(c.members for c in chosen if c.choice == "merge")
    owner = {
        v: i
        for i, ps in pieces.items()
        for v in (set(chosen[i].members) - {chosen[i].split_region}) | set(ps)
    }
    extra: dict[int, list[_Edge]] = {i: [] for i in pieces}
    extra_proven: dict[int, bool] = dict.fromkeys(pieces, True)
    q, qw, orig, qmembers = _quotient(out, scope, merge_groups)
    for comp in cyclic_components(q):
        inside = q.subgraph(comp)
        res = delete(inside, {e: qw[e] for e in inside.edges}, remaining())
        touched = sorted({owner[v] for r in comp for v in qmembers[r] if v in owner})
        if not touched:
            raise RuntimeError(f"자르지 않은 곳에 순환이 남았다: {comp}")
        extra[touched[0]].extend(e for qe in res.deleted for e in orig[qe])
        if res.proven is not None:
            extra_proven[touched[0]] = extra_proven[touched[0]] and res.proven
    if any(extra.values()):
        out = _rebuild(out, {e for es in extra.values() for e in es})

    weight = {(e.u, e.v): e.w for e in out.edges}
    final: list[ComponentResolution] = []
    for i, comp in enumerate(chosen):
        if comp.choice != "split":
            final.append(comp)
            continue
        deleted = tuple(sorted(extra[i]))
        cost = lam_s * comp.cut_len + sum((weight[e] for e in deleted), 0.0)
        update = {"deleted": deleted, "split_cost": cost, "pieces": pieces[i]}
        if comp.lower_bound is not None:
            update["proven"] = extra_proven[i] and cost <= comp.lower_bound + tol
        final.append(replace(comp, **update))

    deleted_all = sorted(e for c in final for e in c.deleted)
    unresolved = tuple(
        tuple(c)
        for c in cyclic_components(scope_graph(out, "all"))
        if tuple(c) not in merge_groups
    )
    return out, CycleResolution(
        scope=scope,
        scale=lam,
        components=tuple(final),
        merge_groups=merge_groups,
        deleted=tuple(deleted_all),
        total_cost=sum((c.cost for c in final), 0.0),
        unresolved=unresolved,
        method=method,
        labels=labels,
    )

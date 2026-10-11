"""Ishikawa 구성 — 연결성 없는 완화 배정 문제의 정확해 (최소 절단 한 번, PyMaxflow).

담당: 이윤교 · 작업 항목: L6-5 (5주차로 앞당김, #105)

무엇을 푸는가
-------------
영역 v 마다 시트 ``sheet[v] ∈ {0, …, K-1}`` 을 고른다 (0 이 맨 앞). 비용은

    Σ_v  unary[v][sheet[v]]                       영역별·시트별 비용 (예은 Y5-7 비용표)
  + Σ_(u,v)  w_uv · [sheet[u] == sheet[v]]        같은 시트에 놓인 가림 쌍의 벌점 (선택)

이고, 순서 제약 ``sheet[u] ≤ sheet[v]`` (u 가 앞) 와 간격 상한 ``sheet[v] − sheet[u] ≤ G_uv``
(인접 쌍, G = g*/g_min = 7 mm ÷ 3 mm = 2) 는 반드시 지킨다. 이것은 Y4-6 정수계획
(``graph/assign_ilp.py``) 에서 연결성 절단면을 뺀 것과 같은 문제다 — 거기의 목적
``min Σ w·(1 − sep)`` 는 ``unary = 0`` 에 벌점 ``w`` 를 둔 특수한 경우다. 연결성(한 시트 안의
영역이 이어져야 함)과 최소 폭 항은 범위 밖이다.

어떻게 푸는가 (Ishikawa 2003)
----------------------------
영역마다 노드 ``K-1`` 개를 세로 사슬로 놓는다. 사슬의 ``k`` 번째 노드 ``n(v, k)`` 가 source 쪽에
있으면 "``sheet[v] ≥ k``" 다 (``n(v, 0)`` = source, ``n(v, K)`` = sink 로 본다).

- 사슬 간선 ``n(v, k) → n(v, k+1)`` 용량 ``unary[v][k]``. 이 간선이 잘리면 ``sheet[v] = k``.
  반대 방향은 무한대라 사슬은 한 번만 잘린다 (source 쪽이 아래로 이어진다)
- 순서 ``sheet[u] ≤ sheet[v]``: ``n(u, k) → n(v, k)`` 무한대. u 가 ``≥ k`` 인데 v 가 ``< k``
  이면 무한대가 잘리므로 금지된다
- 벌점 ``w_uv`` (u 가 앞): ``n(u, k) → n(v, k+1)`` 용량 ``w``, ``k = 0..K-1``. 이 간선이 잘리는
  것은 ``sheet[u] ≥ k`` 이고 ``sheet[v] ≤ k`` 일 때뿐이고, 순서 제약 아래서는 곧
  ``sheet[u] = sheet[v] = k`` 다. 쌍마다 많아야 하나가 잘린다
- 간격 상한 ``sheet[v] − sheet[u] ≤ G``: ``n(v, k+G) → n(u, k)`` 무한대. v 가 ``≥ k+G`` 인데
  u 가 ``< k`` 이면 무한대가 잘리므로 금지된다

최소 절단 값이 곧 최소 비용이다. 순서 제약은 ``≤`` 이고 간격 상한은 위쪽만 막으므로 어떤
입력에서도 가능한 배정이 있다 (모두 시트 0). 그래서 무한대 간선은 잘리지 않아야 하고,
잘렸다면 구성이 틀린 것이다.

음수 비용은 영역마다 최솟값을 빼서 0 이상으로 만들고, 뺀 만큼 총비용에 되돌린다.
용량은 실수(float) 그래프를 쓴다. 비용표의 단위는 부르는 쪽이 정한다 (px 든 mm 든 섞지만
않으면 된다).

동률
----
최소 절단이 여럿이면 PyMaxflow 가 돌려주는 것을 쓴다. 정점은 id 오름차순으로 넣으므로
같은 입력은 같은 답이다. 정수계획의 2 단계 (동률 중 시트 번호가 앞선 것) 는 하지 않는다.
비용만 비교하면 된다 (L6-6 비용표).

입출력
------
비용표(Y5-7)의 파일 형식은 예은이 정한 뒤 붙인다. 이 모듈은 파이썬 사전만 받는다.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

__all__ = ["IshikawaResult", "solve_ishikawa", "total_cost"]


@dataclass(frozen=True)
class IshikawaResult:
    sheet: dict[int, int]
    """영역 id → 시트 (0 이 맨 앞). ``assign`` 과 같은 형식."""
    cost: float
    """총비용 = Σ unary + Σ 벌점. 음수 비용을 되돌린 값이다."""
    num_sheets: int
    """K. 입력 비용표의 열 수."""


def total_cost(
    unary: Mapping[int, Sequence[float]],
    sheet: Mapping[int, int],
    same_sheet_penalty: Mapping[tuple[int, int], float] | None = None,
) -> float:
    """배정 ``sheet`` 의 비용을 정의대로 센다. 풀이와 독립이라 검산에 쓴다."""
    cost = sum(float(unary[v][sheet[v]]) for v in unary)
    for (u, v), w in (same_sheet_penalty or {}).items():
        if sheet[u] == sheet[v]:
            cost += float(w)
    return cost


def _check_inputs(
    unary: Mapping[int, Sequence[float]],
    order: list[tuple[int, int]],
    penalty: Mapping[tuple[int, int], float],
) -> int:
    if not unary:
        raise ValueError("비용표가 비어 있다")
    lengths = {len(costs) for costs in unary.values()}
    if len(lengths) != 1:
        raise ValueError(f"영역마다 시트 수가 다르다: {sorted(lengths)}")
    num_sheets = lengths.pop()
    if num_sheets < 1:
        raise ValueError("시트 수 K 는 1 이상이어야 한다")
    for v, costs in unary.items():
        for c in costs:
            if not math.isfinite(c):
                raise ValueError(f"영역 {v} 의 비용에 유한하지 않은 값이 있다: {list(costs)}")
    for u, v in order:
        if u not in unary or v not in unary:
            raise ValueError(f"순서 제약 ({u}, {v}) 의 영역이 비용표에 없다")
        if u == v:
            raise ValueError(f"자기 자신과의 순서 제약: {u}")
    for (u, v), w in penalty.items():
        if u not in unary or v not in unary:
            raise ValueError(f"벌점 ({u}, {v}) 의 영역이 비용표에 없다")
        if u == v:
            raise ValueError(f"자기 자신과의 벌점: {u}")
        if not math.isfinite(w) or w < 0:
            raise ValueError(f"벌점은 0 이상의 유한한 값이어야 한다: ({u}, {v}) = {w}")
    return num_sheets


def solve_ishikawa(
    unary: Mapping[int, Sequence[float]],
    order: Iterable[tuple[int, int]] = (),
    *,
    same_sheet_penalty: Mapping[tuple[int, int], float] | None = None,
    max_gap: Mapping[tuple[int, int], int] | None = None,
) -> IshikawaResult:
    """영역별·시트별 비용표와 순서 제약으로 최소 비용 배정을 구한다.

    입력
        unary: ``{region_id: [cost_0, …, cost_{K-1}]}``. 모든 영역의 길이가 같아야 한다 (= K).
            음수도 된다.
        order: ``(u, v)`` 들. u 가 앞 — ``sheet[u] ≤ sheet[v]`` 를 강제한다 (같은 시트 허용,
            Y4-6 정수계획과 같은 규칙). 비용표에 없는 영역이 나오면 오류.
        same_sheet_penalty: ``{(u, v): w}``. u 가 앞인 쌍이 같은 시트에 놓이면 ``w`` 를 더한다.
            **``(u, v)`` 는 ``order`` 에도 들어 있어야 한다** — 순서 제약 없이는 간선 구성이
            "같은 시트" 를 정확히 세지 못한다. 빠져 있으면 오류.
        max_gap: ``{(u, v): G}``. ``sheet[v] − sheet[u] ≤ G`` 를 강제한다 (Y4-6 의 간격 상한.
            인접 가림 쌍에 ``g*/g_min = 2``). ``(u, v)`` 는 ``order`` 에 있어야 하고 ``G ≥ 0``
            인 정수다. ``G ≥ K-1`` 이면 제약이 없는 것과 같다.

    출력
        :class:`IshikawaResult`. ``sheet`` 는 ``{region_id: sheet}``, ``cost`` 는 정의대로 센 값과
        같다 (:func:`total_cost`).

    오류
        ValueError: 입력이 맞지 않을 때 (시트 수가 영역마다 다름, 비용표에 없는 영역, 음수 벌점,
            순서 제약에 없는 벌점·간격 쌍, 음수나 정수가 아닌 간격 등).
        RuntimeError: 무한대 간선이 잘렸을 때. ``≤`` 와 간격 상한은 모두 시트 0 으로 항상
            만족시킬 수 있으므로 일어나면 안 되는 일이고, 그래프 구성의 오류다.
    """
    import maxflow

    order = sorted({(int(u), int(v)) for u, v in order})
    penalty = {(int(u), int(v)): float(w) for (u, v), w in (same_sheet_penalty or {}).items()}
    num_sheets = _check_inputs(unary, order, penalty)
    order_set = set(order)
    for pair in penalty:
        if pair not in order_set:
            raise ValueError(f"벌점 쌍 {pair} 가 순서 제약에 없다")
    gaps = {}
    for (u, v), gap in (max_gap or {}).items():
        pair = (int(u), int(v))
        if pair not in order_set:
            raise ValueError(f"간격 상한 쌍 {pair} 가 순서 제약에 없다")
        if isinstance(gap, bool) or int(gap) != gap or gap < 0:
            raise ValueError(f"간격 상한은 0 이상의 정수여야 한다: {pair} = {gap}")
        gaps[pair] = int(gap)

    ids = sorted(int(v) for v in unary)
    # 음수 비용은 영역마다 최솟값을 빼 0 이상으로 만든다. 총비용은 원래 표로 다시 센다
    shifted: dict[int, list[float]] = {}
    for v in ids:
        low = min(float(c) for c in unary[v])
        shifted[v] = [float(c) - low for c in unary[v]]

    if num_sheets == 1:
        sheet = dict.fromkeys(ids, 0)
        return IshikawaResult(sheet, total_cost(unary, sheet, penalty), 1)

    finite_total = sum(sum(c) for c in shifted.values()) + sum(penalty.values())
    infinity = finite_total + 1.0
    chain = num_sheets - 1  # 영역마다 노드 수. n(v, k), k = 1..K-1

    graph = maxflow.Graph[float]()
    nodes = graph.add_nodes(len(ids) * chain)
    index = {v: i for i, v in enumerate(ids)}

    def node(v: int, k: int) -> int:
        """n(v, k), 1 ≤ k ≤ K-1."""
        return int(nodes[index[v] * chain + (k - 1)])

    # 사슬: n(v,0)=source → n(v,1) → … → n(v,K-1) → n(v,K)=sink. 간선 k 의 용량 = unary[v][k]
    for v in ids:
        costs = shifted[v]
        graph.add_tedge(node(v, 1), costs[0], 0.0)
        for k in range(1, chain):
            graph.add_edge(node(v, k), node(v, k + 1), costs[k], infinity)
        graph.add_tedge(node(v, chain), 0.0, costs[chain])

    # 순서 sheet[u] ≤ sheet[v]: n(u,k) → n(v,k) 무한대
    for u, v in order:
        for k in range(1, num_sheets):
            graph.add_edge(node(u, k), node(v, k), infinity, 0.0)

    # 간격 상한 sheet[v] − sheet[u] ≤ G: n(v,k+G) → n(u,k) 무한대 (k+G ≤ K-1 인 k 만)
    for (u, v), gap in gaps.items():
        for k in range(1, num_sheets - gap):
            graph.add_edge(node(v, k + gap), node(u, k), infinity, 0.0)

    # 벌점: n(u,k) → n(v,k+1) 용량 w. k=0 은 source 에서, k=K-1 은 sink 로
    for (u, v), w in penalty.items():
        if w == 0.0:
            continue
        graph.add_tedge(node(v, 1), w, 0.0)  # k = 0: source → n(v,1)
        for k in range(1, chain):
            graph.add_edge(node(u, k), node(v, k + 1), w, 0.0)
        graph.add_tedge(node(u, chain), 0.0, w)  # k = K-1: n(u,K-1) → sink

    flow = graph.maxflow()
    if flow >= infinity:  # ≤ 와 간격 상한은 모두 시트 0 으로 항상 만족되므로 여기 오면 구성 오류다
        raise RuntimeError(f"무한대 간선이 잘렸다: flow={flow}, 유한 용량 합={finite_total}")

    # sheet[v] = source 쪽에 남은 사슬 노드 수. get_segment 가 0 이면 source 쪽
    sheet = {}
    for v in ids:
        count = 0
        for k in range(1, num_sheets):
            if graph.get_segment(node(v, k)) == 0:
                count += 1
            else:
                break
        sheet[v] = count
    cost = total_cost(unary, sheet, penalty)
    return IshikawaResult(sheet, cost, num_sheets)

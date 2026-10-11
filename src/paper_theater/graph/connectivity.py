"""시트 연결성 — 프레임에 이어지지 않는 성분 찾기 (Y5-1, 제안서 3.2 「정확해」).

담당: 이예은 · 작업 항목: Y5-1

한 시트에 놓인 영역들의 합집합은 프레임(테두리 띠)까지 이어져야 종이에서 떨어지지 않는다.
여기서는 그 판정을 **영역 단위**로 한다 — 화소를 보지 않는다.

    영역 a, b 가 충분한 폭으로 맞닿으면 인접 쌍이다.
    영역이 프레임에 충분한 폭으로 닿으면 고정(anchored) 영역이다.
    시트 k 의 영역들을 인접 쌍으로 이은 그래프에서, 고정 영역이 하나도 없는 성분이
    「프레임에 이어지지 않는 성분」이다.

영역 하나가 4-연결 한 덩어리면 이 판정은 화소 단위 판정 (``graph/supports.py`` 의 조각) 과
같다. fixtures/v1 10 장에서 모든 영역이 한 덩어리이고, 아래 :func:`connectivity_from_graph` 의
인접 쌍이 라벨맵의 4-이웃 인접 쌍 (``adjacency.build_adjacency``) 과 일치함을 테스트가 확인한다.

연결 기준 (J1-12, 정아람 · 2026-10-12 확정)
------------------------------------------
재료 최소 폭 ``w_min`` (다리 실험, 1 mm ≈ 6.92 px) 보다 가늘게 이어진 곳은 찢어지므로 이어진 것으로
보지 않는다. 영역끼리와 프레임 쪽에 같은 폭을 쓴다. :func:`frame_connectivity` 가 이 기준이다.

- **영역 — 영역.** 두 영역의 경계 길이 (``boundary_len``, 4-이웃 경계 화소 쌍의 수) 가 ``w_min`` 이상.
  합계로 잰다. 연속 길이로도 재 봤는데 fixtures/v1 10 장의 1,216 쌍에서 「합계는 넘는데 가장 긴
  연속 구간은 못 넘는」 쌍이 없었다. 그런 그림이 나오면 연속 길이로 바꾼다.
- **프레임 — 영역.** 프레임은 테두리 띠 (``w_f``, 5 mm) 이고 그 **안쪽 경계선**에서 잰다. 띠 바로
  안쪽의 화소 줄을 네 변 둘레 순서로 이은 고리에서, 영역이 차지한 가장 긴 **연속** 구간이 ``w_min``
  이상이면 고정이다 (:func:`anchored_on_frame_ring`). 변마다 따로 세지 않고 고리 하나로 세므로
  모서리를 감싸는 접점이 둘로 쪼개지지 않는다.

기준을 바꿔 보려면 인접 쌍과 고정 영역을 직접 만들어 :class:`Connectivity` 에 넣으면 된다. 풀이기는
이 둘만 본다. 예전 임시 기준 — F1 (테두리 1 px 에 닿음, ``Vertex.touches_frame``) 과 F2 (테두리에서
``w_f`` 이내에 화소가 있음, :func:`anchored_from_labels`, ``supports.py`` 의 G3 판정값) — 는 견줘 볼
때만 쓴다.

절단면
------
고정 영역이 없는 영역 집합 S 와 그 바깥 이웃 N(S) 에 대해, S 의 영역 u 가 시트 k 에 있으면
N(S) 의 영역 중 적어도 하나도 시트 k 에 있어야 한다 (u 에서 고정 영역까지 가는 길은 S 를
N(S) 로 빠져나간다).

    x[u, k] ≤ Σ_{v ∈ N(S)} x[v, k]

S 에 고정 영역이 없다는 것은 시트와 무관하므로 이 부등식은 모든 k 에서 성립한다.
``graph/assign_ilp.py`` 가 풀이 → :func:`find_unanchored` → 절단면 추가를 되풀이한다.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property

import networkx as nx
import numpy as np

from paper_theater.graph.structures import RegionGraph

__all__ = [
    "Connectivity",
    "anchored_from_labels",
    "anchored_on_frame_ring",
    "boundary",
    "connectivity_from_graph",
    "contract_connectivity",
    "find_unanchored",
    "forced_groups",
    "frame_connectivity",
    "restrict_connectivity",
    "separator",
    "unreachable",
]


@dataclass(frozen=True)
class Connectivity:
    """영역 인접 관계와 프레임에 고정된 영역."""

    vertices: frozenset[int]
    pairs: frozenset[tuple[int, int]]
    """맞닿은 영역 쌍 (a, b), a < b. 방향이 없다."""
    anchored: frozenset[int]
    """프레임에 닿은 영역."""

    def __post_init__(self) -> None:
        for a, b in self.pairs:
            if not a < b:
                raise ValueError(f"pair needs a < b, got ({a}, {b})")
            if a not in self.vertices or b not in self.vertices:
                raise ValueError(f"pair ({a}, {b}) has an unknown vertex")
        unknown = sorted(self.anchored - self.vertices)
        if unknown:
            raise ValueError(f"anchored has unknown vertices {unknown}")

    @cached_property
    def neighbors(self) -> dict[int, tuple[int, ...]]:
        """영역 → 맞닿은 영역들 (오름차순)."""
        out: dict[int, set[int]] = {v: set() for v in self.vertices}
        for a, b in self.pairs:
            out[a].add(b)
            out[b].add(a)
        return {v: tuple(sorted(ns)) for v, ns in out.items()}


def connectivity_from_graph(
    graph: RegionGraph,
    anchored: Iterable[int] | None = None,
    *,
    min_contact_px: float = 0.0,
) -> Connectivity:
    """영역 그래프에서 인접 관계를 꺼낸다.

    인접 쌍은 ``type="adj"`` 인 간선 전부 (살아 있는 것 + 삭제된 것) 와 ``kind="adj"`` 인 방향 미정
    쌍이다. 맞닿았다는 사실은 가림 방향을 정했는지와 무관하기 때문이다. 비인접 간선은 넣지 않는다.
    ``min_contact_px`` 를 주면 경계 길이 (``boundary_len``) 가 그 이상인 쌍만 남긴다. 기본값 0 은
    1 px 만 닿아도 인접으로 본다.

    ``anchored`` 를 안 주면 ``Vertex.touches_frame`` (F1) 이다. 확정된 기준 (모듈 설명) 으로
    만들려면 :func:`frame_connectivity` 를 쓴다.

    병합 그룹을 축약해서 푸는 경우 **축약 전 그래프**로 만든 뒤 :func:`contract_connectivity` 로
    접는다. ``contract_merge_groups`` 는 삭제 간선 · 미정 쌍 일부를 버리므로 축약 후 그래프에서
    꺼내면 인접 쌍이 빠질 수 있다.
    """
    if not min_contact_px >= 0:
        raise ValueError(f"min_contact_px must be >= 0, got {min_contact_px}")
    pairs = {
        (min(e.u, e.v), max(e.u, e.v))
        for e in graph.edges
        if e.type == "adj" and e.boundary_len >= min_contact_px
    }
    pairs |= {
        (p.a, p.b)
        for p in graph.undecided
        if p.kind == "adj" and p.boundary_len >= min_contact_px
    }
    if anchored is None:
        anchored = (v.region_id for v in graph.vertices if v.touches_frame)
    return Connectivity(
        frozenset(v.region_id for v in graph.vertices),
        frozenset(pairs),
        frozenset(anchored),
    )


def anchored_from_labels(
    labels: np.ndarray, band_px: float | None = None
) -> frozenset[int]:
    """테두리에서 ``band_px`` 이내에 화소가 하나라도 있는 영역 (F2).

    화소의 테두리 거리는 ``b(p) = min(r, c, H−1−r, W−1−c)`` 다 (``supports.py`` 와 같다).
    ``band_px`` 기본값은 ``CFG.w_f_px``. 0 이면 테두리에 닿은 영역 (F1) 이다.
    """
    if band_px is None:
        from paper_theater.config import CFG

        band_px = CFG.w_f_px
    if not band_px >= 0:
        raise ValueError(f"band_px must be >= 0, got {band_px}")
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"labels 는 2차원이어야 한다: {labels.shape}")
    height, width = labels.shape
    r = np.arange(height)[:, None]
    c = np.arange(width)[None, :]
    border = np.minimum(np.minimum(r, height - 1 - r), np.minimum(c, width - 1 - c))
    return frozenset(int(x) for x in np.unique(labels[border <= band_px]))


def _contact_px(min_contact_px: float | None) -> float:
    """접촉 폭 하한 [px]. 안 주면 재료 최소 폭 w_min (config 가 미정이면 그 자리에서 예외)."""
    if min_contact_px is None:
        from paper_theater.config import CFG

        min_contact_px = CFG.optimization.min_sheet_width_mm / CFG.s_mm_per_px
    if not min_contact_px > 0:
        raise ValueError(f"min_contact_px must be > 0, got {min_contact_px}")
    return float(min_contact_px)


def anchored_on_frame_ring(
    labels: np.ndarray,
    *,
    min_contact_px: float | None = None,
    band_px: float | None = None,
) -> frozenset[int]:
    """프레임 띠의 안쪽 경계선에 ``min_contact_px`` 이상 **연속으로** 닿은 영역 (J1-12).

    프레임 띠는 테두리에서 ``band_px`` (기본 ``CFG.w_f_px``) 까지다. 띠 바로 안쪽의 화소 줄 —
    테두리 거리가 ``ceil(band_px)`` 인 직사각형 — 을 위 · 오른쪽 · 아래 · 왼쪽 순서로 한 바퀴 이은
    고리에서, 영역마다 가장 긴 연속 구간의 화소 수를 센다. 고리라서 모서리를 감싸거나 시작점에
    걸친 접점도 한 구간이다. 한 영역이 고리를 다 차지하면 고리 전체가 한 구간이다.

    ``min_contact_px`` 기본값은 재료 최소 폭 ``CFG.optimization.min_sheet_width_mm`` 을 px 로 바꾼
    값이다 (config 에서 아직 미정이면 예외가 난다 — 그때는 값을 직접 넘긴다).

    오류
        ValueError: 띠가 너무 넓어 안쪽에 2 × 2 화소도 남지 않을 때, 음수 · 0 인 인자.
    """
    need = _contact_px(min_contact_px)
    if band_px is None:
        from paper_theater.config import CFG

        band_px = CFG.w_f_px
    if not band_px >= 0:
        raise ValueError(f"band_px must be >= 0, got {band_px}")
    labels = np.asarray(labels)
    if labels.ndim != 2:
        raise ValueError(f"labels 는 2차원이어야 한다: {labels.shape}")
    height, width = labels.shape
    t = math.ceil(band_px)
    if height - 2 * t < 2 or width - 2 * t < 2:
        raise ValueError(
            f"프레임 띠 {band_px:g} px 안쪽에 남는 영역이 없다: {labels.shape}"
        )
    ring = np.concatenate(
        [
            labels[t, t : width - t],  # 위 변, 왼쪽 → 오른쪽
            labels[t + 1 : height - t, width - 1 - t],  # 오른쪽 변, 위 → 아래
            labels[height - 1 - t, t : width - 1 - t][::-1],  # 아래 변, 오른쪽 → 왼쪽
            labels[t + 1 : height - 1 - t, t][::-1],  # 왼쪽 변, 아래 → 위
        ]
    )
    changes = np.flatnonzero(ring != np.roll(ring, 1))  # 앞 화소와 라벨이 다른 자리
    if changes.size == 0:  # 한 영역이 고리를 다 차지한다
        return frozenset({int(ring[0])}) if ring.size >= need else frozenset()
    ring = np.roll(
        ring, -int(changes[0])
    )  # 구간이 시작하는 자리에서 출발해 고리를 편다
    starts = np.flatnonzero(np.concatenate(([True], ring[1:] != ring[:-1])))
    lengths = np.diff(np.concatenate((starts, [ring.size])))
    return frozenset(int(x) for x in np.unique(ring[starts][lengths >= need]))


def frame_connectivity(
    graph: RegionGraph,
    labels: np.ndarray,
    *,
    min_contact_px: float | None = None,
    band_px: float | None = None,
) -> Connectivity:
    """확정된 연결 기준 (J1-12, 모듈 설명) 으로 만든 연결성.

    인접 쌍은 경계 길이가 ``min_contact_px`` 이상인 쌍, 고정 영역은 프레임 띠 안쪽 경계선에 그만큼
    연속으로 닿은 영역이다 (:func:`anchored_on_frame_ring`). 두 곳에 같은 폭을 쓴다.

    ``graph`` 와 ``labels`` 는 같은 영역 번호를 써야 한다 (**축약 전**). 병합 그룹을 축약해 풀 때는
    이 결과를 :func:`contract_connectivity` 로 접는다.

    기준을 이렇게 좁히면 어떤 배정으로도 프레임에 이어질 수 없는 영역이 생길 수 있다
    (:func:`unreachable`). 그런 그림은 지지 없이는 만들 수 없고, 연결성을 넣은 정수계획은
    ValueError 를 낸다.
    """
    need = _contact_px(min_contact_px)
    ids = {v.region_id for v in graph.vertices}
    if ids != {int(x) for x in np.unique(labels)}:
        raise ValueError("graph vertices and label map have different regions")
    anchored = anchored_on_frame_ring(labels, min_contact_px=need, band_px=band_px)
    return connectivity_from_graph(graph, anchored, min_contact_px=need)


def contract_connectivity(
    conn: Connectivity, merge_groups: Iterable[Iterable[int]]
) -> Connectivity:
    """병합 그룹마다 영역 하나로 접는다. 대표 id 는 그룹의 최솟값이다.

    ``acyclic.contract_merge_groups`` 와 같은 id 규칙이라, 같은 그룹으로 축약한 그래프와 정점이
    일치한다. 그룹 안의 인접 쌍은 없어지고, 구성원 하나라도 고정이면 대표도 고정이다.
    """
    rep = {v: v for v in conn.vertices}
    seen: set[int] = set()
    for group in merge_groups:
        members = sorted(set(group))
        unknown = [v for v in members if v not in rep]
        if unknown:
            raise ValueError(f"unknown vertices {unknown}")
        if seen.intersection(members):
            raise ValueError(
                f"merge groups overlap: {sorted(seen.intersection(members))}"
            )
        seen.update(members)
        for v in members:
            rep[v] = members[0]
    pairs = set()
    for a, b in conn.pairs:
        ra, rb = rep[a], rep[b]
        if ra != rb:
            pairs.add((min(ra, rb), max(ra, rb)))
    return Connectivity(
        frozenset(rep.values()),
        frozenset(pairs),
        frozenset(rep[v] for v in conn.anchored),
    )


def restrict_connectivity(conn: Connectivity, vertices: Iterable[int]) -> Connectivity:
    """정점 부분집합으로 줄인다. 양 끝이 모두 남은 인접 쌍만 남는다."""
    keep = frozenset(vertices)
    unknown = sorted(keep - conn.vertices)
    if unknown:
        raise ValueError(f"unknown vertices {unknown}")
    return Connectivity(
        keep,
        frozenset((a, b) for a, b in conn.pairs if a in keep and b in keep),
        conn.anchored & keep,
    )


def _components(vertices: Iterable[int], conn: Connectivity) -> list[tuple[int, ...]]:
    """``vertices`` 가 유도하는 인접 그래프의 연결 성분. 성분 안과 성분끼리 모두 오름차순."""
    inside = set(vertices)
    out: list[tuple[int, ...]] = []
    seen: set[int] = set()
    for start in sorted(inside):
        if start in seen:
            continue
        seen.add(start)
        stack, comp = [start], [start]
        while stack:
            for nb in conn.neighbors[stack.pop()]:
                if nb in inside and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
                    comp.append(nb)
        out.append(tuple(sorted(comp)))
    return out


def find_unanchored(
    sheet: Mapping[int, int], conn: Connectivity
) -> list[tuple[int, ...]]:
    """시트마다 프레임에 이어지지 않는 성분. 시트 번호 순, 그 안에서는 최소 id 순.

    돌려주는 성분마다 고정 영역이 하나도 없다. 빈 목록이면 모든 시트가 프레임에 이어진다.
    """
    if set(sheet) != conn.vertices:
        raise ValueError("sheet map and connectivity have different vertices")
    by_sheet: dict[int, list[int]] = {}
    for v, k in sheet.items():
        by_sheet.setdefault(k, []).append(v)
    out: list[tuple[int, ...]] = []
    for k in sorted(by_sheet):
        out.extend(
            comp
            for comp in _components(by_sheet[k], conn)
            if conn.anchored.isdisjoint(comp)
        )
    return out


def boundary(component: Iterable[int], conn: Connectivity) -> tuple[int, ...]:
    """N(S) — S 밖에 있으면서 S 의 영역과 맞닿은 영역들 (오름차순)."""
    inside = set(component)
    return tuple(sorted({nb for v in inside for nb in conn.neighbors[v]} - inside))


def separator(component: Iterable[int], conn: Connectivity) -> tuple[int, ...]:
    """N(S) 가운데 고정 영역 쪽과 실제로 이어진 영역만 (오름차순). 절단면의 우변에 쓴다.

    S 에는 고정 영역이 없어야 한다. S 의 영역에서 고정 영역까지 가는 길은 N(S) 를 지나고,
    그 길이 **마지막으로** 지나는 N(S) 의 영역은 그 뒤로 S 와 N(S) 를 다시 밟지 않고 고정 영역에
    닿는다. 그래서 「그 자신이 고정이거나, S 와 N(S) 를 뺀 그래프에서 고정 영역과 이어진 영역에
    맞닿은」 N(S) 의 영역만 모아도 여전히 S 를 고정 영역과 갈라놓는다. N(S) 의 부분집합이므로
    부등식 ``x[u,k] ≤ Σ_{v ∈ 이 집합} x[v,k]`` 는 N(S) 전체를 쓴 것보다 강하다.
    """
    inside = set(component)
    if not conn.anchored.isdisjoint(inside):
        raise ValueError("component must not contain an anchored region")
    ring = set(boundary(inside, conn))
    blocked = inside | ring
    reach = {a for a in conn.anchored if a not in blocked}
    stack = list(reach)
    while stack:
        for nb in conn.neighbors[stack.pop()]:
            if nb not in blocked and nb not in reach:
                reach.add(nb)
                stack.append(nb)
    return tuple(
        sorted(
            v
            for v in ring
            if v in conn.anchored or any(nb in reach for nb in conn.neighbors[v])
        )
    )


def forced_groups(conn: Connectivity) -> list[tuple[int, ...]]:
    """어떤 연결된 배정에서도 같은 시트에 놓일 수밖에 없는, **서로 이어진** 영역 묶음.

    크기 2 이상인 묶음만, 묶음 안과 묶음끼리 모두 오름차순으로 돌려준다.

    고정 영역에서 영역 v 로 가는 모든 길이 영역 d 를 지나면 (d 가 v 의 관문이면), v 가 시트 k 에서
    프레임에 이어지려면 d 도 시트 k 에 있어야 한다. 그래서 v 와 d 는 같은 시트다. 다른 영역
    하나에 둘러싸인 영역이 가장 흔한 예다. 관문은 고정 영역들에 가상의 뿌리를 이은 그래프의 지배
    관계 (immediate dominator) 로 찾고, 영역마다 관문을 따라 올라가며 묶는다.

    d 에서 v 로 가는 길 위의 영역들도 모두 d 를 관문으로 가지므로 한 묶음은 맞닿은 영역들로
    이어진 덩어리다. 그래서 묶음마다 영역 하나로 접어도 (:func:`contract_connectivity`)
    「프레임에 이어지는가」 의 판정이 그대로다.

    순서 제약 때문에 같은 시트가 되는 영역들 (a ≤ b ≤ a) 은 여기서 묶지 않는다. 그런 영역들은
    맞닿아 있지 않을 수 있어서, 접으면 떨어져 있는 조각이 이어진 것으로 잘못 판정된다.

    고정 영역에 닿을 수 없는 영역이 있으면 ValueError 다 (:func:`unreachable`).
    """
    stuck = unreachable(conn)
    if stuck:
        raise ValueError(f"regions {stuck} cannot reach any anchored region")
    root = -1  # region_id 는 0 이상이다
    reach = nx.DiGraph()
    reach.add_node(root)
    reach.add_nodes_from(sorted(conn.vertices))
    for a in sorted(conn.anchored):
        reach.add_edge(root, a)
    for a, b in sorted(conn.pairs):
        reach.add_edge(a, b)
        reach.add_edge(b, a)
    gate = nx.immediate_dominators(reach, root)

    def top(v: int) -> int:
        """관문을 따라 올라가 뿌리 바로 아래에서 멈춘다 — 그 영역이 묶음의 머리다."""
        while gate[v] != root:
            v = gate[v]
        return v

    groups: dict[int, list[int]] = {}
    for v in sorted(conn.vertices):
        groups.setdefault(top(v), []).append(v)
    return sorted(tuple(members) for members in groups.values() if len(members) > 1)


def unreachable(conn: Connectivity) -> list[int]:
    """어떤 배정으로도 프레임에 이어질 수 없는 영역 (오름차순).

    전체 인접 그래프에서 고정 영역이 없는 성분의 영역들이다. 비어 있지 않으면 연결성을
    경성 제약으로 둔 문제에 해가 없다. 비어 있으면 모두 한 시트에 둔 배정이 늘 연결된다.
    """
    return sorted(
        v
        for comp in _components(conn.vertices, conn)
        if conn.anchored.isdisjoint(comp)
        for v in comp
    )

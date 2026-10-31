"""배정 국소 탐색 — 지지 비용과 최소 폭 벌점을 넣은 근사 해법 (Y5-3, 제안서 3.2).

담당: 이예은 · 작업 항목: Y5-3

정수계획 (``assign_ilp``) 은 가림 쌍 · 깊이 왜곡 · 연결성까지 정확히 풀지만, 지지 길이와
최소 폭 위반은 시트에 놓인 영역 합집합의 기하 성질이라 선형식으로 쓸 수 없다. 여기서는 배정
하나에서 출발해 조금씩 바꿔 가며 비용이 줄어드는 쪽으로만 움직인다.

이웃
----
* **이동** — 영역 하나를 다른 시트로 옮긴다. 순서 제약 (``sheet[u] ≤ sheet[v]``) 이나 간격
  상한 (``sheet[v] − sheet[u] ≤ G``) 에 걸리는 영역은 필요한 만큼만 같은 방향으로 따라
  옮긴다 (밀기). 밀어도 시트 범위 안에서 제약을 맞출 수 없으면 버린다.
* **교환** — 다른 시트에 놓인 두 영역의 시트를 맞바꾼다. 제약을 어기면 버린다.

그래서 출발 배정이 두 제약을 지키면 결과도 지킨다. 밀기가 없으면 가림 관계가 촘촘한 그림에서
영역 하나만으로는 거의 움직일 수 없다. 출발 배정은 보통 같은
비용표로 푼 Ishikawa 해다 (``solve_ishikawa(cost.unary, cost.order,
same_sheet_penalty=cost.same_sheet_penalty, max_gap=cost.max_gap)``). Ishikawa 는 분절 항
(``cost.seam_penalty``) 을 모르므로 출발 해는 분절을 보지 않은 해이고, 분절은 여기서 줄인다.

「가림 쌍 + 깊이 왜곡 + 분절」 은 ``AssignCost.total`` 이다 (분절은 λ_s = 0 이면 없다).

두 가지 비용
------------
``mode="connected"`` (정확해와 비교용)
    (떠 있는 조각 수, 가림 쌍 + 깊이 왜곡 + 분절) 을 사전식으로 줄인다. 떠 있는 조각이 늘어나는
    이웃은 받지 않고, 조각 수가 같을 때만 비용을 본다. 조각이 0 이 되면 연결성을 넣은
    정수계획과 같은 문제를 푸는 것이라 비용을 그 최적값과 바로 비교할 수 있다.

``mode="full"`` (만들 배정용)
    가림 쌍 + 깊이 왜곡 + 분절 + λ_c · 지지 길이 [px] + λ_w · 최소 폭 위반 길이 [px] 를 줄인다.
    떠 있는 조각을 금지하지 않고 지지 길이로 값을 매긴다. 지지 길이는 :class:`SupportLength`,
    최소 폭 위반 길이는 ``assign_penalty.WidthPenalty`` 다.

순서
----
영역을 id 오름차순으로 돌며 영역마다 가장 좋은 이동을 고르고 (같으면 앞 시트), 한 바퀴 동안
이동이 없었을 때만 교환을 id 쌍 오름차순으로 훑어 처음 나온 개선을 받는다. 한 바퀴 동안
아무것도 못 바꾸면 끝난다. 난수를 쓰지 않아 같은 입력에 같은 결과가 나온다. 비용이 매번
줄어들므로 반드시 끝난다. 결과는 국소 최적이고 전역 최적이라는 보장은 없다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Literal

import numpy as np

from paper_theater.config import CFG
from paper_theater.graph.assign_cost import AssignCost
from paper_theater.graph.assign_penalty import WidthPenalty
from paper_theater.graph.connectivity import Connectivity, _components

__all__ = [
    "LocalSearchResult",
    "Segment",
    "SupportLength",
    "local_search",
    "violations",
]

Mode = Literal["connected", "full"]

Segment = tuple[tuple[float, float], tuple[float, float]]
"""지지 선분 ``((r0, c0), (r1, c1))`` — 화소 좌표 (행, 열). 첫 점이 떠 있는 조각 쪽, 둘째 점이 잇는 곳."""


# ---------------------------------------------------------------------------
# 지지 길이
# ---------------------------------------------------------------------------


class SupportLength:
    """시트 한 장의 직선 지지 길이 [px]. 구성원 집합으로 기억한다.

    시트에 놓인 영역을 연결 기준 (``connectivity.frame_connectivity``, J1-12 — 1 mm 이상
    맞닿아야 이어진 것) 으로 조각으로 나눈다. 프레임에 고정된 영역이 든 조각은 프레임과 한
    몸이고, 나머지가 **떠 있는 조각**이다. 지지 길이는 떠 있는 조각을 모두 프레임 쪽에 잇는
    가장 짧은 직선들의 길이 합 (최소 신장 트리) 이다.

    * 조각 사이 거리 = 두 조각의 화소 사이 최단 직선거리. 맞닿아 있으면 (폭이 모자라
      이어지지 않은 것) 1 px.
    * 조각에서 프레임까지 = max(1, 테두리 거리 − 프레임 띠 폭). 프레임과 한 몸인 조각까지의
      거리와 비교해 짧은 쪽.

    거리 계산은 ``graph/supports.py`` (G3) 와 같고, 조각을 나누는 기준만 다르다 — G3 는 화소가
    닿으면 한 조각 (F2), 여기는 확정된 연결 기준이다.

    지지 선분 (:meth:`segments`) 은 그 트리의 간선을 화소 좌표로 돌려준다. 도면이 선분에 폭을 줘
    그려 떠 있는 조각을 프레임 쪽에 잇는다 (2026-10-29 정아람 합의). 도면은 **매팅 후 라벨맵** 과 그
    연결성 (``geometry.drawing.label_connectivity``) 으로 이 클래스를 만들어 부른다.

    입력
        labels: int 라벨맵. 값이 region_id.
        conn: 연결성. 병합 그룹을 축약해 풀 때는 축약한 것 (``contract_connectivity``).
        merge_groups: ``conn`` 을 축약할 때 쓴 그룹. 대표 id = 그룹의 최솟값.
        band_px: 프레임 띠 폭. 기본 ``CFG.w_f_px``.
    """

    def __init__(
        self,
        labels: np.ndarray,
        conn: Connectivity,
        merge_groups: Iterable[Iterable[int]] = (),
        *,
        band_px: float | None = None,
    ) -> None:
        labels = np.asarray(labels)
        if labels.ndim != 2:
            raise ValueError(f"labels 는 2차원이어야 한다: {labels.shape}")
        if band_px is None:
            band_px = CFG.w_f_px
        if not band_px >= 0:
            raise ValueError(f"band_px must be >= 0, got {band_px}")
        rids = np.unique(labels)
        rep = {int(r): int(r) for r in rids}
        for group in merge_groups:
            members = sorted(set(group))
            unknown = [r for r in members if r not in rep]
            if unknown:
                raise ValueError(f"unknown regions {unknown}")
            for r in members:
                rep[r] = members[0]
        if set(rep.values()) != set(conn.vertices):
            raise ValueError("label map and connectivity have different regions")
        self._conn = conn
        self._order = sorted(conn.vertices)
        self._position = {v: i for i, v in enumerate(self._order)}
        to_position = np.array([self._position[rep[int(r)]] for r in rids])
        self._index = to_position[np.searchsorted(rids, labels)]  # 화소 → 정점 순번
        self._slots = np.arange(len(self._order))

        from scipy.ndimage import minimum

        height, width = labels.shape
        rows = np.arange(height)[:, None]
        cols = np.arange(width)[None, :]
        border = np.minimum(
            np.minimum(rows, height - 1 - rows), np.minimum(cols, width - 1 - cols)
        )
        reach = np.asarray(minimum(border, self._index, self._slots), float)
        self._to_frame = np.maximum(1.0, reach - band_px)
        self._rows: dict[int, np.ndarray] = {}
        self._cache: dict[frozenset[int], tuple[float, int]] = {}

    def _gaps_from(self, v: int) -> np.ndarray:
        """정점 v 에서 모든 정점까지의 최단 직선거리 [px] (순번 순)."""
        i = self._position[v]
        if i not in self._rows:
            from scipy.ndimage import distance_transform_edt, minimum

            away = distance_transform_edt(self._index != i)
            self._rows[i] = np.asarray(minimum(away, self._index, self._slots), float)
        return self._rows[i]

    def sheet(self, members: Iterable[int]) -> tuple[float, int]:
        """이 영역들이 한 시트에 놓였을 때 (지지 길이 [px], 떠 있는 조각 수)."""
        key = frozenset(members)
        if key not in self._cache:
            unknown = sorted(key - self._conn.vertices)
            if unknown:
                raise ValueError(f"unknown regions {unknown}")
            self._cache[key] = self._measure(key)
        return self._cache[key]

    def sheet_px(self, members: Iterable[int]) -> float:
        return self.sheet(members)[0]

    def _measure(self, members: frozenset[int]) -> tuple[float, int]:
        _, _, tree = self._tree(members)
        return sum((d for _, _, d in tree), 0.0), len(tree)

    def _tree(self, members: frozenset[int]):
        """(떠 있는 조각들 [순번], 프레임과 한 몸인 순번, 트리 간선 [(조각 번호, 잇는 곳, 길이)]).

        잇는 곳은 ``"frame"`` (프레임 띠), ``"fixed"`` (프레임과 한 몸인 조각), 다른 떠 있는 조각
        번호 중 하나. 프레임 쪽에서 시작하는 Prim 이고, 같은 거리면 프레임 → 한 몸인 조각 → 앞 번호.
        """
        pieces = _components(members, self._conn)
        floating = [p for p in pieces if self._conn.anchored.isdisjoint(p)]
        fixed = [self._position[v] for p in pieces if p not in floating for v in p]
        slots = [[self._position[v] for v in p] for p in floating]
        if not floating:
            return slots, fixed, []
        gaps = [np.min([self._gaps_from(v) for v in p], axis=0) for p in floating]
        near, source = [], []
        for s, g in zip(slots, gaps, strict=True):
            to_frame = float(self._to_frame[s].min())
            to_fixed = float(g[fixed].min()) if fixed else np.inf
            near.append(min(to_frame, to_fixed))
            source.append("frame" if to_frame <= to_fixed else "fixed")
        todo = list(range(len(floating)))
        tree = []
        while todo:
            j = min(todo, key=lambda t: (near[t], t))
            tree.append((j, source[j], float(near[j])))
            todo.remove(j)
            for t in todo:
                d = float(gaps[j][slots[t]].min())
                if d < near[t]:
                    near[t], source[t] = d, j
        return slots, fixed, tree

    def segments(self, members: Iterable[int]) -> list[Segment]:
        """이 영역들이 한 시트에 놓였을 때 떠 있는 조각을 잇는 지지 선분. 떠 있는 조각이 없으면 [].

        선분 하나가 트리 간선 하나이고 (트리에 넣은 순서), 길이 합이 :meth:`sheet_px` 와 같다.

        * 조각 ↔ 조각 (또는 프레임과 한 몸인 조각): 두 쪽 화소 중심 사이 가장 짧은 선분. 같은 거리면
          행 · 열 순으로 앞선 화소.
        * 조각 ↔ 프레임: 테두리에 가장 가까운 조각 화소에서 가장 가까운 테두리 쪽으로 곧게, 프레임 띠
          안쪽 경계까지 (``테두리 거리 − 띠 폭``). 그 거리가 1 px 보다 짧으면 (이미 띠에 걸쳤지만 접촉이
          연결 기준에 모자란 조각) 지지 길이 정의대로 1 px 만큼 — 사진 테두리에 붙은 조각이면 끝점이
          사진 밖 1 px (행 −1 · H, 열 −1 · W) 일 수 있다. 도면은 프레임 띠와 합치므로 상관없다.
        """
        key = frozenset(members)
        unknown = sorted(key - self._conn.vertices)
        if unknown:
            raise ValueError(f"unknown regions {unknown}")
        slots, fixed, tree = self._tree(key)
        out = []
        for j, target, length in tree:
            piece = np.isin(self._index, slots[j])
            if target == "frame":
                out.append(self._to_frame_segment(piece, length))
            else:
                goal = fixed if target == "fixed" else slots[target]
                out.append(self._between(piece, np.isin(self._index, goal)))
        return out

    def _between(self, piece: np.ndarray, goal: np.ndarray) -> Segment:
        from scipy.ndimage import distance_transform_edt

        dist, (ri, ci) = distance_transform_edt(~piece, return_indices=True)
        masked = np.where(goal, dist, np.inf)
        r, c = np.unravel_index(int(np.argmin(masked)), masked.shape)
        return (float(ri[r, c]), float(ci[r, c])), (float(r), float(c))

    def _to_frame_segment(self, piece: np.ndarray, length: float) -> Segment:
        height, width = piece.shape
        rows, cols = np.nonzero(piece)  # 행 · 열 순
        sides = np.stack([rows, height - 1 - rows, cols, width - 1 - cols])
        border = sides.min(axis=0)
        i = int(np.argmin(border))
        side = int(np.argmin(sides[:, i]))
        r, c = float(rows[i]), float(cols[i])
        step = [(-length, 0.0), (length, 0.0), (0.0, -length), (0.0, length)][side]
        return (r, c), (r + step[0], c + step[1])

    def segments_by_sheet(self, sheet: Mapping[int, int]) -> dict[int, list[Segment]]:
        """시트 번호 → 지지 선분 목록 (:meth:`segments`). 떠 있는 조각이 없는 시트는 빈 목록."""
        if set(sheet) != self._conn.vertices:
            raise ValueError("sheet map and connectivity have different vertices")
        return {k: self.segments(vs) for k, vs in sorted(_members(sheet).items())}

    def by_sheet(self, sheet: Mapping[int, int]) -> dict[int, tuple[float, int]]:
        """시트 번호 → (지지 길이 [px], 떠 있는 조각 수)."""
        if set(sheet) != self._conn.vertices:
            raise ValueError("sheet map and connectivity have different vertices")
        return {k: self.sheet(vs) for k, vs in sorted(_members(sheet).items())}

    def total_px(self, sheet: Mapping[int, int]) -> float:
        return sum((s for s, _ in self.by_sheet(sheet).values()), 0.0)

    def n_floating(self, sheet: Mapping[int, int]) -> int:
        return sum(n for _, n in self.by_sheet(sheet).values())


def _members(sheet: Mapping[int, int]) -> dict[int, set[int]]:
    out: dict[int, set[int]] = {}
    for v, k in sheet.items():
        out.setdefault(k, set()).add(v)
    return out


# ---------------------------------------------------------------------------
# 탐색
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LocalSearchResult:
    sheet: dict[int, int]
    """영역 id → 시트 (0 이 맨 앞)."""
    cost: float
    """가림 쌍 + 깊이 왜곡 + 분절 (``AssignCost.total``). 정수계획의 cost 와 같은 잣대
    (정수계획에 ``seam=cost.seam_penalty`` 를 넣었을 때)."""
    n_floating: int | None
    """떠 있는 조각 수. 연결성을 안 준 full 모드가 아니면 항상 채운다."""
    support_px: float | None
    """지지 길이 [px]. full 모드에서만."""
    width_px: float | None
    """최소 폭 위반 길이 [px]. full 모드에서만."""
    total: float
    """줄인 값. connected 는 ``cost``, full 은 cost + λ_c·support_px + λ_w·width_px."""
    n_moves: int
    n_swaps: int
    n_passes: int
    converged: bool
    """더 나은 이웃이 없어서 끝났는지. ``max_steps`` 에 걸려 멈췄으면 False."""


def violations(cost: AssignCost, sheet: Mapping[int, int]) -> list[tuple[int, int]]:
    """순서 제약이나 간격 상한을 어긴 쌍 (u, v). 시트 범위를 벗어난 영역은 (v, v)."""
    bad = [(v, v) for v in sorted(sheet) if not 0 <= sheet[v] < cost.K]
    for u, v in cost.order:
        gap = sheet[v] - sheet[u]
        if gap < 0 or gap > cost.max_gap.get((u, v), cost.K - 1):
            bad.append((u, v))
    return bad


def local_search(
    cost: AssignCost,
    start: Mapping[int, int],
    *,
    mode: Mode,
    connectivity: Connectivity | None = None,
    support: SupportLength | None = None,
    width: WidthPenalty | None = None,
    support_weight: float | None = None,
    width_weight: float | None = None,
    max_steps: int | None = None,
) -> LocalSearchResult:
    """``start`` 에서 이동 · 교환으로 비용을 줄인다 (모듈 설명).

    입력
        cost: ``assign_cost(graph, K, scope)``. 비용표 · 순서 · 간격 상한.
        start: 출발 배정. 순서 제약과 간격 상한을 지켜야 한다.
        mode: ``"connected"`` 는 ``connectivity`` 가, ``"full"`` 은 ``support`` · ``width`` 가
            필요하다.
        support_weight: λ_c. 기본 ``CFG.optimization.support_weight``.
        width_weight: λ_w. 기본 ``CFG.optimization.min_width_weight``.
        max_steps: 받아들이는 이동 · 교환 수의 상한. 기본은 제한 없음 (끝까지).

    개선으로 치는 최소 폭은 ``CFG.optimization.exact_solve_stage2_tol`` [px] 이다 (부동소수
    오차로 제자리를 맴돌지 않게).

    오류
        ValueError: 출발 배정이 제약을 어기거나 영역이 비용표와 다를 때, 모드에 필요한 인자가
            빠졌을 때.
    """
    sheet = {int(v): int(k) for v, k in start.items()}
    if set(sheet) != set(cost.unary):
        raise ValueError("start and cost have different regions")
    bad = violations(cost, sheet)
    if bad:
        raise ValueError(f"start violates order / gap limits: {bad[:5]}")
    if max_steps is not None and max_steps < 0:
        raise ValueError(f"max_steps must be >= 0, got {max_steps}")
    tol = CFG.optimization.exact_solve_stage2_tol

    if mode == "connected":
        if connectivity is None:
            raise ValueError("mode='connected' needs connectivity")
        if connectivity.vertices != set(sheet):
            raise ValueError("connectivity and cost have different regions")
        counted: dict[frozenset[int], int] = {}

        def count(members: frozenset[int]) -> int:
            if members not in counted:
                counted[members] = sum(
                    1
                    for p in _components(members, connectivity)
                    if connectivity.anchored.isdisjoint(p)
                )
            return counted[members]

        def cheap(members: frozenset[int]) -> float:
            return 0.0

        dear = None
    elif mode == "full":
        if support is None or width is None:
            raise ValueError("mode='full' needs support and width")
        opt = CFG.optimization
        lam_c = opt.support_weight if support_weight is None else support_weight
        lam_w = opt.min_width_weight if width_weight is None else width_weight
        if not lam_c >= 0 or not lam_w >= 0:
            raise ValueError(f"weights must be >= 0, got {lam_c}, {lam_w}")
        if width.vertices != set(sheet):
            raise ValueError("width penalty and cost have different regions")

        def count(members: frozenset[int]) -> int:
            return 0

        def cheap(members: frozenset[int]) -> float:
            return lam_c * support.sheet_px(members) if members else 0.0

        def dear(members: frozenset[int]) -> float:
            return lam_w * width.sheet_px(members) if members else 0.0

    else:
        raise ValueError(f"unknown mode {mode!r}")

    K = cost.K
    order = sorted(sheet)
    limits = {e: cost.max_gap.get(e, K - 1) for e in cost.order}
    before: dict[int, list[tuple[int, int]]] = {v: [] for v in order}  # (앞 영역, G)
    after: dict[int, list[tuple[int, int]]] = {v: [] for v in order}  # (뒤 영역, G)
    paired: dict[int, list[tuple[int, float]]] = {v: [] for v in order}
    seamed: dict[int, list[tuple[int, float]]] = {v: [] for v in order}
    touching: dict[int, list[tuple[int, int, int]]] = {v: [] for v in order}
    for u, v in cost.order:
        touching[u].append((u, v, limits[u, v]))
        touching[v].append((u, v, limits[u, v]))
        before[v].append((u, limits[u, v]))
        after[u].append((v, limits[u, v]))
    for (u, v), w in cost.same_sheet_penalty.items():
        paired[u].append((v, w))
        paired[v].append((u, w))
    for (a, b), p in cost.seam_penalty.items():
        seamed[a].append((b, p))
        seamed[b].append((a, p))
    on = {k: frozenset(vs) for k, vs in _members(sheet).items()}

    def pushed(v: int, b: int) -> dict[int, int] | None:
        """v 를 시트 b 로 옮길 때 바뀌는 영역 → 새 시트. 제약에 걸리는 영역은 같이 민다.

        뒤로 옮기면 v 보다 뒤여야 하는 영역과 간격 상한에 걸리는 앞 영역이, 앞으로 옮기면 그
        반대가 필요한 만큼만 따라온다. 시트 범위를 벗어나야 하면 None.
        """
        up = b > sheet[v]
        new = {v: b}
        stack = [v]
        while stack:
            x = stack.pop()
            s = new[x]
            if up:  # 뒤 영역은 s 이상, 앞 영역은 s − G 이상
                needs = [(y, s) for y, _ in after[x]]
                needs += [(u, s - g) for u, g in before[x]]
            else:  # 앞 영역은 s 이하, 뒤 영역은 s + G 이하
                needs = [(u, s) for u, _ in before[x]]
                needs += [(y, s + g) for y, g in after[x]]
            for y, bound in needs:
                now = new.get(y, sheet[y])
                if (now < bound) if up else (now > bound):
                    if y == v or not 0 <= bound < K:
                        return None
                    new[y] = bound
                    stack.append(y)
        return new

    def base_change(new: Mapping[int, int]) -> float:
        """가림 쌍 + 깊이 왜곡 + 분절의 변화."""
        d = 0.0
        seen: set[tuple[int, int]] = set()
        apart: set[tuple[int, int]] = set()
        for x, s in new.items():
            d += cost.unary[x][s] - cost.unary[x][sheet[x]]
            for o, w in paired[x]:
                if (o, x) in seen:
                    continue
                seen.add((x, o))
                d += w * ((new.get(o, sheet[o]) == s) - (sheet[o] == sheet[x]))
            for o, p in seamed[x]:
                if (o, x) in apart:
                    continue
                apart.add((x, o))
                d += p * ((new.get(o, sheet[o]) != s) - (sheet[o] != sheet[x]))
        return d

    def change(new: Mapping[int, int], best: float) -> tuple[int, float] | None:
        """``new`` 대로 바꿀 때 (조각 수 변화, 비용 변화). 가망 없으면 None."""
        after_on = {
            k: set(on.get(k, ())) for x, s in new.items() for k in (sheet[x], s)
        }
        for x, s in new.items():
            after_on[sheet[x]].discard(x)
            after_on[s].add(x)
        olds = [on.get(k, frozenset()) for k in after_on]
        news = [frozenset(m) for m in after_on.values()]
        dn = sum(map(count, news)) - sum(map(count, olds))
        if dn > 0:
            return None
        d = base_change(new) + sum(map(cheap, news)) - sum(map(cheap, olds))
        if dear is not None:
            # 폭 검사는 느리다. 새 벌점이 0 이어도 못 이기면 재지 않는다
            d -= sum(map(dear, olds))
            if d >= min(best, -tol):
                return None
            d += sum(map(dear, news))
        return dn, d

    def apply(new: Mapping[int, int]) -> None:
        for x, s in new.items():
            on[sheet[x]] = on[sheet[x]] - {x}
            on[s] = on.get(s, frozenset()) | {x}
            sheet[x] = s

    def improves(c: tuple[int, float] | None) -> bool:
        return c is not None and (c[0] < 0 or c[1] < -tol)

    n_moves = n_swaps = n_passes = 0
    converged = False

    def room() -> bool:
        return max_steps is None or n_moves + n_swaps < max_steps

    while room():
        n_passes += 1
        changed = False
        for v in order:
            if not room():
                break
            best: tuple[int, float] | None = None
            chosen: dict[int, int] = {}
            for b in range(K):
                new = pushed(v, b) if b != sheet[v] else None
                if new is None:
                    continue
                bound = best[1] if best is not None and best[0] == 0 else np.inf
                c = change(new, bound)
                if improves(c) and (best is None or c < best):
                    best, chosen = c, new
            if best is not None:
                apply(chosen)
                n_moves += 1
                changed = True
        if changed:
            continue
        for i, v in enumerate(order):
            for u in order[i + 1 :]:
                if sheet[v] == sheet[u] or not room():
                    continue
                new = {v: sheet[u], u: sheet[v]}
                if not all(
                    0 <= new.get(q, sheet[q]) - new.get(p, sheet[p]) <= g
                    for x in (v, u)
                    for p, q, g in touching[x]
                ):
                    continue
                if improves(change(new, np.inf)):
                    apply(new)
                    n_swaps += 1
                    changed = True
        if not changed:
            converged = True
            break

    assert not violations(cost, sheet)
    base = cost.total(sheet)
    if mode == "connected":
        n_floating: int | None = sum(count(m) for m in on.values() if m)
        support_px = width_px = None
        total = base
    else:
        support_px = support.total_px(sheet)
        n_floating = support.n_floating(sheet)
        width_px = width.total_px(sheet)
        total = base + lam_c * support_px + lam_w * width_px
    return LocalSearchResult(
        sheet=dict(sorted(sheet.items())),
        cost=base,
        n_floating=n_floating,
        support_px=support_px,
        width_px=width_px,
        total=total,
        n_moves=n_moves,
        n_swaps=n_swaps,
        n_passes=n_passes,
        converged=converged,
    )

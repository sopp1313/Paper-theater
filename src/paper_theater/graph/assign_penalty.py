"""최소 폭 벌점 — 배정의 최소 폭 위반 길이 (Y5-2, 제안서 3.2).

담당: 이예은 · 작업 항목: Y5-2

시트에 놓인 영역의 합집합에서 재료 최소 폭 ``w_min`` 보다 가는 부분을 국소 폭 검사
(``geometry/width.py``, Y3-12) 로 찾아 **벌점으로만** 센다. 형상은 고치지 않는다 — 라벨맵도
배정도 건드리지 않는다.

    위반 길이 [px] = 가늘다고 판정된 화소 수 / w_min_px

가는 띠의 넓이를 폭으로 나눈 것이라 띠의 길이에 해당한다 (제안서 목적 함수의 「최소 폭 위반
길이」). 같은 시트 가림 쌍의 w [px] · 지지 길이 [px] 와 단위가 같아 그대로 더할 수 있다.
판정 규칙은 ``width.provisional_rule`` 이고 **J3-12 (정아람) 확정 전 임시**다.

이 값은 영역 합집합의 기하 성질이라 영역 × 시트의 선형식으로 쓸 수 없다. 그래서 정수계획
(``assign_ilp``) 에는 넣지 않고 근사 해법의 비용과 사후 평가에만 쓴다.

시트별로 기억한다
-----------------
한 장을 재는 데 0.1 초쯤 걸린다 (1024 px, 거리 변환). 국소 탐색은 배정을 조금씩 바꿔 가며
수천 번 재므로 :class:`WidthPenalty` 가 「그 시트에 놓인 영역 집합」 을 열쇠로 결과를 기억한다.
영역 하나를 옮기면 두 시트만 바뀌고 나머지는 기억한 값을 쓴다. 벌점은 시트 번호와 무관하고
구성원에만 달려 있다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping

import numpy as np

from paper_theater.geometry.width import (
    Rule,
    _scale,
    check_mask_width,
    provisional_rule,
)

__all__ = ["WidthPenalty", "width_violation_px"]


class WidthPenalty:
    """라벨맵 하나에 대한 시트별 최소 폭 위반 길이 [px]. 구성원 집합으로 기억한다.

    입력
        labels: int 라벨맵. 값이 region_id.
        merge_groups: 병합 그룹을 축약한 그래프의 시트 맵 (대표 id = 그룹의 최솟값) 을 받을 때
            넘긴다. 대표가 놓인 시트에 그룹 구성원이 모두 놓인 것으로 본다. 없으면 시트 맵의
            열쇠가 라벨맵의 region_id 그대로여야 한다.
        w_min_mm · mm_per_px · rule: ``geometry.width.check_sheet_width`` 와 같다. 기본값은
            config 의 ``w_min`` (1 mm), ``CFG.s_mm_per_px``, ``provisional_rule``.

    라벨맵은 읽기만 한다.
    """

    def __init__(
        self,
        labels: np.ndarray,
        merge_groups: Iterable[Iterable[int]] = (),
        *,
        w_min_mm: float | None = None,
        mm_per_px: float | None = None,
        rule: Rule = provisional_rule,
    ) -> None:
        labels = np.asarray(labels)
        self._w_min_px, self._mm_per_px = _scale(labels.shape, w_min_mm, mm_per_px)
        self._rule = rule
        self._rids = np.unique(labels)
        self._index = np.searchsorted(self._rids, labels)  # 화소 → 영역의 순번
        self._position = {int(r): i for i, r in enumerate(self._rids)}
        self._members: dict[int, tuple[int, ...]] = {r: (r,) for r in self._position}
        grouped: set[int] = set()
        for group in merge_groups:
            members = tuple(sorted(set(group)))
            unknown = [r for r in members if r not in self._position]
            if unknown:
                raise ValueError(f"unknown regions {unknown}")
            if grouped.intersection(members):
                raise ValueError(
                    f"merge groups overlap: {sorted(grouped.intersection(members))}"
                )
            grouped.update(members)
            for r in members[1:]:
                del self._members[r]
            self._members[members[0]] = members
        self._cache: dict[frozenset[int], float] = {}
        self.n_evaluated = 0
        """실제로 폭 검사를 돌린 횟수 (기억한 값을 쓴 것은 세지 않는다)."""

    @property
    def vertices(self) -> frozenset[int]:
        """시트 맵이 가져야 하는 열쇠 — 병합 그룹은 대표 하나."""
        return frozenset(self._members)

    def sheet_px(self, members: Iterable[int]) -> float:
        """이 영역들이 한 시트에 놓였을 때 그 시트의 위반 길이 [px]."""
        key = frozenset(members)
        if key not in self._cache:
            unknown = sorted(key - self._members.keys())
            if unknown:
                raise ValueError(f"unknown regions {unknown}")
            on_sheet = np.zeros(self._rids.size, bool)
            for v in key:
                for r in self._members[v]:
                    on_sheet[self._position[r]] = True
            rows = check_mask_width(
                on_sheet[self._index],
                w_min_mm=self._w_min_px * self._mm_per_px,
                mm_per_px=self._mm_per_px,
                rule=self._rule,
            )
            self.n_evaluated += 1
            self._cache[key] = sum(r.failing_px for r in rows) / self._w_min_px
        return self._cache[key]

    def by_sheet(self, sheet: Mapping[int, int]) -> dict[int, float]:
        """시트 번호 → 위반 길이 [px]."""
        if set(sheet) != set(self._members):
            raise ValueError("sheet map and label map have different regions")
        on: dict[int, list[int]] = {}
        for v, k in sheet.items():
            on.setdefault(k, []).append(v)
        return {k: self.sheet_px(on[k]) for k in sorted(on)}

    def total_px(self, sheet: Mapping[int, int]) -> float:
        """배정 전체의 위반 길이 [px] — 시트별 값의 합."""
        return sum(self.by_sheet(sheet).values(), 0.0)


def width_violation_px(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    merge_groups: Iterable[Iterable[int]] = (),
    *,
    w_min_mm: float | None = None,
    mm_per_px: float | None = None,
    rule: Rule = provisional_rule,
) -> float:
    """배정 하나의 최소 폭 위반 길이 [px]. 여러 번 잴 때는 :class:`WidthPenalty` 를 쓴다."""
    return WidthPenalty(
        labels, merge_groups, w_min_mm=w_min_mm, mm_per_px=mm_per_px, rule=rule
    ).total_px(sheet)

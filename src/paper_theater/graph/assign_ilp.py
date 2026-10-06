"""정수계획 시트 배정 인터페이스 스텁 .
지금은 **더미**다. 실물 정수계획 배정(3.2)이 오기 전에 팀원이 호출할 수 있게
시그니처만 고정해 둔 것이고, 실물이 와도 ``assign(graph, K) -> dict[int, int]``
시그니처와 오류 조건은 유지한다.

더미 동작
--------
최장 경로 레벨링이다. ``bounds.earliest_levels`` 의 가장 앞 수준을 그대로 시트
번호로 쓴다. 0 이 맨 앞이고, u → v ("u 가 앞") 마다 ``sheet[u] < sheet[v]`` 를
지킨다. 순환이 있는 그래프는 먼저 ``acyclic.resolve_cycles`` 로 해소한다. 병합을 고른 성분은
순환이 남으므로 ``acyclic.contract_merge_groups(out, res.merge_groups)`` 로 축약한 그래프를 넘긴다.
"""

from __future__ import annotations

from paper_theater.graph.bounds import earliest_levels
from paper_theater.graph.structures import RegionGraph

__all__ = ["assign"]


def assign(graph: RegionGraph, K: int) -> dict[int, int]:
    """K 장 안에서 순서를 지키는 시트 배정. 지금은 더미 — 최장 경로 레벨링.

    입력
        graph: 살아 있는 간선이 DAG 인 영역 그래프. 삭제 간선과 방향 미정 쌍은
            순서 제약이 아니라 쓰지 않는다.
        K: 쓸 수 있는 시트 수 (>= 1).

    출력
        region_id → 시트 번호. 0 이 맨 앞. 키는 입력 그래프의 region_id 전부.

    보장
        - 살아 있는 간선 u → v 마다 ``sheet[u] < sheet[v]`` (순서 위반 없음).
        - 모든 시트 번호는 ``[0, K)`` 안이다.
        - 입력 그래프는 바뀌지 않는다.

    오류
        ValueError: K < 1, 순환이 있는 그래프, 또는 필요한 시트 수
            (최장 경로 + 1) 가 K 를 넘을 때.
    """
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    sheet = earliest_levels(graph.nx)  # 순환이 있으면 여기서 ValueError
    need = max(sheet.values(), default=-1) + 1
    if need > K:
        raise ValueError(f"graph needs {need} sheets, but K={K}")
    return sheet

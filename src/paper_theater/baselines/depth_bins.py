"""깊이만 보는 단순 배정 비교군 — 균등 깊이 구간 (B0) · 1D k-means (B2).

담당: 이윤교 · 받는 쪽: 이예은 (방법 비교 그림)

둘 다 영역의 대표 깊이 (``Vertex.depth_repr``) 만으로 시트를 정한다. 간선 (가림 관계) 은 보지 않는다.
구간 동적계획법 (``baselines/interval_dp.py``) 과 같은 입력 · 같은 출력 모양이라 그대로 나란히 잰다.

- :func:`uniform_depth_bins` (B0) — 깊이 범위 ``[min, max]`` 를 K 등분한다. 면적도 보지 않는다.
  깊이 지도를 K 단계로 양자화하는 가장 단순한 방법이다.
- :func:`kmeans_1d` (B2) — 면적 가중 1D k-means (Lloyd). 목적은 구간 동적계획법의 ``depth_var`` 와
  같고 (면적 가중 구간 내 깊이 분산), 이쪽은 국소 최적이라 값이 그 이상이다. 둘의 차이가
  「전역 최적을 구한 몫」이다.

출력
----
``interval_dp`` 와 같은 ``{region_id: sheet}``. 시트 0 이 맨 앞 (깊이는 클수록 멀다). 시트 번호는
``0..n_sheets−1`` 이 모두 쓰이고 깊이에 대해 단조 증가다. 빈 구간 · 빈 군집은 지우고 번호를 당기므로
쓴 시트 수가 K 보다 적을 수 있다. 난수를 쓰지 않아 같은 입력은 늘 같은 시트 맵이다.
"""

from __future__ import annotations

import numpy as np

from paper_theater.graph.structures import RegionGraph

__all__ = ["kmeans_1d", "uniform_depth_bins"]


def _points(graph: RegionGraph, K: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    """(깊이 오름차순 region_id, 깊이, 면적). 깊이가 같으면 region_id 순."""
    if K < 1:
        raise ValueError(f"K must be >= 1, got {K}")
    vs = sorted(graph.vertices, key=lambda v: (v.depth_repr, v.region_id))
    if not vs:
        raise ValueError("graph has no vertices")
    ids = [v.region_id for v in vs]
    d = np.array([float(v.depth_repr) for v in vs])
    a = np.array([float(v.area) for v in vs])
    return ids, d, a


def _sheet_map(ids: list[int], group: np.ndarray) -> dict[int, int]:
    """깊이 순 줄의 군 번호 (단조 비감소) → 빈 번호를 지운 시트 맵."""
    renumber = {int(k): i for i, k in enumerate(sorted(set(group.tolist())))}
    return dict(sorted((r, renumber[int(k)]) for r, k in zip(ids, group)))


def uniform_depth_bins(graph: RegionGraph, K: int) -> dict[int, int]:
    """B0 — 대표 깊이 범위 ``[min, max]`` 를 폭이 같은 K 구간으로 나눈다.

    구간 경계에 걸친 값은 뒤 구간에 넣고, 최댓값은 마지막 구간이다. 모든 영역의 깊이가 같으면 한 장이다.

    오류
        ValueError: 정점이 없을 때, K < 1 일 때.
    """
    ids, d, _a = _points(graph, K)
    lo, hi = float(d[0]), float(d[-1])
    if hi <= lo:
        return dict(sorted((r, 0) for r in ids))
    group = np.minimum(np.floor((d - lo) / (hi - lo) * K).astype(np.int64), K - 1)
    return _sheet_map(ids, group)


def kmeans_1d(graph: RegionGraph, K: int, *, max_iter: int = 100) -> dict[int, int]:
    """B2 — 면적 가중 1D k-means (Lloyd). 군집을 중심 깊이 순으로 시트에 놓는다.

    초기 중심은 면적 가중 분위 ``(k + 0.5) / K`` 의 깊이다 (난수 없음). 영역을 가장 가까운 중심에 붙이고
    (같은 거리면 앞 군집) 중심을 면적 가중 평균으로 다시 잡기를 배정이 안 바뀔 때까지 되풀이한다.
    영역이 하나도 안 붙은 군집은 중심을 그대로 두고, 끝까지 비면 시트에서 뺀다.

    국소 최적이다 — 같은 목적의 전역 최적은 ``interval_dp(graph, K, cost="depth_var")``.

    오류
        ValueError: 정점이 없을 때, K < 1 일 때, ``max_iter`` < 1 일 때.
    """
    if max_iter < 1:
        raise ValueError(f"max_iter must be >= 1, got {max_iter}")
    ids, d, a = _points(graph, K)
    # 면적 가중 분위: 누적 면적의 가운데 (자기 면적의 절반까지) 를 그 영역의 분위로 본다
    q = (np.cumsum(a) - a / 2) / a.sum()
    centers = np.interp((np.arange(K) + 0.5) / K, q, d)
    group = np.full(len(ids), -1, dtype=np.int64)
    for _ in range(max_iter):
        new = np.argmin(np.abs(d[:, None] - centers[None, :]), axis=1)  # 동률은 앞 군집
        if np.array_equal(new, group):
            break
        group = new
        for k in range(K):
            m = group == k
            if m.any():
                centers[k] = float((a[m] * d[m]).sum() / a[m].sum())
    # 1D 에서 가장 가까운 중심 배정은 깊이 순 줄의 연속 구간이다. 중심이 같아 순서가 뒤섞일 일은
    # 동률을 앞 군집에 주므로 없다 (뒤 군집이 빈다)
    order = np.argsort(centers, kind="stable")
    rank = np.empty(K, dtype=np.int64)
    rank[order] = np.arange(K)
    return _sheet_map(ids, rank[group])

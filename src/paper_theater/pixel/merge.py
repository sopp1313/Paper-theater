"""인접 영역 병합 — 병합 후 내부 깊이 범위 ≤ τ 일 때만 합친다.

담당: 이윤교 · 작업 항목: L2-3, L2-4 (G1 경로)

제안서 2.2: "인접한 두 영역은 병합 후 내부 깊이 범위가 τ 이하일 때만 병합합니다.
이는 3.1 병합 손실의 깊이 범위 인자를 상한으로 제한하는 것으로, 내부 깊이 변화가
큰 영역이 만들어지는 것을 막아 입도 기인 순환을 억제합니다."

**3.1 순환 병합(예은)과 다르다.** 여기는 그래프를 만들기 *전*, 분할 입도를
조정하는 단계다. 그래프 쪽이 병합 전·후 두 버전을 모두 받아야 Y2-7 의 N₀/C₀ 대
N₁/C₁ 을 채울 수 있으므로, 병합 전 라벨맵은 지우지 않는다.

깊이 범위 = p90 − p10. 깊이는 [0,1], 클수록 멂.

알고리즘
-------
"합친 뒤 깊이 범위가 가장 작은 인접 쌍" 부터 하나씩 합친다. 매번 합친 결과로
이웃을 다시 계산한다. 범위가 τ 를 넘는 쌍만 남으면 멈춘다. 백분위는 영역별
깊이 히스토그램을 더해 근사한다 — 합집합 화소를 매번 모으면 너무 느리다.
Y2-5 원인 분류(graph/cycle_stats.py)는 정확한 백분위를 쓰므로, 여기서 τ 이하로
합친 영역이 그쪽에서는 τ 를 살짝 넘게 잴 수 있다 (계산 방식은 일부러 맞추지 않았다).

인접한 두 연결 성분의 합집합은 연결이므로, "한 라벨 = 4-연결 단일 성분" 계약이
유지된다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from paper_theater.config import CFG
from paper_theater.pixel.segment import _adjacency_counts, check_contract

__all__ = ["MergeResult", "merge_regions", "sweep_tau"]


def _range_from_hist(h: np.ndarray, edges_mid: np.ndarray) -> float:
    """히스토그램에서 p90 − p10."""
    c = np.cumsum(h)
    tot = c[-1]
    if tot == 0:
        return 0.0
    p10 = edges_mid[np.searchsorted(c, 0.10 * tot)]
    p90 = edges_mid[min(np.searchsorted(c, 0.90 * tot), len(edges_mid) - 1)]
    return float(p90 - p10)


@dataclass
class MergeResult:
    tau: float
    labels: np.ndarray
    merged_from: dict[int, list[int]] = field(default_factory=dict)
    """새 id → 병합 전 id 목록. 병합이 없었던 영역도 [자기 자신] 으로 들어 있다."""
    n_before: int = 0
    n_after: int = 0
    n_merges: int = 0


def merge_regions(labels: np.ndarray, depth: np.ndarray, tau: float) -> MergeResult:
    """깊이 범위 기준 병합. ``labels`` 는 segment 계약을 지키는 라벨맵."""
    if labels.shape != depth.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    if not np.isfinite(tau):
        raise ValueError(f"tau 는 유한한 값이어야 한다 (nan/inf 불가): {tau}")
    check_contract(labels)
    bins = CFG.pixel.merge_hist_bins
    n = int(labels.max()) + 1

    q = np.clip((depth * bins).astype(np.int64), 0, bins - 1)
    hist = np.zeros((n, bins), np.int64)
    np.add.at(hist, (labels.ravel(), q.ravel()), 1)
    mid = (np.arange(bins) + 0.5) / bins

    # 현재 그룹: 병합 전 id → 대표 id
    parent = np.arange(n)
    alive = np.ones(n, bool)
    members = {i: [i] for i in range(n)}
    lo, hi, _ = _adjacency_counts(labels.astype(np.int64), n)
    nbr: dict[int, set[int]] = {i: set() for i in range(n)}
    for a, b in zip(lo.tolist(), hi.tolist(), strict=True):
        nbr[a].add(b)
        nbr[b].add(a)

    merges = 0
    while True:
        best, best_r = None, np.inf
        for a in np.flatnonzero(alive):
            for b in nbr[a]:
                if b <= a:
                    continue
                r = _range_from_hist(hist[a] + hist[b], mid)
                if r < best_r:
                    best, best_r = (a, b), r
        if best is None or best_r > tau:
            break
        a, b = best
        # b 를 a 에 합친다
        hist[a] += hist[b]
        members[a] += members.pop(b)
        alive[b] = False
        for c in nbr.pop(b):
            if c == a:
                continue
            nbr[c].discard(b)
            nbr[c].add(a)
            nbr[a].add(c)
        nbr[a].discard(b)
        merges += 1

    for rep, mem in members.items():
        parent[mem] = rep
    grouped = parent[labels]
    reps, new = np.unique(grouped, return_inverse=True)
    new = new.reshape(labels.shape).astype(np.int32)
    check_contract(new)
    merged_from = {i: sorted(members[int(r)]) for i, r in enumerate(reps)}
    return MergeResult(tau, new, merged_from, n, int(new.max()) + 1, merges)


def sweep_tau(labels: np.ndarray, depth: np.ndarray, taus=None) -> list[MergeResult]:
    """L2-4 — τ 여러 값으로 병합해 정점 수를 비교한다.

    순환 수 열은 여기서 채우지 않는다. 순환을 세는 코드는 예은 cycles.py 다.
    따로 구현하면 두 사람의 순환 정의가 갈린다 (작업 목록 L2-4).
    """
    taus = CFG.pixel.merge_tau_sweep if taus is None else taus
    return [merge_regions(labels, depth, t) for t in taus]

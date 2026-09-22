"""가림 관계 추출 — 인접 쌍 방향, 비인접 겹침 후보, 임시 신뢰도.

담당: 이윤교 · 작업 항목: L2-8 (G1 경로 최우선), L2-11, L2-10

입력
----
- ``labels``   int32 라벨맵 (segment / merge 결과)
- ``depth``    float32 [0,1], 클수록 멂 (depth.py)
- ``boundary`` 쌍별 경계 화소. **예은 Y1-12 의 출력**을 그대로 받는다.
               키 ``"{a}-{b}"`` (a < b), 값 int32 [N, 2] = (row, col)

출력 — 간선 하나당
-----------------
direction  +1 = a 가 b 를 가린다 (a 가 앞) · −1 = 반대 · 0 = 정하지 못함
kind       "adjacent" (L2-8) 또는 "nonadjacent" (L2-10)
confidence 0..1. L2-11 임시식. 측정할 수 없으면 None
features   depth_diff, boundary_len_px, depth_uncertainty(None), t_junction(None)

None 인 두 특징은 4주차 항목이다. 0.0 으로 채우지 않는다 — 0.0 은 "측정했고 0".

L2-8 방향 결정
-------------
공유 경계 화소에서 ±k px (체비셰프) 밴드를 잡고, 밴드 안의 a 화소와 b 화소 깊이
중앙값을 비교한다. 작은 쪽(가까운 쪽)이 앞이다. 차가 ``direction_min_depth_diff``
보다 작으면 0 이다. 밴드는 **화소 집합**이다 — 여러 경계 화소의 밴드가 겹쳐도 한
화소는 한 번만 센다.

L2-10 비인접 쌍
--------------
경계를 공유하지 않지만 시차로 겹칠 수 있는 쌍. 두 영역 사이 거리가
``T_mm·tanθ/s`` (θ=20° 에서 126 px) 이하이면 후보다. 방향은 대표 깊이
(중앙값) 비교. 상자 두께 상한을 쓴 **보수적** 상위집합이다.
G1 판정은 adjacent 기준이며, nonadjacent 를 넣은 값은 참고로 따로 보고한다.
"""

from __future__ import annotations

import numpy as np

from paper_theater.config import CFG
from paper_theater.pixel.segment import _adjacency_counts

__all__ = [
    "adjacent_edges",
    "boundary_lengths",
    "confidence",
    "direction_from_medians",
    "load_boundary",
    "nonadjacent_edges",
]


def load_boundary(path) -> dict[str, np.ndarray]:
    """예은 쪽 boundary.npz 를 읽고 계약을 검사한다."""
    z = np.load(path)
    out = {}
    for k in z.files:
        a, b = (int(x) for x in k.split("-"))
        if a >= b:
            raise ValueError(f"경계 키는 a < b 여야 한다: '{k}'")
        arr = z[k]
        if arr.dtype != np.int32:
            raise ValueError(f"'{k}' 의 dtype 이 int32 가 아니다: {arr.dtype}")
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"'{k}' 의 모양이 [N,2] 가 아니다: {arr.shape}")
        out[k] = arr.astype(np.int64)
    return out


def boundary_lengths(labels: np.ndarray) -> dict[str, int]:
    """쌍별 공유 경계 = 4-인접 화소 쌍의 개수.

    그래프 쪽이 같은 값을 넘겨주면 그걸 쓰고, 없을 때만 라벨맵에서 센다.
    정의가 같아야 한다 (tests/fixtures/README.md "두 숫자가 다르다").
    """
    n = int(labels.max()) + 1
    lo, hi, cnt = _adjacency_counts(labels.astype(np.int64), n)
    return {
        f"{a}-{b}": int(c) for a, b, c in zip(lo.tolist(), hi.tolist(), cnt.tolist(), strict=True)
    }


def direction_from_medians(ma: float, mb: float, delta: float | None = None) -> int:
    """a·b 의 깊이 중앙값 → +1 (a 가 앞) / −1 / 0. 깊이는 클수록 멂."""
    delta = CFG.pixel.direction_min_depth_diff if delta is None else delta
    if mb - ma > delta:
        return 1
    if ma - mb > delta:
        return -1
    return 0


def confidence(depth_diff: float, boundary_len_px: float, scale: float | None = None) -> float:
    """L2-11 임시식 c = x / (x + scale), x = |Δd| · L. 5-fold 학습 전까지만 쓴다.

    1 − exp(−x/scale) 는 쓰지 않는다. p001 에서 x 가 0.04~15 로 수백 배 퍼져 있어
    어떤 scale 을 골라도 위쪽 20% 가 0.99 이상으로 포화해 동률이 된다. x/(x+scale) 은
    x = scale 에서 0.5 이고 큰 쪽에서도 천천히 1 에 다가가 순서가 남는다.
    """
    scale = CFG.pixel.confidence_scale if scale is None else scale
    x = abs(depth_diff) * boundary_len_px
    return float(x / (x + scale))


def _band_medians(labels, depth, pts, a, b, k):
    h, w = labels.shape
    off = np.arange(-k, k + 1)
    dr, dc = np.meshgrid(off, off, indexing="ij")
    rr = (pts[:, 0:1] + dr.ravel()[None, :]).ravel()
    cc = (pts[:, 1:2] + dc.ravel()[None, :]).ravel()
    ok = (rr >= 0) & (rr < h) & (cc >= 0) & (cc < w)
    lin = np.unique(rr[ok] * w + cc[ok])
    lab = labels.ravel()[lin]
    dep = depth.ravel()[lin]
    da, db = dep[lab == a], dep[lab == b]
    if da.size == 0 or db.size == 0:
        return None, None, 0, 0
    return float(np.median(da)), float(np.median(db)), int(da.size), int(db.size)


def adjacent_edges(
    labels: np.ndarray,
    depth: np.ndarray,
    boundary: dict[str, np.ndarray],
    *,
    lengths: dict[str, int] | None = None,
    band: int | None = None,
) -> list[dict]:
    """L2-8 + L2-11. 인접 쌍마다 간선 하나."""
    if labels.shape != depth.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    band = CFG.pixel.boundary_band_px if band is None else band
    lengths = boundary_lengths(labels) if lengths is None else lengths
    edges = []
    for key in sorted(boundary, key=lambda s: tuple(int(x) for x in s.split("-"))):
        a, b = (int(x) for x in key.split("-"))
        ma, mb, na, nb = _band_medians(labels, depth, boundary[key], a, b, band)
        L = int(lengths.get(key, 0))
        if ma is None:
            # 밴드에 한쪽 화소가 없다 = 측정하지 못함. 0.0 은 "측정했고 0" 이라 쓰지 않는다
            edges.append(_edge(a, b, 0, "adjacent", None, None, None, L, None, na, nb))
            continue
        d = direction_from_medians(ma, mb)
        diff = abs(ma - mb)
        edges.append(_edge(a, b, d, "adjacent", ma, mb, diff, L, confidence(diff, L), na, nb))
    return edges


def nonadjacent_edges(
    labels: np.ndarray,
    depth: np.ndarray,
    adjacent_keys: set[str],
    *,
    radius_px: float | None = None,
) -> list[dict]:
    """L2-10. 비인접이면서 거리 ≤ radius 인 쌍. 방향은 대표 깊이 비교."""
    import cv2

    radius_px = CFG.nonadjacent_radius_px if radius_px is None else radius_px
    n = int(labels.max()) + 1
    flat = labels.ravel()
    med = np.array([float(np.median(depth.ravel()[flat == i])) for i in range(n)])
    dist = np.full((n, n), np.inf)
    for i in range(n):
        not_i = (labels != i).astype(np.uint8)
        d = cv2.distanceTransform(not_i, cv2.DIST_L2, cv2.DIST_MASK_PRECISE).ravel()
        row = np.full(n, np.inf)
        np.minimum.at(row, flat, d)
        dist[i] = row
    dist = np.minimum(dist, dist.T)
    edges = []
    for a in range(n):
        for b in range(a + 1, n):
            key = f"{a}-{b}"
            if key in adjacent_keys or dist[a, b] > radius_px:
                continue
            ma, mb = med[a], med[b]
            diff = abs(ma - mb)
            e = _edge(
                a, b, direction_from_medians(ma, mb), "nonadjacent", ma, mb, diff, 0, None, 0, 0
            )
            e["distance_px"] = round(float(dist[a, b]), 2)
            edges.append(e)
    return edges


def _edge(a, b, d, kind, ma, mb, diff, L, conf, na, nb) -> dict:
    return {
        "a": a,
        "b": b,
        "direction": d,
        "kind": kind,
        "confidence": None if conf is None else round(conf, 5),
        "band_median_a": None if ma is None else round(ma, 5),
        "band_median_b": None if mb is None else round(mb, 5),
        "band_px_a": na,
        "band_px_b": nb,
        "features": {
            "depth_diff": None if diff is None else round(float(diff), 5),
            "boundary_len_px": L,
            "depth_uncertainty": None,
            "t_junction": None,
        },
    }

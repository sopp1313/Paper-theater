"""이진 마스크 -> potrace 윤곽선 -> 다각형 -> SVG (J1-9, J5-1).

담당: 정아람

potrace 백엔드: potracer 0.0.4 (순수 파이썬, ``import potrace``). 0-11e = J1-9 에서 확정
(``CFG.models.potrace_backend``). 근거는 docs/constants.md.

좌표
----
potrace 좌표는 화소 격자의 꼭짓점이다. 화소 (r, c) 는 x ∈ [c, c+1], y ∈ [r, r+1] 를 덮고
y 는 아래로 자란다 (사진 좌표와 같다). mm 로는 ``× s`` 만 하면 된다.

곡선을 다각형으로
-----------------
potrace 는 직선과 3차 베지어 곡선을 낸다. 면적 검증 (래스터화), 커프 오프셋, J5-2 의 탭
합치기 (shapely 합집합) 가 모두 다각형에서 일어나므로 **한 번 평탄화한 다각형을 정본**으로
두고 SVG 도 그것으로 쓴다. 평탄화 허용 오차 (``CFG.drawing.flatten_tol_px``, 0.1 px ≈ 0.014 mm)
는 칼날 폭보다 훨씬 작다.

potrace 는 바깥 윤곽과 구멍을 구분 없이 고리 목록으로 낸다. 고리들을 배타적 합 (XOR) 으로
합치면 짝홀 규칙과 같은 도형이 된다 — 구멍 안의 섬도 맞게 나온다.

turdsize 는 폭 검사가 아니다
-----------------------------
turdsize 는 **넓이**가 그 이하인 고리 (조각이나 구멍) 를 버린다. 기본값은 지름 w_min 원판의
넓이 (``CFG.potrace_turdsize``) 라 w_min 원판도 못 들어가는 작은 조각 · 구멍만 지운다. 폭 1 px ·
길이 100 px 막대처럼 **가늘고 긴** 조각은 넓이가 커서 그대로 남는다. 최소 폭 검사는
``geometry/width.py`` (J3-12, SVG 에 대해서는 J5-3) 가 전담한다.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from functools import reduce

import numpy as np

__all__ = [
    "curve_to_ring",
    "mask_to_geometry",
    "mask_to_svg",
    "paths_to_geometry",
    "rasterize",
    "svg_path_data",
    "trace_paths",
    "turdsize_for_width",
]


def turdsize_for_width(w_min_px: float) -> int:
    """지름 ``w_min_px`` 원판의 넓이 [px²] (내림). potrace 가 이 넓이 이하 고리를 버린다."""
    if not w_min_px > 0:
        raise ValueError(f"w_min_px 는 0 보다 커야 한다: {w_min_px}")
    return math.floor(math.pi * (w_min_px / 2) ** 2)


def trace_paths(mask: np.ndarray, turdsize: int = 2, alphamax: float = 1.0):
    """이진 마스크(H×W, bool)의 윤곽선 목록(potrace PathList)을 돌려준다.

    ``alphamax`` 는 모서리 판정 문턱이다. 0 이면 모든 꼭짓점이 모서리 (다각형), 클수록 곡선이
    매끄럽다 (potrace 기본 1.0, 4/3 이상이면 모서리가 없다).
    """
    import potrace

    # potracer 의 Bitmap 은 입력을 내부에서 반전한다(True = 배경). 전경을 추적하려면 미리 뒤집는다.
    return potrace.Bitmap(~mask.astype(bool)).trace(turdsize=turdsize, alphamax=alphamax)


def _bezier_points(p0, p1, p2, p3, tol: float) -> np.ndarray:
    """3차 베지어 곡선을 현과의 거리가 ``tol`` 이하가 되게 등간격으로 나눈 점 (p0 제외, p3 포함).

    n 등분 꺾은선의 오차 ≤ max|B''| / (8 n²), max|B''| ≤ 6 M,
    M = max(|p0 − 2p1 + p2|, |p1 − 2p2 + p3|). 그래서 n = ceil(sqrt(3M / (4 tol))).
    """
    p0, p1, p2, p3 = (np.asarray(p, dtype=np.float64) for p in (p0, p1, p2, p3))
    m = max(np.hypot(*(p0 - 2 * p1 + p2)), np.hypot(*(p1 - 2 * p2 + p3)))
    n = max(1, math.ceil(math.sqrt(3 * m / (4 * tol))))
    t = np.arange(1, n + 1, dtype=np.float64)[:, None] / n
    u = 1 - t
    return u**3 * p0 + 3 * u**2 * t * p1 + 3 * u * t**2 * p2 + t**3 * p3


def curve_to_ring(curve, tol: float) -> np.ndarray:
    """potrace 곡선 하나를 닫힌 꺾은선 (N×2, px, 끝점 반복 없음) 으로 평탄화한다."""
    if not tol > 0:
        raise ValueError(f"tol 은 0 보다 커야 한다: {tol}")
    start = curve.start_point
    prev = (start.x, start.y)
    pts: list[np.ndarray] = []
    for seg in curve.segments:
        end = (seg.end_point.x, seg.end_point.y)
        if seg.is_corner:
            pts.append(np.array([[seg.c.x, seg.c.y], end], dtype=np.float64))
        else:
            c1, c2 = (seg.c1.x, seg.c1.y), (seg.c2.x, seg.c2.y)
            pts.append(_bezier_points(prev, c1, c2, end, tol))
        prev = end
    ring = np.concatenate(pts)
    return ring[:-1] if np.allclose(ring[-1], ring[0]) else ring


def _polygonal(geom):
    """make_valid 결과에서 넓이 있는 부분만 남긴다 (선 · 점은 버린다)."""
    import shapely

    parts = [
        g
        for g in shapely.get_parts(geom)
        if g.geom_type in ("Polygon", "MultiPolygon") and not g.is_empty
    ]
    return shapely.union_all(parts) if parts else shapely.Polygon()


def paths_to_geometry(paths: Iterable, tol: float):
    """potrace 윤곽선 → shapely (Multi)Polygon [px]. 고리들을 배타적 합으로 합쳐 짝홀 규칙과 같게 만든다."""
    import shapely

    rings = [curve_to_ring(c, tol) for c in paths]
    polys = [
        _polygonal(shapely.make_valid(shapely.Polygon(r))) for r in rings if len(r) >= 3
    ]
    polys = [p for p in polys if not p.is_empty]
    if not polys:
        return shapely.MultiPolygon()
    # shapely.symmetric_difference_all 은 셋 이상에서 틀린 값을 낸다 (shapely#2027). 둘씩 차례로 한다
    return shapely.normalize(reduce(shapely.symmetric_difference, polys))


def mask_to_geometry(
    mask: np.ndarray,
    *,
    turdsize: int | None = None,
    alphamax: float | None = None,
    tol: float | None = None,
):
    """마스크 → potrace → 평탄화한 shapely 도형 [px].

    인자를 안 주면 config 값이다: ``CFG.potrace_turdsize`` · ``CFG.drawing.potrace_alphamax`` ·
    ``CFG.drawing.flatten_tol_px``.
    """
    from paper_theater.config import CFG

    turdsize = CFG.potrace_turdsize if turdsize is None else turdsize
    alphamax = CFG.drawing.potrace_alphamax if alphamax is None else alphamax
    tol = CFG.drawing.flatten_tol_px if tol is None else tol
    return paths_to_geometry(trace_paths(mask, turdsize, alphamax), tol)


def rasterize(geom, shape: tuple[int, int]) -> np.ndarray:
    """도형 [px] 을 래스터화한다. 화소 중심 (c + 0.5, r + 0.5) 이 도형 안이면 True (H×W bool)."""
    import shapely

    h, w = shape
    out = np.zeros((h, w), dtype=bool)
    if geom.is_empty:
        return out
    x0, y0, x1, y1 = geom.bounds
    c0, r0 = max(math.floor(x0), 0), max(math.floor(y0), 0)
    c1, r1 = min(math.ceil(x1), w), min(math.ceil(y1), h)
    if c0 >= c1 or r0 >= r1:
        return out
    yy, xx = np.mgrid[r0:r1, c0:c1]
    shapely.prepare(geom)
    out[r0:r1, c0:c1] = shapely.contains_xy(geom, xx + 0.5, yy + 0.5)
    return out


def _rings(geom) -> Iterable[np.ndarray]:
    import shapely

    for poly in shapely.get_parts(geom):
        if poly.is_empty:
            continue
        yield np.asarray(poly.exterior.coords)
        for hole in poly.interiors:
            yield np.asarray(hole.coords)


def svg_path_data(geom, scale: float = 1.0, digits: int = 3) -> str:
    """도형의 모든 고리를 SVG path ``d`` 로 (``× scale``). 구멍은 짝홀 규칙으로 뚫린다."""
    parts = []
    for ring in _rings(geom):
        xy = ring[:-1] * scale  # shapely 고리는 끝점을 반복한다
        coords = " ".join(f"{x:.{digits}f},{y:.{digits}f}" for x, y in xy)
        parts.append(f"M{coords}Z")
    return "".join(parts)


def mask_to_svg(mask: np.ndarray) -> str:
    """마스크 하나를 px 단위 SVG 로 (툴체인 확인용). 시트 도면은 ``geometry/drawing.py``."""
    h, w = mask.shape
    d = svg_path_data(mask_to_geometry(mask))
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}">'
        f'<path d="{d}" fill="none" stroke="black" stroke-width="1" fill-rule="evenodd"/>'
        "</svg>"
    )

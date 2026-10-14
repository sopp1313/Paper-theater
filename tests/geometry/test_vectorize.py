"""J5-1: 마스크 → potrace → 다각형 → 래스터화가 원래 마스크와 맞는지."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from paper_theater.config import CFG
from paper_theater.geometry.vectorize import (
    mask_to_geometry,
    rasterize,
    svg_path_data,
    turdsize_for_width,
)

pytest.importorskip("potrace")
shapely = pytest.importorskip("shapely")

H = W = 200
YY, XX = np.mgrid[:H, :W]
D = np.hypot(YY - 100, XX - 100)


def iou(a, b):
    return np.count_nonzero(a & b) / np.count_nonzero(a | b)


def near_boundary(mask, px=1):
    """마스크 경계에서 ``px`` 화소 이내 (안팎 모두)."""
    edge = mask ^ ndimage.binary_erosion(mask, border_value=0)
    edge |= ~mask & ndimage.binary_dilation(mask)
    return ndimage.binary_dilation(edge, iterations=px)


CASES = {
    "circle": D <= 60,
    "bar_w7": (abs(YY - 100) < 3.5) & (XX > 20) & (XX < 180),
    "ring_with_island": ((D <= 80) & (D >= 40)) | (D <= 20),
    "rect": (YY >= 30) & (YY < 170) & (XX >= 50) & (XX < 150),
}


@pytest.mark.parametrize("name", CASES)
def test_raster_matches_mask(name):
    """다시 래스터화하면 IoU ≥ 0.98 이고, 어긋난 화소는 모두 경계 1 px 안이다."""
    mask = CASES[name]
    geom = mask_to_geometry(mask)
    back = rasterize(geom, mask.shape)
    assert iou(back, mask) >= 0.98
    assert not ((back ^ mask) & ~near_boundary(mask)).any()
    assert geom.area == pytest.approx(mask.sum(), rel=0.01)


def test_rect_is_exact():
    mask = CASES["rect"]
    geom = mask_to_geometry(mask)
    assert geom.area == mask.sum()
    assert (rasterize(geom, mask.shape) == mask).all()


def test_coordinates_follow_pixel_grid():
    """화소 (r, c) 는 x ∈ [c, c+1], y ∈ [r, r+1]. 행 2..5 · 열 3..9 직사각형 → (3, 2, 10, 6)."""
    mask = np.zeros((20, 30), bool)
    mask[2:6, 3:10] = True
    geom = mask_to_geometry(mask, turdsize=0)
    assert geom.bounds == pytest.approx((3, 2, 10, 6))


def test_hole_and_island_follow_even_odd():
    """고리 안 구멍은 비고, 구멍 안 섬은 찬다."""
    geom = mask_to_geometry(CASES["ring_with_island"])
    assert len(shapely.get_parts(geom)) == 2
    assert shapely.contains_xy(geom, 100.5, 100.5)  # 섬
    assert not shapely.contains_xy(geom, 130.5, 100.5)  # 구멍 (반지름 30)
    assert shapely.contains_xy(geom, 160.5, 100.5)  # 고리 (반지름 60)


def test_turdsize_removes_specks_but_not_thin_bars():
    """turdsize 는 넓이 기준이다: w_min 원판보다 작은 점은 지우고, 폭 3 px 긴 막대는 남긴다."""
    assert CFG.potrace_turdsize == turdsize_for_width(CFG.w_min_px)
    mask = np.zeros((100, 200), bool)
    mask[10:15, 10:15] = True  # 25 px² < 37
    mask[50:53, 20:180] = True  # 폭 3 px (< w_min 6.92 px), 넓이 480 px²
    geom = mask_to_geometry(mask)
    assert len(shapely.get_parts(geom)) == 1
    assert geom.bounds[1] == pytest.approx(50, abs=0.5)


def test_svg_path_closes_every_ring():
    d = svg_path_data(mask_to_geometry(CASES["ring_with_island"]), scale=0.5)
    subpaths = [p for p in d.split("M") if p]
    assert len(subpaths) == 3  # 고리 바깥 · 고리 안 · 섬
    assert all(p.endswith("Z") for p in subpaths)


def test_empty_mask():
    geom = mask_to_geometry(np.zeros((10, 10), bool))
    assert geom.is_empty
    assert not rasterize(geom, (10, 10)).any()
    assert svg_path_data(geom) == ""

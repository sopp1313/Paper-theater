from __future__ import annotations

import math
from itertools import pairwise

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from paper_theater.measure.aruco import detect_corners, rectify
from paper_theater.measure.band_edge import draw_check, measure_band
from paper_theater.measure.geom_specimen import (
    GeomLayout,
    geom_plan,
    plan_filename,
    render_back,
    render_front,
    save_print,
)

PPM = 10.0
LAYOUT = GeomLayout()


def synth_photo(
    band_mm: float,
    *,
    seed: int = 0,
    tilt: float = 0.08,
    blur: float = 1.0,
    noise: float = 4.0,
):
    """뒤 시트를 그리고 창 (왼쪽으로 band_mm 밀린) 밖을 흰 앞 시트로 덮은 뒤 원근 왜곡 · 흐림 · 잡음."""
    back = render_back(LAYOUT, PPM).astype(np.float32)
    h, w = back.shape
    X, Y = np.meshgrid((np.arange(w) + 0.5) / PPM, (np.arange(h) + 0.5) / PPM)
    wx, wy = LAYOUT.window_x_mm, LAYOUT.window_y_mm
    ww, wh = LAYOUT.window_size_mm
    visible = (X >= wx - band_mm) & (X < wx + ww - band_mm) & (Y >= wy) & (Y < wy + wh)
    scene = np.where(visible, back, 240.0)

    rng = np.random.default_rng(seed)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    jitter = rng.uniform(-1, 1, (4, 2)) * tilt * np.float32([w, h])
    dst = src + jitter.astype(np.float32) + np.float32([w * 0.15, h * 0.15])
    M = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(
        scene, M, (int(w * 1.3), int(h * 1.3)), borderValue=200.0
    )
    photo = cv2.GaussianBlur(photo, (0, 0), blur)
    photo = photo + rng.normal(0, noise, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8)


def measure(photo):
    rect = rectify(photo, LAYOUT.back_markers(), LAYOUT.paper_mm, PPM)
    return rect, measure_band(rect, LAYOUT)


@pytest.mark.parametrize("g,theta", [(2, 10), (6, 20), (12, 30), (8, 10)])
def test_band_measured_within_tolerance(g, theta):
    truth = g * math.tan(math.radians(theta))
    rect, m = measure(synth_photo(truth, seed=g))
    assert m.status == "ok"
    assert rect.reproj_mm < 0.3
    assert abs(m.measured_mm - truth) <= 0.2, (m.measured_mm, truth)


def test_zero_and_negative_offset():
    _, m0 = measure(synth_photo(0.0, seed=1))
    assert abs(m0.measured_mm) <= 0.2
    # 정렬이 어긋나 앞 시트가 기준선 오른쪽을 1 mm 덮으면 음수
    _, mn = measure(synth_photo(-1.0, seed=2))
    assert abs(mn.measured_mm + 1.0) <= 0.2


def test_check_image_and_missing_markers():
    rect, m = measure(synth_photo(3.0))
    img = draw_check(rect, m, LAYOUT)
    assert img.ndim == 3 and img.shape[2] == 3
    blank = np.full((800, 600), 255, np.uint8)
    assert detect_corners(blank) == {}
    with pytest.raises(ValueError, match="마커"):
        rectify(blank, LAYOUT.back_markers(), LAYOUT.paper_mm, PPM)


def test_markers_stay_visible_at_max_exposure():
    """마커가 θ = 30°, g = 12 mm 노출에서도 창 안에 남는다."""
    worst = 12 * math.tan(math.radians(30))
    wx = LAYOUT.window_x_mm
    ww = LAYOUT.window_size_mm[0]
    for mk in LAYOUT.back_markers().values():
        # 창이 왼쪽으로 worst 만큼 밀려 보일 때 오른쪽 마커가 안 잘린다
        assert mk.x_mm + mk.size_mm <= wx + ww - worst
    assert LAYOUT.hatch_width_mm > worst
    assert -LAYOUT.measure_band_mm[0] - 3.0 > worst  # 왼쪽 끝 3 mm 는 늘 앞 시트


def test_plan_complete_and_reproducible():
    rows = geom_plan()
    assert len(rows) == 72
    combos = {(r.g_mm, r.theta_deg, r.rep) for r in rows}
    assert len(combos) == 72
    assert [r.filename for r in rows] == [r.filename for r in geom_plan()]
    assert [r.filename for r in rows] != [r.filename for r in geom_plan(seed=1)]
    # (회차, θ) 블록 12개 = 카메라 배치 12번, 블록 안은 같은 θ · 회차에 g 6개
    assert [r.placement for r in rows] == sorted(r.placement for r in rows)
    assert {r.placement for r in rows} == set(range(1, 13))
    for p in range(1, 13):
        block = [r for r in rows if r.placement == p]
        assert len({(r.theta_deg, r.rep) for r in block}) == 1
        assert sorted(r.g_mm for r in block) == [2, 4, 6, 8, 10, 12]
    assert sum(a.rep != b.rep for a, b in pairwise(rows)) == 2
    assert plan_filename(6, 20, 2) == "geom_g06_t20_r2.jpg"
    r = next(r for r in rows if r.g_mm == 12 and r.theta_deg == 30)
    assert r.predicted_band_mm == pytest.approx(
        12 * math.tan(math.radians(30)), abs=1e-4
    )


def test_print_files_have_actual_size(tmp_path):
    from PIL import Image

    ppm = 300 / 25.4
    files = save_print(render_front(LAYOUT, ppm), tmp_path / "geom_front", ppm)
    files += save_print(render_back(LAYOUT, ppm), tmp_path / "geom_back", ppm)
    assert all(f.exists() for f in files)
    png = Image.open(tmp_path / "geom_back.png")
    dpi = png.info["dpi"][0]
    assert png.size[0] / dpi * 25.4 == pytest.approx(LAYOUT.paper_mm[0], abs=0.5)

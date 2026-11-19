from __future__ import annotations

import math

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from paper_theater.config import CFG
from paper_theater.measure.aruco import rectify
from paper_theater.measure.parallax import (
    Canvas,
    compare_bands,
    detect_band,
    measure_prints,
    predict_view,
    sheet_materials,
    slot_z,
)

S = CFG.s_mm_per_px
UP = 3


def toy():
    """배경 (시트 2) 안에 큰 네모 (시트 1), 그 안에 작은 네모 (시트 0)."""
    labels = np.zeros((420, 560), np.int32)
    labels[90:330, 120:440] = 1
    labels[160:260, 220:340] = 2
    sheet = {0: 2, 1: 1, 2: 0}
    z = {0: 0.0, 1: 6.0, 2: 12.0}
    return labels, sheet, z


def render_photo(mat, prints, z, theta, distance=400.0, *, seed=0):
    """시트 그림을 시차대로 맨 앞 평면에 겹친 뒤 원근 왜곡 · 흐림 · 잡음 (predict_view 와 같은 기하)."""
    view = predict_view(mat, z, theta, distance, up=UP)
    c = mat.canvas
    H, W = view.sheet.shape
    s = c.mm_per_px / UP
    Xf, Yf = np.meshgrid((np.arange(W) + 0.5) * s, (np.arange(H) + 0.5) * s)
    th = math.radians(theta)
    cx = c.size_mm[0] / 2 + distance * math.sin(th)
    cy = c.size_mm[1] / 2
    out = np.full((H, W), 200.0, np.float32)
    for k, img in prints.items():
        zk = z[k] - min(z.values())
        t = zk / (zk + distance * math.cos(th))
        ci = np.clip(np.floor((Xf - t * cx) / (1 - t) / s).astype(int), 0, W - 1)
        ri = np.clip(np.floor((Yf - t * cy) / (1 - t) / s).astype(int), 0, H - 1)
        sel = view.sheet == k
        out[sel] = img[ri[sel], ci[sel]]
    rng = np.random.default_rng(seed)
    src = np.float32([[0, 0], [W, 0], [W, H], [0, H]])
    dst = (
        src + rng.uniform(-1, 1, (4, 2)).astype(np.float32) * np.float32([W, H]) * 0.06
    )
    dst += np.float32([W * 0.1, H * 0.1])
    M = cv2.getPerspectiveTransform(src, dst)
    photo = cv2.warpPerspective(out, M, (int(W * 1.2), int(H * 1.2)), borderValue=40.0)
    photo = cv2.GaussianBlur(photo, (0, 0), 0.8) + rng.normal(0, 3, photo.shape)
    return np.clip(photo, 0, 255).astype(np.uint8)


def test_slot_z_rounds_and_keeps_order():
    got = slot_z({0: 0.0, 1: 3.4, 2: 3.9, 3: 9.1})
    assert got == {0: (0, 0.0), 1: (2, 4.0), 2: (3, 6.0), 3: (5, 10.0)}


def test_materials_and_prints():
    labels, sheet, z = toy()
    canvas = Canvas.for_labels(labels.shape, S)
    mat = sheet_materials(labels, sheet, z, canvas)
    assert mat.sheets == [0, 1, 2]
    assert not mat.band[0].any()  # 맨 앞 시트에는 띠가 없다
    assert mat.band[1].any() and mat.band[2].any()
    assert set(mat.pair_band) == {(2, 1), (1, 0)}
    prints = measure_prints(mat, up=UP)
    assert prints[0].shape == (canvas.size_px[0] * UP, canvas.size_px[1] * UP)


def test_supports_hold_floating_piece():
    """떠 있는 조각 (시트 1 의 작은 네모가 다른 시트 영역에 둘러싸임) 에 지지대가 붙고, 옅게 인쇄된다."""
    labels, sheet, z = toy()
    canvas = Canvas.for_labels(labels.shape, S)
    mat = sheet_materials(labels, sheet, z, canvas)
    assert mat.support[0].any()  # 맨 앞 시트 (작은 네모) 는 프레임에 닿지 않는다
    for k in mat.sheets:
        assert not (mat.support[k] & (mat.region[k] | mat.band[k])).any()
        assert (mat.material(k) >= mat.support[k]).all()
    prints = measure_prints(mat, up=UP)
    sup = np.repeat(np.repeat(mat.support[0], UP, 0), UP, 1)
    assert (prints[0][sup] >= 240).all()  # 띠 검출 문턱보다 훨씬 밝다
    none = sheet_materials(labels, sheet, z, canvas, support_px=0)
    assert not any(v.any() for v in none.support.values())


def test_predict_view_shifts_back_sheets():
    labels, sheet, z = toy()
    mat = sheet_materials(labels, sheet, z, Canvas.for_labels(labels.shape, S))
    front_on = predict_view(mat, z, 0.0)
    assert not front_on.band.any()  # 정면에서는 띠가 안 보인다
    side = predict_view(mat, z, 20.0, distance_mm=1e6)
    assert side.band.any()
    # 카메라가 오른쪽이면 띠는 앞 물체의 오른쪽 가장자리 밖에 보인다.
    # 먼 거리에서 시트 1 띠 폭 ≈ (6 mm)·tan20° (작은 네모 오른쪽 가장자리, 가운데 행)
    m = mat.canvas.margin_px
    row = side.band[m + 210]
    right_edge = m + 340
    assert not row[m + 200 : m + 225].any()  # 왼쪽 가장자리에는 없다
    width_px = row[right_edge - 5 : right_edge + 60].sum()
    assert width_px * S == pytest.approx(6 * math.tan(math.radians(20)), abs=2 * S)


@pytest.mark.parametrize("theta", [10.0, 20.0])
def test_synthetic_photo_matches_prediction(theta):
    labels, sheet, z = toy()
    canvas = Canvas.for_labels(labels.shape, S)
    mat = sheet_materials(labels, sheet, z, canvas)
    prints = measure_prints(mat, up=UP)
    photo = render_photo(mat, prints, z, theta)

    ppm = UP / S
    rect = rectify(photo, canvas.markers(), canvas.size_mm, ppm)
    band = detect_band(rect.image, ppm)
    H, W = canvas.size_px
    band = band[: H * UP, : W * UP].reshape(H, UP, W, UP).mean(axis=(1, 3)) > 0.5

    view = predict_view(mat, z, theta)
    cmp = compare_bands(view, band, mat)
    assert cmp.iou > 0.7, cmp.to_doc()
    for p in cmp.pairs:
        assert abs(p["error_mm"]) < 0.3, p

"""채움 신뢰도 (L4-3). 시그니처 · 보장 · 오류 조건은 C-2 때 정한 것을 그대로 지킨다."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.pixel.inpaint import (
    compute_boundary_distance,
    compute_region_texture,
    fill_confidence,
    resolve_tau_c_px,
)

H, W = 12, 16


def _two_regions():
    """왼쪽 0, 오른쪽 1. 경계는 열 7 과 8 사이."""
    labels = np.zeros((H, W), np.int32)
    labels[:, 8:] = 1
    return labels


def _flat():
    """질감이 없는 회색 사진."""
    return np.full((H, W, 3), 128, np.uint8)


def test_fill_confidence_contract():
    """출력 계약: 모양, 자료형, 값 범위를 지키고 입력을 바꾸지 않는다."""
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    labels = _two_regions()
    image_before, labels_before = image.copy(), labels.copy()
    c = fill_confidence(image, labels)
    assert c.shape == (H, W)
    assert c.dtype == np.float32
    assert np.isfinite(c).all()  # 사진이 작아 전 화소가 띠 안이다
    assert c.min() >= 0.0 and c.max() <= 1.0
    assert np.array_equal(image, image_before)
    assert np.array_equal(labels, labels_before)


def test_fill_confidence_decays_with_boundary_distance():
    """경계에서 멀어질수록 exp(-d/τ) 로 줄어든다."""
    # 질감이 없으면 H = 0 이라 c = exp(-d/τ) 만 남는다
    c = fill_confidence(_flat(), _two_regions(), tau_c_px=4.0)
    row = c[H // 2]
    assert row[7] == pytest.approx(1.0) and row[8] == pytest.approx(1.0)  # 경계 화소
    assert row[5] == pytest.approx(np.exp(-2 / 4.0), rel=1e-5)
    assert (np.diff(row[:8]) > 0).all()  # 경계로 갈수록 커진다
    assert (np.diff(row[8:]) < 0).all()


def test_fill_confidence_smaller_tau_decays_faster():
    """τ 가 작을수록 빨리 줄어든다."""
    labels = _two_regions()
    slow = fill_confidence(_flat(), labels, tau_c_px=8.0)
    fast = fill_confidence(_flat(), labels, tau_c_px=2.0)
    assert fast[H // 2, 3] < slow[H // 2, 3]


def test_fill_confidence_uses_texture_of_the_region_across():
    """경계 건너편 영역의 질감이 복잡하면 신뢰도가 낮다."""
    # 오른쪽만 무늬가 있다. 왼쪽 화소에 채워지는 것은 오른쪽 그림이라 왼쪽이 덜 믿을 만하다
    image = _flat()
    image[:, 8:] = np.random.default_rng(1).integers(0, 256, (H, W - 8, 1), dtype=np.uint8)
    c = fill_confidence(image, _two_regions(), tau_c_px=4.0)
    assert c[H // 2, 7] < c[H // 2, 8]
    texture = compute_region_texture(image, _two_regions())
    assert texture[1] > texture[0]
    assert all(0.0 <= v <= 1.0 for v in texture.values())


def test_fill_confidence_single_region_is_all_nan():
    """영역이 하나뿐이면 전 화소 NaN 이다."""
    c = fill_confidence(_flat(), np.zeros((H, W), np.int32))
    assert np.isnan(c).all()  # 경계가 없으면 채울 곳도 없다


def test_fill_confidence_outside_band_is_nan():
    """경계에서 띠 폭보다 먼 화소는 NaN, 띠 안은 [0, 1] 이다."""
    c = fill_confidence(_flat(), _two_regions(), tau_c_px=4.0, band_px=2.0)
    row = c[H // 2]
    assert np.isfinite(row[5:11]).all()  # 경계 화소(7, 8)와 거리 2 이내
    assert np.isnan(row[:5]).all() and np.isnan(row[11:]).all()
    inside = c[np.isfinite(c)]
    assert inside.min() >= 0.0 and inside.max() <= 1.0


def test_fill_confidence_default_band_is_max_exposure_band():
    """띠 폭을 안 주면 config 의 최대 띠 폭을 쓴다."""
    width = int(CFG.max_exposure_band_px) + 40
    labels = np.zeros((4, width), np.int32)
    labels[:, :1] = 1  # 경계는 열 0 과 1 사이
    c = fill_confidence(np.full((4, width, 3), 128, np.uint8), labels)
    last_inside = 1 + int(CFG.max_exposure_band_px)  # 열 1 이 거리 0
    assert np.isfinite(c[0, last_inside]) and np.isnan(c[0, last_inside + 1])


def test_boundary_distance_and_across_id():
    """경계까지 거리와 건너편 영역 id 를 맞게 돌려준다."""
    labels = _two_regions()
    dist, other = compute_boundary_distance(labels)
    assert dist[0, 7] == 0 and dist[0, 8] == 0
    assert dist[0, 4] == pytest.approx(3.0)
    assert (other[:, :8] == 1).all() and (other[:, 8:] == 0).all()


def test_boundary_distance_handles_noncontiguous_ids():
    """영역 id 가 연속이 아니어도 동작한다."""
    labels = _two_regions() * 40 + 7  # id 7 과 47
    c = fill_confidence(_flat(), labels, tau_c_px=4.0)
    assert c[H // 2, 7] == pytest.approx(1.0)


def test_resolve_tau_c_prefers_argument_then_config():
    """τ_c 는 인자를 주면 그 값, 안 주면 config 의 mm 값을 px 로 바꾼 값이다."""
    assert resolve_tau_c_px(5.0) == 5.0
    expected_px = CFG.output.mm_to_px(CFG.placement.fill_confidence_tau_c_mm)
    assert resolve_tau_c_px() == pytest.approx(expected_px)


def test_fill_confidence_accepts_float_image():
    """실수 사진도 받고, 값 범위만 다르면 결과가 같다."""
    # uint8 이 아니어도 받고, 값 범위만 다른 같은 사진이면 결과가 같다
    image = np.random.default_rng(2).integers(0, 256, (H, W, 3), dtype=np.uint8)
    labels = _two_regions()
    c_uint8 = fill_confidence(image, labels, tau_c_px=4.0)
    c_float = fill_confidence(image.astype(np.float32) / 255.0, labels, tau_c_px=4.0)
    assert c_float.shape == (H, W) and c_float.dtype == np.float32
    assert np.allclose(c_uint8, c_float, atol=1e-4)


def test_fill_confidence_rejects_bad_input():
    """모양이나 자료형이 맞지 않으면 ValueError 를 낸다."""
    image = np.zeros((H, W, 3), np.uint8)
    labels = np.zeros((H, W), np.int32)
    with pytest.raises(ValueError):
        fill_confidence(image[:, :, 0], labels)  # H×W×3 이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image, labels[:-1])  # 크기가 다르다
    with pytest.raises(ValueError):
        fill_confidence(image, labels.astype(np.float32))  # 정수 라벨맵이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image.astype(str), labels)  # 숫자형 사진이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image.astype(bool), labels)  # bool 도 받지 않는다
    with pytest.raises(ValueError):
        fill_confidence(image, labels, tau_c_px=0.0)  # τ_c 는 양수
    with pytest.raises(ValueError):
        fill_confidence(image, labels, band_px=-1.0)  # 띠 폭은 음수일 수 없다

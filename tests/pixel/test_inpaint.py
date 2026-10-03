"""채움 신뢰도 (L4-3). 시그니처 · 보장 · 오류 조건은 C-2 때 정한 것을 그대로 지킨다."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.config import CFG, is_tbd
from paper_theater.pixel.inpaint import (
    boundary_distance,
    fill_confidence,
    region_texture,
    resolve_tau_c_px,
)

H, W = 12, 16


def _two_regions():
    """왼쪽 0, 오른쪽 1. 경계는 열 7 과 8 사이."""
    labels = np.zeros((H, W), np.int32)
    labels[:, 8:] = 1
    return labels


def _flat():
    return np.full((H, W, 3), 128, np.uint8)


def test_fill_confidence_contract():
    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (H, W, 3), dtype=np.uint8)
    labels = _two_regions()
    image_before, labels_before = image.copy(), labels.copy()
    c = fill_confidence(image, labels)
    assert c.shape == (H, W)
    assert c.dtype == np.float32
    assert np.isfinite(c).all()
    assert c.min() >= 0.0 and c.max() <= 1.0
    assert np.array_equal(image, image_before)
    assert np.array_equal(labels, labels_before)


def test_fill_confidence_decays_with_boundary_distance():
    # 질감이 없으면 H = 0 이라 c = exp(-d/τ) 만 남는다
    c = fill_confidence(_flat(), _two_regions(), tau_c_px=4.0)
    row = c[H // 2]
    assert row[7] == pytest.approx(1.0) and row[8] == pytest.approx(1.0)  # 경계 화소
    assert row[5] == pytest.approx(np.exp(-2 / 4.0), rel=1e-5)
    assert (np.diff(row[:8]) > 0).all()  # 경계로 갈수록 커진다
    assert (np.diff(row[8:]) < 0).all()


def test_fill_confidence_smaller_tau_decays_faster():
    labels = _two_regions()
    slow = fill_confidence(_flat(), labels, tau_c_px=8.0)
    fast = fill_confidence(_flat(), labels, tau_c_px=2.0)
    assert fast[H // 2, 3] < slow[H // 2, 3]


def test_fill_confidence_uses_texture_of_the_region_across():
    # 오른쪽만 무늬가 있다. 왼쪽 화소에 채워지는 것은 오른쪽 그림이라 왼쪽이 덜 믿을 만하다
    image = _flat()
    image[:, 8:] = np.random.default_rng(1).integers(0, 256, (H, W - 8, 1), dtype=np.uint8)
    c = fill_confidence(image, _two_regions(), tau_c_px=4.0)
    assert c[H // 2, 7] < c[H // 2, 8]
    texture = region_texture(image, _two_regions())
    assert texture[1] > texture[0]
    assert all(0.0 <= v <= 1.0 for v in texture.values())


def test_fill_confidence_single_region_is_all_zero():
    c = fill_confidence(_flat(), np.zeros((H, W), np.int32))
    assert (c == 0.0).all()  # 경계가 없으면 채울 곳도 없다


def test_boundary_distance_and_across_id():
    labels = _two_regions()
    dist, other = boundary_distance(labels)
    assert dist[0, 7] == 0 and dist[0, 8] == 0
    assert dist[0, 4] == pytest.approx(3.0)
    assert (other[:, :8] == 1).all() and (other[:, 8:] == 0).all()


def test_boundary_distance_handles_noncontiguous_ids():
    labels = _two_regions() * 40 + 7  # id 7 과 47
    c = fill_confidence(_flat(), labels, tau_c_px=4.0)
    assert c[H // 2, 7] == pytest.approx(1.0)


def test_resolve_tau_c_prefers_argument_then_config_then_fallback():
    assert resolve_tau_c_px(5.0) == (5.0, False)
    tau, provisional = resolve_tau_c_px()
    if is_tbd(CFG.placement.fill_confidence_tau_c):
        assert provisional
        assert tau == pytest.approx(
            CFG.max_exposure_band_px * CFG.pixel.fill_tau_c_fallback_band_ratio
        )
    else:
        assert not provisional
        assert tau == pytest.approx(float(CFG.placement.fill_confidence_tau_c))


def test_fill_confidence_rejects_bad_input():
    image = np.zeros((H, W, 3), np.uint8)
    labels = np.zeros((H, W), np.int32)
    with pytest.raises(ValueError):
        fill_confidence(image[:, :, 0], labels)  # H×W×3 이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image, labels[:-1])  # 크기가 다르다
    with pytest.raises(ValueError):
        fill_confidence(image, labels.astype(np.float32))  # 정수 라벨맵이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image, labels, tau_c_px=0.0)  # τ_c 는 양수

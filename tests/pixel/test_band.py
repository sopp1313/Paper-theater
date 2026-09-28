"""L3-7 최대 노출 가능 띠 마스크.

폭 공식은 docs/constants.md 의 표와 대조하고, 경계 화소 정의는
tests/fixtures/toy_boundary.npz 의 계약과 대조한다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.pixel.band import (
    band_area_mm2,
    band_width_px,
    boundary_side_pixels,
    exposure_band,
    exposure_bands,
    max_band_width_px,
)

FX = Path(__file__).resolve().parents[1] / "fixtures"


def two_regions(h=20, w=20):
    """왼쪽 절반 0, 오른쪽 절반 1. 경계는 열 w//2-1 과 w//2 사이."""
    lab = np.zeros((h, w), dtype=np.int32)
    lab[:, w // 2 :] = 1
    return lab


# ---- 폭 공식 -------------------------------------------------------------


def test_band_width_matches_documented_table():
    """g=3mm → 7.6px, T=50mm → 126px (docs/constants.md)."""
    assert round(band_width_px(3.0), 1) == 7.6
    assert round(max_band_width_px()) == 126


def test_band_width_is_linear_in_gap():
    assert band_width_px(0.0) == 0.0
    assert band_width_px(6.0) == pytest.approx(2 * band_width_px(3.0))


def test_max_width_equals_gap_width_at_total_thickness():
    """최대 폭은 g = T_mm 을 넣은 것과 같아야 한다. 따로 계산하지 않는다."""
    assert max_band_width_px() == pytest.approx(band_width_px(CFG.output.T_mm))


def test_negative_gap_rejected():
    with pytest.raises(ValueError):
        band_width_px(-1.0)


# ---- 경계 화소 정의 ------------------------------------------------------


def test_side_pixels_are_on_their_own_side():
    lab = two_regions()
    w = lab.shape[1]
    a_side = boundary_side_pixels(lab, 0, 1)
    b_side = boundary_side_pixels(lab, 1, 0)
    assert set(a_side[:, 1].tolist()) == {w // 2 - 1}
    assert set(b_side[:, 1].tolist()) == {w // 2}
    assert len(a_side) == len(b_side) == lab.shape[0]


def test_side_pixels_empty_for_non_touching_pair():
    lab = np.zeros((10, 10), dtype=np.int32)
    lab[0, 0] = 1
    lab[9, 9] = 2  # 1 과 2 는 맞닿지 않는다
    assert boundary_side_pixels(lab, 1, 2).shape == (0, 2)


def test_same_region_rejected():
    with pytest.raises(ValueError):
        boundary_side_pixels(two_regions(), 1, 1)


@pytest.mark.skipif(
    not (FX / "toy_boundary.npz").exists(), reason="합성 표본이 없다 (feat/pixel-toy-fixture)"
)
def test_side_pixels_union_matches_boundary_contract():
    """a 쪽 + b 쪽 = toy_boundary.npz 의 '그 쌍에 관여한 고유 화소'."""
    lab = np.load(FX / "toy_labels.npy")
    z = np.load(FX / "toy_boundary.npz")
    for key in z.files:
        a, b = (int(x) for x in key.split("-"))
        mine = np.unique(
            np.concatenate(
                [boundary_side_pixels(lab, a, b), boundary_side_pixels(lab, b, a)], axis=0
            ),
            axis=0,
        )
        theirs = np.unique(z[key], axis=0)
        assert mine.shape == theirs.shape, key
        assert np.array_equal(mine, theirs), key


# ---- 띠 마스크 -----------------------------------------------------------


def test_band_lies_inside_the_front_region_only():
    lab = two_regions()
    mask = exposure_band(lab, 0, 1, band_px=3)
    assert not (mask & (lab != 0)).any()


def test_band_covers_expected_columns():
    """경계 화소(거리 0)부터 band_px 까지. band_px=3 이면 네 열."""
    lab = two_regions(h=8, w=20)
    mask = exposure_band(lab, 0, 1, band_px=3)
    cols = sorted(set(np.argwhere(mask)[:, 1].tolist()))
    assert cols == [6, 7, 8, 9]  # w//2-1 == 9 에서 3 열 더 안쪽까지
    assert mask.sum() == 8 * 4


def test_band_direction_matters():
    """앞뒤를 바꾸면 경계 반대쪽에 생기고 서로 겹치지 않는다."""
    lab = two_regions()
    fwd = exposure_band(lab, 0, 1, band_px=3)
    rev = exposure_band(lab, 1, 0, band_px=3)
    assert fwd.any() and rev.any()
    assert not (fwd & rev).any()


def test_zero_width_band_is_the_boundary_line():
    lab = two_regions(h=8, w=20)
    mask = exposure_band(lab, 0, 1, band_px=0)
    assert sorted(set(np.argwhere(mask)[:, 1].tolist())) == [9]


def test_band_is_clipped_by_the_region_not_the_radius():
    """영역이 띠 폭보다 얇으면 영역 전체가 띠다. 밖으로 새지 않는다."""
    lab = np.zeros((10, 10), dtype=np.int32)
    lab[:, 3:5] = 1  # 폭 2 의 세로 띠
    lab[:, 5:] = 2
    mask = exposure_band(lab, 1, 2, band_px=100)
    assert np.array_equal(mask, lab == 1)


def test_band_empty_for_non_touching_pair():
    lab = np.zeros((10, 10), dtype=np.int32)
    lab[0, 0] = 1
    lab[9, 9] = 2
    assert not exposure_band(lab, 1, 2).any()


def test_default_width_is_the_documented_maximum():
    lab = two_regions(h=4, w=400)
    auto = exposure_band(lab, 0, 1)
    explicit = exposure_band(lab, 0, 1, band_px=max_band_width_px())
    assert np.array_equal(auto, explicit)


def test_negative_band_rejected():
    with pytest.raises(ValueError):
        exposure_band(two_regions(), 0, 1, band_px=-1)


# ---- 간선 목록 처리 ------------------------------------------------------


def test_bands_from_edges_uses_direction_and_skips_the_rest():
    lab = two_regions()
    edges = [
        {"a": 0, "b": 1, "direction": 1, "kind": "adjacent"},
        {"a": 0, "b": 1, "direction": 0, "kind": "adjacent"},  # 방향 미정 → 제외
        {"a": 0, "b": 1, "direction": 1, "kind": "nonadjacent"},  # 비인접 → 제외
    ]
    out = exposure_bands(lab, edges, band_px=3)
    assert list(out) == ["0>1"]
    assert np.array_equal(out["0>1"], exposure_band(lab, 0, 1, band_px=3))


def test_bands_reverse_direction_flips_front_and_back():
    lab = two_regions()
    out = exposure_bands(lab, [{"a": 0, "b": 1, "direction": -1, "kind": "adjacent"}], band_px=3)
    assert list(out) == ["1>0"]
    assert np.array_equal(out["1>0"], exposure_band(lab, 1, 0, band_px=3))


# ---- 면적 ---------------------------------------------------------------


def test_area_uses_pixel_scale_squared():
    lab = two_regions(h=8, w=20)
    mask = exposure_band(lab, 0, 1, band_px=3)
    s = CFG.s_mm_per_px
    assert band_area_mm2(mask) == pytest.approx(32 * s * s)


def test_area_of_empty_mask_is_zero():
    assert band_area_mm2(np.zeros((5, 5), dtype=bool)) == 0.0

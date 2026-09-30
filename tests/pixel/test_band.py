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
    compute_band_area_mm2,
    compute_band_width_px,
    compute_exposure_band,
    compute_exposure_bands,
    compute_max_band_width_px,
    find_boundary_side_pixels,
    to_occlusion_pairs,
)

FX = Path(__file__).resolve().parents[1] / "fixtures"


def two_regions(h=20, w=20):
    """왼쪽 절반 0, 오른쪽 절반 1. 경계는 열 w//2-1 과 w//2 사이."""
    label_map = np.zeros((h, w), dtype=np.int32)
    label_map[:, w // 2 :] = 1
    return label_map


# ---- 폭 공식 -------------------------------------------------------------


def test_band_width_matches_documented_table():
    """g=3mm → 7.6px, T=50mm → 126px (docs/constants.md)."""
    assert round(compute_band_width_px(3.0), 1) == 7.6
    assert round(compute_max_band_width_px()) == 126


def test_band_width_is_linear_in_gap():
    assert compute_band_width_px(0.0) == 0.0
    assert compute_band_width_px(6.0) == pytest.approx(2 * compute_band_width_px(3.0))


def test_max_width_equals_gap_width_at_total_thickness():
    """최대 폭은 g = T_mm 을 넣은 것과 같아야 한다. 따로 계산하지 않는다."""
    assert compute_max_band_width_px() == pytest.approx(compute_band_width_px(CFG.output.T_mm))


def test_negative_gap_rejected():
    with pytest.raises(ValueError):
        compute_band_width_px(-1.0)


# ---- 경계 화소 정의 ------------------------------------------------------


def test_side_pixels_are_on_their_own_side():
    label_map = two_regions()
    width = label_map.shape[1]
    a_side = find_boundary_side_pixels(label_map, 0, 1)
    b_side = find_boundary_side_pixels(label_map, 1, 0)
    assert set(a_side[:, 1].tolist()) == {width // 2 - 1}
    assert set(b_side[:, 1].tolist()) == {width // 2}
    assert len(a_side) == len(b_side) == label_map.shape[0]


def test_side_pixels_empty_for_non_touching_pair():
    label_map = np.zeros((10, 10), dtype=np.int32)
    label_map[0, 0] = 1
    label_map[9, 9] = 2  # 1 과 2 는 맞닿지 않는다
    assert find_boundary_side_pixels(label_map, 1, 2).shape == (0, 2)


def test_same_region_rejected():
    with pytest.raises(ValueError):
        find_boundary_side_pixels(two_regions(), 1, 1)


@pytest.mark.skipif(
    not (FX / "toy_boundary.npz").exists(), reason="합성 표본이 없다 (feat/pixel-toy-fixture)"
)
def test_side_pixels_union_matches_boundary_contract():
    """a 쪽 + b 쪽 = toy_boundary.npz 의 '그 쌍에 관여한 고유 화소'."""
    label_map = np.load(FX / "toy_labels.npy")
    archive = np.load(FX / "toy_boundary.npz")
    for key in archive.files:
        u, v = (int(x) for x in key.split("-"))
        mine = np.unique(
            np.concatenate(
                [
                    find_boundary_side_pixels(label_map, u, v),
                    find_boundary_side_pixels(label_map, v, u),
                ],
                axis=0,
            ),
            axis=0,
        )
        theirs = np.unique(archive[key], axis=0)
        assert mine.shape == theirs.shape, key
        assert np.array_equal(mine, theirs), key


# ---- 띠 마스크 -----------------------------------------------------------


def test_band_lies_inside_the_front_region_only():
    label_map = two_regions()
    mask = compute_exposure_band(label_map, 0, 1, band_px=3)
    assert not (mask & (label_map != 0)).any()


def test_band_covers_expected_columns():
    """경계 화소(거리 0)부터 band_px 까지. band_px=3 이면 네 열."""
    label_map = two_regions(h=8, w=20)
    mask = compute_exposure_band(label_map, 0, 1, band_px=3)
    cols = sorted(set(np.argwhere(mask)[:, 1].tolist()))
    assert cols == [6, 7, 8, 9]  # w//2-1 == 9 에서 3 열 더 안쪽까지
    assert mask.sum() == 8 * 4


def test_band_direction_matters():
    """앞뒤를 바꾸면 경계 반대쪽에 생기고 서로 겹치지 않는다."""
    label_map = two_regions()
    fwd = compute_exposure_band(label_map, 0, 1, band_px=3)
    rev = compute_exposure_band(label_map, 1, 0, band_px=3)
    assert fwd.any() and rev.any()
    assert not (fwd & rev).any()


def test_zero_width_band_is_the_boundary_line():
    label_map = two_regions(h=8, w=20)
    mask = compute_exposure_band(label_map, 0, 1, band_px=0)
    assert sorted(set(np.argwhere(mask)[:, 1].tolist())) == [9]


def test_band_is_clipped_by_the_region_not_the_radius():
    """영역이 띠 폭보다 얇으면 영역 전체가 띠다. 밖으로 새지 않는다."""
    label_map = np.zeros((10, 10), dtype=np.int32)
    label_map[:, 3:5] = 1  # 폭 2 의 세로 띠
    label_map[:, 5:] = 2
    mask = compute_exposure_band(label_map, 1, 2, band_px=100)
    assert np.array_equal(mask, label_map == 1)


def test_band_empty_for_non_touching_pair():
    label_map = np.zeros((10, 10), dtype=np.int32)
    label_map[0, 0] = 1
    label_map[9, 9] = 2
    assert not compute_exposure_band(label_map, 1, 2).any()


def test_default_width_is_the_documented_maximum():
    label_map = two_regions(h=4, w=400)
    auto = compute_exposure_band(label_map, 0, 1)
    explicit = compute_exposure_band(label_map, 0, 1, band_px=compute_max_band_width_px())
    assert np.array_equal(auto, explicit)


def test_negative_band_rejected():
    with pytest.raises(ValueError):
        compute_exposure_band(two_regions(), 0, 1, band_px=-1)


# ---- 간선 목록 처리 ------------------------------------------------------


def test_bands_are_built_from_front_back_pairs():
    label_map = two_regions()
    bands = compute_exposure_bands(label_map, [(0, 1), (1, 0)], band_px=3)
    assert list(bands) == ["0>1", "1>0"]
    assert np.array_equal(bands["0>1"], compute_exposure_band(label_map, 0, 1, band_px=3))
    assert np.array_equal(bands["1>0"], compute_exposure_band(label_map, 1, 0, band_px=3))


@pytest.mark.parametrize(
    "bad_pair",
    [
        {"a": 0, "b": 1, "direction": 1, "kind": "adjacent"},  # 간선을 그대로 넘김
        (0,),
        (0, 1, 2),
        ("0", "1"),
    ],
)
def test_bands_reject_anything_but_integer_pairs(bad_pair):
    """쌍이 아닌 것이 들어오면 조용히 건너뛰지 않고 멈춘다."""
    with pytest.raises(TypeError):
        compute_exposure_bands(two_regions(), [bad_pair], band_px=3)


def test_occlusion_pairs_use_direction_and_skip_the_rest():
    edges = [
        {"a": 0, "b": 1, "direction": 1, "kind": "adjacent"},
        {"a": 2, "b": 3, "direction": -1, "kind": "adjacent"},  # 뒤집힘 → (3, 2)
        {"a": 0, "b": 1, "direction": 0, "kind": "adjacent"},  # 방향 미정 → 제외
        {"a": 0, "b": 1, "direction": 1, "kind": "nonadjacent"},  # 비인접 → 제외
    ]
    assert to_occlusion_pairs(edges) == [(0, 1), (3, 2)]


def test_occlusion_pairs_reject_graph_json_edges():
    """graph.json 의 Edge(u/v/type) 를 넘기면 빈 목록이 아니라 에러다."""
    with pytest.raises(KeyError):
        to_occlusion_pairs([{"u": 0, "v": 1, "type": "occlusion"}])


def test_occlusion_pairs_reject_unknown_direction():
    with pytest.raises(ValueError):
        to_occlusion_pairs([{"a": 0, "b": 1, "direction": 2, "kind": "adjacent"}])


# ---- 면적 ---------------------------------------------------------------


def test_area_uses_pixel_scale_squared():
    label_map = two_regions(h=8, w=20)
    mask = compute_exposure_band(label_map, 0, 1, band_px=3)
    scale_mm = CFG.s_mm_per_px
    assert compute_band_area_mm2(mask) == pytest.approx(32 * scale_mm * scale_mm)


def test_area_of_empty_mask_is_zero():
    assert compute_band_area_mm2(np.zeros((5, 5), dtype=bool)) == 0.0

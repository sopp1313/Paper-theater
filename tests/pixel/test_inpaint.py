"""채움 신뢰도 (L4-3) 와 인페인팅 (L4-2).

채움 신뢰도의 시그니처 · 보장 · 오류 조건은 C-2 때 정한 것을 그대로 지킨다.
인페인팅 테스트는 LaMa 없이 돈다. 모델 자리에 가짜 함수를 넣는다.
"""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.pixel.inpaint import (
    FillPlan,
    build_fill_plans,
    build_region_layers,
    compute_boundary_distance,
    compute_region_texture,
    fill_confidence,
    fill_region_band,
    load_lama_inpainter,
    resolve_tau_c_px,
    run_inpainter,
    summarize_pair_confidence,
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


# ---------------------------------------------------------------- 쌍별 요약 (#81)


def _three_regions():
    """왼쪽 0, 오른쪽 위 1, 오른쪽 아래 2. 0 은 1, 2 와 모두 맞닿는다."""
    labels = np.zeros((H, W), np.int32)
    labels[: H // 2, 8:] = 1
    labels[H // 2 :, 8:] = 2
    return labels


def test_pair_confidence_summarizes_inside_front_near_back():
    """'a-b' 는 a 안쪽, 경계에서 띠 폭 이내 화소의 평균 · 최솟값 · 화소 수 · 결함량이다."""
    labels = _two_regions()
    c = fill_confidence(_flat(), labels, tau_c_px=4.0)
    pairs = summarize_pair_confidence(c, labels, band_px=2.0)
    assert set(pairs) == {"0-1", "1-0"}
    front = c[:, 5:8]  # 거리 0, 1, 2
    p = pairs["0-1"]
    assert p.mean == pytest.approx(float(front.mean()), rel=1e-6)
    assert p.min == pytest.approx(float(front.min()), rel=1e-6)
    assert p.n_px == front.size == H * 3
    assert p.deficit_px2 == pytest.approx(float((1.0 - front.astype(np.float64)).sum()), rel=1e-6)
    assert pairs["1-0"].mean == pytest.approx(float(c[:, 8:11].mean()), rel=1e-6)


def test_pair_confidence_narrow_band_is_higher():
    """띠가 좁을수록 경계 가까운 화소만 남아 평균이 크다."""
    labels = _two_regions()
    c = fill_confidence(_flat(), labels, tau_c_px=4.0)
    narrow = summarize_pair_confidence(c, labels, band_px=1.0)
    wide = summarize_pair_confidence(c, labels, band_px=6.0)
    assert narrow["0-1"].mean > wide["0-1"].mean
    assert narrow["0-1"].n_px < wide["0-1"].n_px


def test_pair_confidence_splits_by_nearest_boundary():
    """한 영역이 둘과 맞닿으면 화소는 가장 가까운 경계 쪽 쌍에 들어간다."""
    labels = _three_regions()
    c = np.ones((H, W), np.float32)
    c[: H // 2, :8] = 0.25  # 0 의 위쪽 절반은 1 이 가장 가깝다
    c[H // 2 :, :8] = 0.75  # 아래쪽 절반은 2 가 가장 가깝다
    pairs = summarize_pair_confidence(c, labels, band_px=1.0)
    assert pairs["0-1"].mean == pytest.approx(0.25) and pairs["0-1"].min == pytest.approx(0.25)
    assert pairs["0-2"].mean == pytest.approx(0.75)
    assert pairs["0-1"].n_px + pairs["0-2"].n_px == 2 * H  # 거리 0, 1 두 열
    assert {"1-0", "2-0", "1-2", "2-1"} <= set(pairs)


def test_pair_confidence_skips_nan_and_empty_pairs():
    """NaN 은 세지 않고, 셀 화소가 없는 쌍은 넣지 않는다."""
    labels = _two_regions()
    c = np.full((H, W), np.nan, np.float32)
    assert summarize_pair_confidence(c, labels, band_px=2.0) == {}
    c[:, 8:] = 0.5
    c[0, 8] = np.nan  # 띠 안이어도 NaN 은 세지 않는다
    pairs = summarize_pair_confidence(c, labels, band_px=2.0)
    assert set(pairs) == {"1-0"}
    assert pairs["1-0"].n_px == H * 3 - 1
    assert pairs["1-0"].mean == pytest.approx(0.5)
    assert pairs["1-0"].deficit_px2 == pytest.approx(0.5 * (H * 3 - 1))
    assert summarize_pair_confidence(c, np.zeros((H, W), np.int32)) == {}  # 경계가 없다


def test_pair_confidence_default_band_is_gstar():
    """띠 폭을 안 주면 g* 에서 드러나는 폭을 쓴다."""
    from paper_theater.pixel.band import compute_band_width_px

    labels = np.zeros((64, 64), np.int32)
    labels[:, 32:] = 1
    c = fill_confidence(np.full((64, 64, 3), 128, np.uint8), labels)
    band_px = compute_band_width_px(CFG.placement.gstar_mm)
    assert summarize_pair_confidence(c, labels) == summarize_pair_confidence(
        c, labels, band_px=band_px
    )


def test_pair_confidence_does_not_modify_inputs():
    labels = _two_regions()
    c = fill_confidence(_flat(), labels, tau_c_px=4.0)
    c_before, labels_before = c.copy(), labels.copy()
    summarize_pair_confidence(c, labels, band_px=2.0)
    assert np.array_equal(c, c_before) and np.array_equal(labels, labels_before)


@pytest.mark.parametrize(
    "c_map, labels, band_px",
    [
        (np.zeros((H, W + 1), np.float32), _two_regions(), 2.0),  # 모양이 다르다
        (np.zeros((H, W), np.float32), _two_regions().astype(float), 2.0),  # 정수가 아니다
        (np.zeros((H, W), np.float32), _two_regions(), -1.0),
        (np.zeros((H, W), np.float32), _two_regions(), float("inf")),
    ],
)
def test_pair_confidence_rejects_bad_input(c_map, labels, band_px):
    with pytest.raises(ValueError):
        summarize_pair_confidence(c_map, labels, band_px=band_px)


# ---------------------------------------------------------------- 인페인팅 (L4-2)

FILL_VALUE = 200


class FakeInpainter:
    """LaMa 대신 쓰는 가짜. 지울 자리를 한 가지 색으로 칠하고 8 의 배수로 덧대어 돌려준다."""

    def __init__(self):
        self.calls = []

    def __call__(self, image, mask_u8):
        self.calls.append((image.copy(), mask_u8.copy()))
        height, width = mask_u8.shape
        out = image.copy()
        out[mask_u8 > 0] = FILL_VALUE
        pad_h, pad_w = (-height) % 8, (-width) % 8
        return np.pad(out, ((0, pad_h), (0, pad_w), (0, 0)), mode="edge")


def _three_columns():
    """왼쪽 0 (열 0~4), 가운데 1 (열 5~10), 오른쪽 2 (열 11~15)."""
    labels = np.zeros((H, W), np.int32)
    labels[:, 5:11] = 1
    labels[:, 11:] = 2
    return labels


def _gradient():
    """화소마다 값이 다른 사진. 원본 화소가 그대로 남았는지 볼 때 쓴다."""
    values = np.arange(H * W * 3, dtype=np.int64).reshape(H, W, 3) % 150
    return values.astype(np.uint8)


def test_fill_plan_band_lies_inside_front_region():
    """띠는 앞 영역 안쪽에, 경계에서 band_px 이내에만 생긴다."""
    labels = _two_regions()
    plans = build_fill_plans(labels, [(0, 1)], band_px=2)
    assert set(plans) == {1}
    plan = plans[1]
    assert plan.front_ids == (0,)
    expected = np.zeros((H, W), bool)
    expected[:, 5:8] = True  # 경계 화소(열 7)에서 거리 0, 1, 2
    assert np.array_equal(plan.band_mask, expected)
    assert not plan.band_mask[labels == 1].any()


def test_fill_plan_hole_is_whole_front_region():
    """LaMa 에는 띠만이 아니라 앞 영역 전체를 지운 것으로 넘긴다."""
    labels = _two_regions()
    plan = build_fill_plans(labels, [(0, 1)], band_px=2)[1]
    assert np.array_equal(plan.hole_mask, labels == 0)


def test_fill_plan_merges_fronts_of_same_back():
    """한 영역을 가리는 영역이 둘이면 띠와 지울 자리를 합친다. 같은 쌍이 겹쳐 와도 된다."""
    labels = _three_columns()
    plan = build_fill_plans(labels, [(0, 1), (2, 1), (0, 1)], band_px=1)[1]
    assert plan.front_ids == (0, 2)
    assert np.array_equal(plan.hole_mask, labels != 1)
    expected = np.zeros((H, W), bool)
    expected[:, 3:5] = True
    expected[:, 11:13] = True
    assert np.array_equal(plan.band_mask, expected)


def test_fill_plan_records_band_width_per_front():
    """계획에는 앞 영역마다 쓴 띠 폭이 같은 순서로 남는다. 안 주면 g* 에서 드러나는 폭이다."""
    from paper_theater.pixel.band import compute_band_width_px

    labels = _three_columns()
    plan = build_fill_plans(labels, [(0, 1), (2, 1)], band_px=1)[1]
    assert plan.front_band_px == (1.0, 1.0)
    default = build_fill_plans(labels, [(0, 1)])[1]
    gstar_px = compute_band_width_px(CFG.placement.gstar_mm)
    assert default.front_band_px == (gstar_px,)
    assert gstar_px < CFG.max_exposure_band_px  # #88 의 기본값(최대 띠 폭)보다 좁다


def test_fill_plan_takes_band_width_per_pair():
    """띠 폭을 (앞, 뒤) 쌍마다 따로 줄 수 있다. 쌍별 간격 상한 g* 를 넘길 때 쓴다."""
    labels = _three_columns()
    widths = {(0, 1): 0.0, (2, 1): 2.0}
    plan = build_fill_plans(labels, [(0, 1), (2, 1)], band_px=widths)[1]
    assert plan.front_ids == (0, 2)
    assert plan.front_band_px == (0.0, 2.0)
    expected = np.zeros((H, W), bool)
    expected[:, 4:5] = True  # 왼쪽은 폭 0: 경계 화소만
    expected[:, 11:14] = True  # 오른쪽은 폭 2: 거리 0, 1, 2
    assert np.array_equal(plan.band_mask, expected)


def test_fill_plan_rejects_missing_pair_width():
    """쌍별로 준 띠 폭에 채울 쌍이 빠져 있으면 조용히 넘어가지 않고 멈춘다."""
    with pytest.raises(ValueError, match="띠 폭이 band_px 에 없다"):
        build_fill_plans(_three_columns(), [(0, 1), (2, 1)], band_px={(0, 1): 3.0})


@pytest.mark.parametrize("band_px", [-1.0, float("nan"), float("inf"), {(0, 1): -2.0}])
def test_fill_plan_rejects_bad_band_width(band_px):
    """띠 폭은 0 이상의 유한한 값이어야 한다."""
    with pytest.raises(ValueError, match="띠 폭"):
        build_fill_plans(_two_regions(), [(0, 1)], band_px=band_px)


def test_build_region_layers_passes_pair_band_width():
    """쌍별 띠 폭이 층 생성까지 그대로 전달된다."""
    image, labels = _gradient(), _three_columns()
    layers = build_region_layers(
        image, labels, [(0, 1)], inpainter=FakeInpainter(), band_px={(0, 1): 1.0}, context_px=2
    )
    band = np.zeros((H, W), bool)
    band[:, 3:5] = True
    assert np.array_equal(layers[1][..., 3] == 255, (labels == 1) | band)


def test_fill_plan_skips_pairs_that_do_not_touch():
    """맞닿지 않은 쌍은 띠가 없어 계획에서 빠진다."""
    labels = _three_columns()
    assert build_fill_plans(labels, [(0, 2)]) == {}


def test_fill_plan_does_not_modify_labelmap():
    """라벨맵을 고치지 않는다."""
    labels = _three_columns()
    before = labels.copy()
    build_fill_plans(labels, [(0, 1), (1, 2)])
    assert np.array_equal(labels, before)


@pytest.mark.parametrize("pairs", [[(0, 9)], [(9, 1)]])
def test_fill_plan_rejects_unknown_region(pairs):
    """라벨맵에 없는 영역 id 는 조용히 넘어가지 않고 멈춘다."""
    with pytest.raises(ValueError, match="라벨맵에 없는"):
        build_fill_plans(_two_regions(), pairs)


@pytest.mark.parametrize("pairs", [[(0, 1, 2)], [(0.0, 1)], [("0", "1")]])
def test_fill_plan_rejects_malformed_pair(pairs):
    """쌍은 정수 두 개여야 한다."""
    with pytest.raises(TypeError):
        build_fill_plans(_two_regions(), pairs)


def test_fill_plan_rejects_same_region_pair():
    """앞과 뒤가 같은 영역일 수 없다."""
    with pytest.raises(ValueError):
        build_fill_plans(_two_regions(), [(1, 1)])


def test_fill_plan_rejects_bad_labelmap():
    """라벨맵은 2 차원 정수 배열이어야 한다."""
    with pytest.raises(ValueError, match="2 차원 정수"):
        build_fill_plans(_two_regions().astype(np.float32), [(0, 1)])


def test_run_inpainter_crops_padding_and_keeps_known_pixels():
    """8 의 배수로 덧댄 결과를 원래 크기로 자르고, 지우지 않은 화소는 원본으로 둔다."""
    image = _gradient()  # 12×16. 가짜가 16×16 으로 덧대어 돌려준다
    hole = np.zeros((H, W), bool)
    hole[2:5, 3:9] = True
    before = image.copy()
    fake = FakeInpainter()
    out = run_inpainter(fake, image, hole)
    assert out.shape == image.shape and out.dtype == np.uint8
    assert (out[hole] == FILL_VALUE).all()
    assert np.array_equal(out[~hole], image[~hole])
    assert np.array_equal(image, before)
    assert fake.calls[0][1].dtype == np.uint8
    assert set(np.unique(fake.calls[0][1])) == {0, 255}


def test_run_inpainter_skips_call_when_nothing_to_fill():
    """지울 자리가 없으면 모델을 부르지 않고 원본의 사본을 돌려준다."""
    image = _gradient()
    fake = FakeInpainter()
    out = run_inpainter(fake, image, np.zeros((H, W), bool))
    assert fake.calls == []
    assert np.array_equal(out, image) and out is not image


def test_run_inpainter_rejects_small_or_malformed_result():
    """결과가 입력보다 작거나 채널이 3 이 아니면 멈춘다."""
    image = _gradient()
    hole = np.ones((H, W), bool)
    with pytest.raises(ValueError, match="보다 작다"):
        run_inpainter(lambda img, mask: img[:-1], image, hole)
    with pytest.raises(ValueError, match="H×W×3"):
        run_inpainter(lambda img, mask: img[:, :, 0], image, hole)


def test_run_inpainter_rejects_bad_inputs():
    """사진은 uint8 H×W×3, 지울 자리는 같은 크기의 bool 이어야 한다."""
    fake = FakeInpainter()
    hole = np.ones((H, W), bool)
    with pytest.raises(ValueError, match="uint8"):
        run_inpainter(fake, _gradient().astype(np.float32), hole)
    with pytest.raises(ValueError, match="bool"):
        run_inpainter(fake, _gradient(), hole.astype(np.uint8))
    with pytest.raises(ValueError, match="bool"):
        run_inpainter(fake, _gradient(), hole[:, :-1])


def test_fill_region_band_layer_contract():
    """층은 RGBA 다. 영역 자체는 원본, 띠는 채운 값, 나머지는 투명하다."""
    image, labels = _gradient(), _two_regions()
    image_before, labels_before = image.copy(), labels.copy()
    plan = build_fill_plans(labels, [(0, 1)], band_px=2)[1]
    layer = fill_region_band(image, labels, plan, inpainter=FakeInpainter(), context_px=3)
    region = labels == 1
    assert layer.shape == (H, W, 4) and layer.dtype == np.uint8
    assert np.array_equal(layer[..., 3] == 255, region | plan.band_mask)
    assert set(np.unique(layer[..., 3])) == {0, 255}
    assert np.array_equal(layer[region][:, :3], image[region])
    assert (layer[plan.band_mask][:, :3] == FILL_VALUE).all()
    assert (layer[~(region | plan.band_mask)] == 0).all()
    assert np.array_equal(image, image_before) and np.array_equal(labels, labels_before)


def test_fill_region_band_passes_only_the_crop():
    """모델에는 띠 둘레만 잘라 넘기고, 그 안에서는 앞 영역 전체를 지운 것으로 넘긴다."""
    labels = np.zeros((40, 64), np.int32)
    labels[:, 32:] = 1
    labels[20:, :32] = 2  # 왼쪽 아래. 영역 1 을 가리지 않는다
    image = np.full((40, 64, 3), 90, np.uint8)
    plan = build_fill_plans(labels, [(0, 1)], band_px=3)[1]
    fake = FakeInpainter()
    fill_region_band(image, labels, plan, inpainter=fake, context_px=4)
    seen_image, seen_mask = fake.calls[0]
    # 띠는 행 0~19, 열 28~31. 둘레 4 px 를 더하면 행 0~23, 열 24~35
    assert seen_image.shape == (24, 12, 3)
    assert np.array_equal(seen_mask > 0, labels[0:24, 24:36] == 0)


def test_fill_region_band_without_band_returns_region_only():
    """띠가 없는 계획이면 영역 자체만 담고 모델을 부르지 않는다."""
    image, labels = _gradient(), _two_regions()
    empty = np.zeros((H, W), bool)
    fake = FakeInpainter()
    layer = fill_region_band(image, labels, FillPlan(1, (), empty, empty), inpainter=fake)
    assert fake.calls == []
    assert np.array_equal(layer[..., 3] == 255, labels == 1)


def test_fill_region_band_rejects_bad_inputs():
    """모양이 안 맞거나 uint8 이 아니거나 둘레 폭이 음수면 멈춘다."""
    image, labels = _gradient(), _two_regions()
    plan = build_fill_plans(labels, [(0, 1)])[1]
    fake = FakeInpainter()
    with pytest.raises(ValueError, match="uint8"):
        fill_region_band(image.astype(np.float32), labels, plan, inpainter=fake)
    with pytest.raises(ValueError, match="크기가 다르다"):
        fill_region_band(image[:, :-1], labels, plan, inpainter=fake)
    small = np.zeros((H - 1, W), bool)
    with pytest.raises(ValueError, match="계획의 마스크"):
        fill_region_band(image, labels, FillPlan(1, (0,), small, small), inpainter=fake)
    with pytest.raises(ValueError, match="음수"):
        fill_region_band(image, labels, plan, inpainter=fake, context_px=-1)


def test_build_region_layers_covers_every_region():
    """모든 영역에 층이 있다. 가리는 영역이 없는 영역은 모델을 부르지 않는다."""
    image, labels = _gradient(), _three_columns()
    fake = FakeInpainter()
    layers = build_region_layers(image, labels, [(0, 1)], inpainter=fake, band_px=2, context_px=2)
    assert set(layers) == {0, 1, 2}
    assert len(fake.calls) == 1  # 영역 1 만 채운다
    assert np.array_equal(layers[0][..., 3] == 255, labels == 0)
    assert np.array_equal(layers[2][..., 3] == 255, labels == 2)
    band = np.zeros((H, W), bool)
    band[:, 2:5] = True
    assert np.array_equal(layers[1][..., 3] == 255, (labels == 1) | band)


def test_load_lama_inpainter_explains_missing_package(monkeypatch):
    """LaMa 가 설치되어 있지 않으면 설치 방법을 알려 주고 멈춘다."""
    import sys

    monkeypatch.setitem(sys.modules, "simple_lama_inpainting", None)
    with pytest.raises(RuntimeError, match="--no-deps"):
        load_lama_inpainter()

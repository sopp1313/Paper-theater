"""L3-9 분할 절단선 — 정답을 아는 합성 장면으로만 단언한다.

실제 사진에는 "이 절단선이 맞다" 는 정답이 없다. 그래서 여기서는 손으로 만든
장면만 쓴다. 절단선이 어디여야 하는지 알고 있는 경우에 한해 위치를 단언하고,
그 밖에는 **계약과 거부 조건**만 검사한다.

실제 사진에서의 거동(미정 비율은 내려가고 순환은 덜 줄어든다)은
단언하지 않는다. 파라미터 조정은 주석(L2-16)으로
정답이 생긴 뒤에 한다.
"""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.pixel import split as split_mod
from paper_theater.pixel.split import (
    compute_depth_range,
    is_split_needed,
    split_labels,
    split_mask,
    split_region,
)

H = W = 64
RNG = np.random.default_rng(0)


def two_slab(cut: int = 28, near: float = 0.20, far: float = 0.80, noise: float = 0.01):
    """왼쪽은 가깝고 오른쪽은 먼 장면. 정답 절단선은 x = cut 이다."""
    depth = np.full((H, W), far, np.float32)
    depth[:, :cut] = near
    depth += RNG.normal(0, noise, (H, W)).astype(np.float32)
    return depth.astype(np.float32), np.ones((H, W), bool)


# --------------------------------------------------------------------------
# 정답을 아는 것
# --------------------------------------------------------------------------


def test_cuts_at_the_depth_step():
    """절단선이 깊이가 바뀌는 자리에 그어져야 한다. 이 모듈의 존재 이유다."""
    depth, mask = two_slab(cut=28)
    _near, far = split_mask(depth, mask, smooth_weight=1.0)
    cut_cols = np.array([int(np.argmax(far[row])) for row in range(H)])
    assert cut_cols.min() == 28 and cut_cols.max() == 28


def test_split_makes_each_part_depth_coherent():
    """자른 뒤 두 조각 모두 τ 안에 들어와야 한다."""
    depth, mask = two_slab()
    assert compute_depth_range(depth, mask) > 0.5
    near, far = split_mask(depth, mask, smooth_weight=1.0)
    assert compute_depth_range(depth, near) < 0.05
    assert compute_depth_range(depth, far) < 0.05


def test_near_part_is_the_closer_one():
    """돌려주는 순서는 (가까운 쪽, 먼 쪽) 이다. 깊이는 클수록 멀다."""
    depth, mask = two_slab()
    near, far = split_mask(depth, mask, smooth_weight=1.0)
    assert np.median(depth[near]) < np.median(depth[far])


def test_parts_partition_the_mask():
    """두 조각은 서로소이고 합이 원래 마스크다. 화소가 새거나 겹치면 안 된다."""
    depth, mask = two_slab()
    near, far = split_mask(depth, mask, smooth_weight=1.0)
    assert not (near & far).any()
    assert np.array_equal(near | far, mask)


def test_cut_position_follows_the_step():
    """계단 위치를 옮기면 절단선도 따라와야 한다."""
    for cut in (16, 40):
        depth, mask = two_slab(cut=cut)
        _near, far = split_mask(depth, mask, smooth_weight=1.0)
        cut_cols = np.array([int(np.argmax(far[row])) for row in range(H)])
        assert cut_cols.min() == cut and cut_cols.max() == cut, cut


# --------------------------------------------------------------------------
# 거부 조건 — 자르지 말아야 할 때 자르지 않는다
# --------------------------------------------------------------------------


def test_flat_depth_is_not_split():
    """깊이가 한 값이면 자를 이유가 없다."""
    depth = np.full((H, W), 0.5, np.float32)
    assert split_mask(depth, np.ones((H, W), bool), smooth_weight=1.0) is None


def test_too_small_region_is_not_split():
    """잘라도 한쪽이 min_region_area_px 를 못 넘으면 자르지 않는다."""
    depth, _ = two_slab()
    mask = np.zeros((H, W), bool)
    mask[:4, :10] = True  # 40 px
    assert split_mask(depth, mask, smooth_weight=1.0) is None


def test_thin_part_is_not_split():
    """조각이 min_region_width_px 보다 가늘면 자르지 않는다. 제조 제약이다."""
    depth = np.full((H, W), 0.80, np.float32)
    depth[:, :2] = 0.20  # 폭 2 px 짜리 띠가 생길 자리
    assert split_mask(depth, np.ones((H, W), bool), smooth_weight=1.0, min_area_px=1) is None


def test_min_width_is_a_manufacturing_constraint():
    """min_width 를 끄면 잘리는 장면이, 켜면 잘리지 않는다."""
    depth = np.full((H, W), 0.80, np.float32)
    depth[:, :3] = 0.20
    assert (
        split_mask(depth, np.ones((H, W), bool), smooth_weight=1.0, min_area_px=1, min_width_px=1)
        is not None
    )
    assert (
        split_mask(depth, np.ones((H, W), bool), smooth_weight=1.0, min_area_px=1, min_width_px=8)
        is None
    )


def test_smooth_weight_is_required_and_must_be_positive():
    """``smooth_weight`` 는 기본값이 없다. 사진마다 적정값이 달라 근거 있는 한
    값을 아직 고를 수 없기 때문이다 — 주석(L2-16)이 정답을 주기 전까지는
    부르는 쪽이 매번 정한다. 0 이하를 넘기면 평활항이 사라져 자료항만으로
    자르게 되므로 거부한다."""
    depth, _ = two_slab()
    with pytest.raises(TypeError):
        split_mask(depth, np.ones((H, W), bool))  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        split_mask(depth, np.ones((H, W), bool), smooth_weight=0.0)


def test_fragments_are_absorbed_into_the_other_half():
    """면적·폭 검사는 **반쪽이 아니라 4-연결 성분마다** 하고, 파편은 반대쪽에 흡수한다.

    먼 쪽이 서로 떨어진 두 덩어리로 끊어지는 장면이다. 큰 쪽(720 px)은 최소
    면적을 넘지만 작은 쪽(24 px)은 못 넘는다. :func:`split_labels` 가 끝에서 성분을
    나누므로 그 작은 조각이 그대로 라벨이 되면 계약이 출력에서 깨진다. 실사진에서는
    깊이 잡음 때문에 이런 파편이 늘 생겨, 자르기를 포기하는 대신 가까운 쪽에 넘긴다.
    """
    depth = np.full((H, W), 0.20, np.float32)
    depth[:30, 40:] = 0.80  # 24 x 30 = 720 px
    depth[60:, :6] = 0.80  # 6 x 4  =  24 px  ← 최소 면적 미만인 파편
    mask = np.ones((H, W), bool)
    got = split_mask(depth, mask, smooth_weight=1.0, min_area_px=100, min_width_px=1)
    assert got is not None
    near, far = got
    assert not far[60:, :6].any() and near[60:, :6].all()  # 파편은 가까운 쪽에 흡수됐다
    assert far[:30, 40:].all() and int(far.sum()) == 720
    assert len(split_mod._find_pieces(far)) == 1 and len(split_mod._find_pieces(near)) == 1


def test_absorbing_everything_is_not_a_split():
    """파편을 흡수하다 한쪽이 비면 자르지 못한 것이다."""
    depth = np.full((H, W), 0.20, np.float32)
    depth[60:, :6] = 0.80  # 먼 쪽이 24 px 짜리 파편뿐이다
    mask = np.ones((H, W), bool)
    assert split_mask(depth, mask, smooth_weight=1.0, min_area_px=100, min_width_px=1) is None


def test_split_labels_rejects_nonpositive_smooth_weight_even_when_nothing_splits():
    """쪼갤 영역이 하나도 없어도 잘못된 무게는 거부한다.

    ``split_mask`` 까지 가지 않는 사진이면 검사를 통과해버린다. 그러면 같은
    호출이 사진에 따라 되기도 하고 안 되기도 한다.
    """
    flat = np.full((H, W), 0.5, np.float32)
    labels = np.zeros((H, W), np.int32)
    assert is_split_needed(flat, labels == 0, max_range=0.05) is False  # 쪼갤 것이 없다
    with pytest.raises(ValueError):
        split_labels(labels, flat, smooth_weight=0.0, max_range=0.05)


def test_an_empty_half_is_not_a_split():
    """최소 절단이 한쪽으로 다 몰면 **자르지 못한 것**이다.

    평활항이 아주 비싸면 절단선을 하나도 긋지 않는 쪽이 싸다. 그러면 반쪽이
    비는데, 빈 마스크는 4-연결 성분이 0 개라 면적·폭 검사를 그냥 통과한다.
    자르지 않은 결과를 "잘랐다" 고 돌려주면 부르는 쪽이 라벨을 하나 더 만든다.
    """
    # 깊이가 거의 고른 잡음뿐이라 자료항으로 버는 것이 없는데 평활항은 비싸다
    depth = (0.5 + RNG.normal(0, 0.01, (H, W))).astype(np.float32)
    mask = np.ones((H, W), bool)
    assert split_mask(depth, mask, smooth_weight=1e7, min_area_px=1, min_width_px=1) is None


def test_pieces_are_cropped_to_their_bounding_box():
    """성분마다 화면 크기 배열을 만들지 않는다.

    잘게 갈라진 반쪽에서는 그 비용이 성분 수 x 화면 넓이가 된다. 배경에는
    번호를 주지 않으므로 전경 성분만 나온다.
    """
    mask = np.zeros((H, W), bool)
    mask[2:6, 2:6] = True
    mask[20:24, 30:36] = True
    got = split_mod._find_pieces(mask)
    assert len(got) == 2, "배경이 성분으로 섞여 들어오면 안 된다"
    for sl, piece in got:
        assert piece.shape != mask.shape, "경계 상자만큼만 잘라야 한다"
        assert piece.all(), "잘라낸 구간이 조각에 딱 맞아야 한다"
        assert mask[sl].sum() == piece.sum()
    assert sorted(int(p.sum()) for _, p in got) == [16, 24]


def test_gain_boundary_is_strict():
    """``after == min_gain * before`` 는 **받지 않는다.**

    딱 걸친 값은 라벨을 하나 더 만들면서 깊이 범위를 하나도 못 줄인 것이다.
    이 경계를 조건문 안에 묻어두면 부등호가 뒤집혀도 합성 장면 테스트로는
    안 잡힌다 — 실수 연산이라 정확히 걸치는 장면을 만들 수 없기 때문이다.
    그래서 판정만 따로 떼어 직접 검사한다.
    """
    assert split_mod.is_gain_enough(1.0, 0.49, 0.5) is True
    assert split_mod.is_gain_enough(1.0, 0.50, 0.5) is False, "딱 걸친 것은 받지 않는다"
    assert split_mod.is_gain_enough(1.0, 0.51, 0.5) is False
    # before 가 0 이면 줄일 것이 없다. 쪼갤 이유는 is_split_needed 이 따로 본다
    assert split_mod.is_gain_enough(0.0, 0.0, 0.5) is True


# --------------------------------------------------------------------------
# is_split_needed — 기준은 τ 다
# --------------------------------------------------------------------------


def test_needs_split_uses_tau():
    """병합이 허용하지 않는 깊이 범위면 분할 대상이다."""
    depth, mask = two_slab()
    assert is_split_needed(depth, mask, max_range=0.05)
    assert not is_split_needed(depth, mask, max_range=0.9)


def test_needs_split_reports_tbd_tau():
    """τ 가 아직 미정이면 조용히 넘어가지 않고 알려야 한다."""
    from paper_theater.config import is_tbd

    if not is_tbd(CFG.pixel.merge_depth_range_tau):
        pytest.skip("τ 가 이미 확정되었다")
    depth, mask = two_slab()
    with pytest.raises(NotImplementedError, match="merge_depth_range_tau"):
        is_split_needed(depth, mask)


# --------------------------------------------------------------------------
# split_labels — L1-6 출력 계약을 지킨다
# --------------------------------------------------------------------------


def _contract(labels):
    """0..N-1 연속 · 빈틈 없음 · 한 라벨 = 4-연결 단일 성분."""
    from paper_theater.pixel.segment import components4

    n = int(labels.max()) + 1
    assert list(np.unique(labels)) == list(range(n)), "0..N-1 연속이 아니다"
    assert labels.dtype == np.int32
    num_components, _component_map = components4(labels)
    assert num_components == n, "한 라벨이 두 덩어리로 끊겼다"


def test_split_labels_keeps_the_contract():
    depth, _ = two_slab()
    labels = np.zeros((H, W), np.int32)
    out, _new_ids, _orig_ids = split_labels(labels, depth, smooth_weight=1.0, max_range=0.05)
    _contract(out)
    assert out.max() + 1 == 2


def test_split_labels_maps_back_to_the_original_region():
    """new_ids / orig_ids 가 어느 영역에서 갈라졌는지 말해준다 (0-8b 저장 규약)."""
    depth, _ = two_slab()
    labels = np.zeros((H, W), np.int32)
    out, new_ids, orig_ids = split_labels(labels, depth, smooth_weight=1.0, max_range=0.05)
    assert list(new_ids) == list(range(out.max() + 1))
    assert set(orig_ids.tolist()) == {0}


def test_split_labels_leaves_coherent_regions_alone():
    """깊이가 고른 영역은 건드리지 않는다."""
    depth = np.full((H, W), 0.5, np.float32)
    labels = np.zeros((H, W), np.int32)
    labels[:, 32:] = 1
    out, _, _orig_ids = split_labels(labels, depth, smooth_weight=1.0, max_range=0.05)
    assert out.max() + 1 == 2
    assert np.array_equal(out, labels)


def test_split_labels_rejects_shape_mismatch():
    depth = np.zeros((H, W), np.float32)
    with pytest.raises(ValueError, match="크기가 다르다"):
        split_labels(np.zeros((8, 8), np.int32), depth, smooth_weight=1.0)


def test_gradient_region_is_split_once_then_stops():
    """깊이가 고르게 기울어진 영역은 한 번 잘리고 멈춘다. 그래도 τ 를 넘는다.

    최소 절단은 "두 무리로 갈린다" 를 전제한다. 기울기는 연속이라 어디를
    잘라도 그냥 반이 되고, 두 번째 절단은 ``min_gain`` 을 넘기지 못해 거부된다.
    **이 모듈로는 기울기를 고칠 수 없다** — L2-6(SLIC 세분) 담당이다.

    이것을 테스트로 박아두는 이유는, 나중에 "왜 아직 범위가 크지" 하고
    파라미터를 만지다가 영역 수만 터뜨리는 일을 막기 위해서다.
    """
    depth = np.linspace(0.1, 0.9, W, dtype=np.float32)[None, :].repeat(H, 0)
    labels = np.zeros((H, W), np.int32)
    for rounds in (1, 3):
        out, _, _ = split_labels(
            labels, depth, smooth_weight=1.0, max_range=0.05, max_rounds=rounds
        )
        assert out.max() + 1 == 2, f"rounds={rounds}"
        for r in range(2):
            assert compute_depth_range(depth, out == r) > 0.05  # 여전히 τ 를 넘는다


def test_small_minority_region_is_split():
    """한쪽 무리가 전체의 10 % 미만이어도 잘려야 한다.

    앞에 작은 물체가 하나 있고 나머지가 배경인 경우다. 두 대표값을 백분위로
    잡으면 여기서 실패한다 (p10 도 p90 도 배경 값이 된다).
    """
    depth = np.full((H, W), 0.80, np.float32)
    depth[:, :3] = 0.20  # 전체의 4.7 %
    got = split_mask(
        depth, np.ones((H, W), bool), smooth_weight=1.0, min_area_px=1, min_width_px=1
    )
    assert got is not None
    near, _far = got
    assert int(near.sum()) == 3 * H


def test_neighbor_pairs_are_collected_once_inside_the_mask():
    """4-이웃 쌍은 두 화소가 모두 마스크 안일 때만 모인다. 가로 쌍 다음 세로 쌍."""
    mask = np.zeros((3, 3), bool)
    mask[0, :2] = True
    mask[1, 0] = True
    node_index = np.full(mask.shape, -1, np.int64)
    node_index[mask] = np.arange(int(mask.sum()))
    depth_map = np.arange(9, dtype=np.float64).reshape(3, 3)
    first_nodes, second_nodes, depth_steps = split_mod._collect_neighbor_pairs(
        depth_map, mask, node_index
    )
    assert first_nodes.tolist() == [0, 0]  # (0,0)-(0,1) 가로, (0,0)-(1,0) 세로
    assert second_nodes.tolist() == [1, 2]
    assert depth_steps.tolist() == [-1.0, -3.0]


def test_neighbor_pairs_refuse_pixels_outside_the_mask():
    """노드 번호 -1 은 nodes[-1] (마지막 노드)로 조용히 이어진다. 그 전에 멈춘다."""
    mask = np.ones((2, 2), bool)
    node_index = np.array([[0, 1], [2, -1]], np.int64)  # 마스크 안인데 번호가 없다
    with pytest.raises(AssertionError):
        split_mod._collect_neighbor_pairs(np.zeros((2, 2)), mask, node_index)



# ---------------------------------------------------------------------------
# split_region — 다른 도메인이 부르는 인터페이스 (C-2, L5-1)
# ---------------------------------------------------------------------------


def _two_region_scene(cut: int = 28):
    """영역 0 (왼쪽 2/3) 안에 깊이 계단이 있고, 영역 1 (오른쪽 1/3) 은 고르다."""
    depth, _ = two_slab(cut=cut)
    labels = np.zeros((H, W), np.int32)
    labels[:, 44:] = 1
    depth[:, 44:] = 0.5
    return labels, depth.astype(np.float32)


def test_split_region_splits_at_the_step_and_reports_cut_length():
    """영역 0 이 계단에서 둘로 갈리고, 절단선 길이는 그 선을 가로지르는 4-인접 쌍 수다."""
    labels, depth = _two_region_scene(cut=28)
    labels_before, depth_before = labels.copy(), depth.copy()
    got = split_region(labels, 0, depth)
    assert got is not None
    new_labels, cut_visible_len = got
    assert np.array_equal(labels, labels_before) and np.array_equal(depth, depth_before)
    assert new_labels.shape == labels.shape and new_labels.dtype == labels.dtype
    assert (new_labels[:, :28] == 0).all(), "가까운 쪽이 region_id 를 물려받는다"
    assert (new_labels[:, 28:44] == 2).all(), "먼 쪽은 N = 2 를 새로 받는다"
    assert np.array_equal(new_labels[:, 44:], labels[:, 44:]), "다른 영역은 그대로다"
    assert cut_visible_len == H  # 세로 절단선 하나 = 행마다 가로 쌍 하나
    _contract(new_labels)


def test_split_region_keeps_the_contract_with_several_far_pieces():
    """먼 쪽이 두 덩어리면 N, N+1 을 면적 큰 순으로 받고, 계약(4-연결 단일 성분)을 지킨다."""
    labels = np.zeros((H, W), np.int32)
    depth = np.full((H, W), 0.20, np.float32)
    depth[:30, 40:] = 0.80  # 720 px
    depth[50:, :20] = 0.80  # 280 px — 최소 면적(기본 400) 미만이면 흡수되므로 min 을 낮춘다
    got = split_region(labels, 0, depth, smooth_weight=1.0)
    assert got is not None  # 기본 min_region_area_px=400 에서 280 px 조각은 흡수된다
    new_labels, _ = got
    _contract(new_labels)
    assert new_labels.max() == 1 and (new_labels[50:, :20] == 0).all(), "280 px 는 흡수됐다"


def test_split_region_needs_a_real_depth_gap():
    """자른 두 쪽의 중앙값 깊이 차가 하한을 못 넘으면 자르지 않는다 (병합이 다시 합칠 두 영역)."""
    depth, _ = two_slab(near=0.50, far=0.53, noise=0.001)
    labels = np.zeros((H, W), np.int32)
    assert split_region(labels, 0, depth) is None  # 기본 하한 = 병합 τ 0.05
    assert split_region(labels, 0, depth, min_depth_gap=0.01) is not None


def test_split_region_returns_none_when_depth_is_flat():
    """깊이가 한 값이면 분할 불가 → None (호출 쪽은 병합으로 처리)."""
    labels = np.zeros((H, W), np.int32)
    labels[:, W // 2 :] = 1
    depth = np.full((H, W), 0.5, np.float32)
    assert split_region(labels, 0, depth) is None


def test_split_region_defaults_come_from_config():
    """smooth_weight 와 min_depth_gap 을 안 주면 config 값과 같은 결과다."""
    labels, depth = _two_region_scene()
    by_default = split_region(labels, 0, depth)
    explicit = split_region(
        labels,
        0,
        depth,
        smooth_weight=CFG.pixel.split_smooth_weight,
        min_depth_gap=CFG.pixel.split_min_depth_gap,
    )
    assert by_default is not None and explicit is not None
    assert np.array_equal(by_default[0], explicit[0]) and by_default[1] == explicit[1]


def test_split_region_rejects_bad_input():
    """모양, 자료형이 맞지 않거나 없는 region_id 면 ValueError 를 낸다."""
    labels = np.zeros((H, W), np.int32)
    depth = np.zeros((H, W), np.float32)
    with pytest.raises(ValueError):
        split_region(labels, 7, depth)  # 없는 영역
    with pytest.raises(ValueError):
        split_region(labels, 0, depth[:-1])  # 크기가 다르다
    with pytest.raises(ValueError):
        split_region(labels.astype(np.float32), 0, depth)  # 정수 라벨맵이 아니다
    scene_labels, scene_depth = _two_region_scene()
    with pytest.raises(ValueError):
        split_region(scene_labels, 0, scene_depth, smooth_weight=0.0)  # 평활항 무게 0


def test_cut_pairs_count_boundary_pixels_pairs():
    """절단선 길이 = 영역 안에서 라벨이 다른 4-인접 쌍 수. 영역 밖 경계는 세지 않는다."""
    labels = np.zeros((4, 6), np.int32)
    labels[:, 3:] = 1  # 세로 선: 4 쌍
    labels[2:, 3:] = 2  # 영역 1 안의 가로 선: 3 쌍 (영역 밖 경계는 안 센다)
    mask = labels != 0  # 영역 = 1 과 2
    assert split_mod._count_cut_pairs(labels, mask) == 3
    assert split_mod._count_cut_pairs(labels, np.ones_like(mask)) == 4 + 3


def _bled_rim_scene(rim_depth: float = 0.80):
    """안쪽은 왼쪽 0.30 · 오른쪽 0.40 인데 테두리 2 px 이 바깥 깊이로 번진 영역.

    영역 0 = 가운데 48×48, 영역 1 = 둘레 배경 (깊이 0.90). 정답 절단선은 x = 32 다.
    """
    labels = np.ones((H, W), np.int32)
    labels[8:56, 8:56] = 0
    depth = np.full((H, W), 0.90, np.float32)
    depth[8:56, 8:32] = 0.30
    depth[8:56, 32:56] = 0.40
    inner = np.zeros((H, W), bool)
    inner[10:54, 10:54] = True
    depth[(labels == 0) & ~inner] = rim_depth
    depth += np.random.default_rng(0).normal(0, 0.003, (H, W)).astype(np.float32)
    return labels, depth


def test_edge_band_finds_the_inner_step_despite_a_bled_rim():
    """번진 테두리가 대표값을 끌어가도 안쪽의 깊이 계단에서 자른다.

    가장자리를 믿으면 대표값이 (안쪽, 테두리) 로 잡혀 테두리만 떼어내려다 실패한다.
    가장자리 3 px 을 빼고 대표값을 잡으면 0.30 / 0.40 을 찾는다.
    """
    labels, depth = _bled_rim_scene()
    assert split_region(labels, 0, depth, edge_band_px=0) is None
    got = split_region(labels, 0, depth)  # 기본값 = boundary_band_px
    assert got is not None
    new_labels, _ = got
    assert (new_labels[12:52, 12:30] == 0).all(), "왼쪽(가까운 쪽)이 region_id 를 물려받는다"
    assert (new_labels[12:52, 34:52] == 2).all(), "오른쪽(먼 쪽)은 새 번호"
    _contract(new_labels)


def test_edge_band_rim_follows_the_inner_side_not_the_far_piece():
    """번진 테두리가 통째로 먼 쪽에 붙지 않는다 (PR #137 리뷰).

    자료항만 중립이면 평활항이 테두리 깊이(0.80)로 이웃을 골라 테두리 둘레 전체가 먼 쪽
    조각에 붙고 절단선이 132 px 이 됐다. 가장자리가 낀 쌍의 평활항도 깊이를 안 보게 하면
    테두리는 맞닿은 안쪽을 따라 반씩 갈리고, 절단선은 계단 x = 32 를 곧장 가로지른다.
    """
    labels, depth = _bled_rim_scene()
    new_labels, cut_visible_len = split_region(labels, 0, depth)
    region = labels == 0
    inner = np.zeros_like(region)
    inner[10:54, 10:54] = True
    rim = region & ~inner
    assert (new_labels[rim & (np.arange(W) < 32)] == 0).all(), "왼쪽 테두리는 가까운 쪽"
    assert (new_labels[rim & (np.arange(W) >= 32)] == 2).all(), "오른쪽 테두리는 먼 쪽"
    assert cut_visible_len == 48, "절단선은 x = 32 세로선 하나 (48 행)"


def test_edge_band_default_comes_from_config():
    """edge_band_px 를 안 주면 boundary_band_px 와 같은 결과다."""
    labels, depth = _bled_rim_scene()
    by_default = split_region(labels, 0, depth)
    explicit = split_region(labels, 0, depth, edge_band_px=CFG.pixel.boundary_band_px)
    assert by_default is not None and explicit is not None
    assert np.array_equal(by_default[0], explicit[0]) and by_default[1] == explicit[1]


def test_edge_band_skips_the_photo_frame():
    """사진 테두리는 번짐이 아니므로 가장자리가 아니다. 폭 0 이나 화면 전체 영역이면 없다."""
    mask = np.zeros((10, 10), bool)
    mask[:, :6] = True  # 왼쪽은 사진 테두리, 오른쪽만 다른 영역과 맞닿는다
    band = split_mod._edge_band(mask, 2)
    assert band[:, 4:6].all() and not band[:, :4].any()
    assert not split_mod._edge_band(mask, 0).any()
    assert not split_mod._edge_band(np.ones((10, 10), bool), 2).any()
    with pytest.raises(ValueError):
        split_mask(np.zeros((10, 10)), mask, smooth_weight=1.0, edge_band_px=-1)


def _thin_far_strip_scene(strip_px: int):
    """가까운 판(0.2) 위·오른쪽에 폭 ``strip_px`` 의 먼 ㄱ자 띠(0.8). 둘레는 다른 영역."""
    labels = np.ones((H, W), np.int32)
    labels[4:60, 4:60] = 0
    depth = np.full((H, W), 0.5, np.float32)
    depth[4:60, 4:60] = 0.2
    depth[4 : 4 + strip_px, 4:60] = 0.8
    depth[4:60, 60 - strip_px : 60] = 0.8
    depth += np.random.default_rng(1).normal(0, 0.003, (H, W)).astype(np.float32)
    return labels, depth


def test_split_region_rejects_a_piece_thinner_than_w_min_everywhere():
    """자른 조각이 통째로 w_min 보다 가늘면 자르지 않는다. 굵으면 자른다.

    5 px 띠는 화소 폭(4 px)은 넘어 파편 흡수를 피하지만 w_min(≈6.9 px)은 못 넘는다.
    일부만 가는 조각은 거부하지 않는다 — 그건 배정의 최소 폭 벌점 몫이다.
    """
    from paper_theater.config import is_tbd

    labels, depth = _thin_far_strip_scene(5)
    if is_tbd(CFG.optimization.min_sheet_width_mm):
        assert split_region(labels, 0, depth) is not None
        pytest.skip("w_min 이 아직 미정이라 통째로 가는 조각 검사는 하지 않는다")
    assert split_region(labels, 0, depth) is None
    labels, depth = _thin_far_strip_scene(12)
    got = split_region(labels, 0, depth)
    assert got is not None
    _contract(got[0])

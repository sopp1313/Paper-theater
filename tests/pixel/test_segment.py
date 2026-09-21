"""segment.py 후처리 테스트. SAM 없이 가짜 마스크로 SAM 의 버릇을 재현한다.

SAM 자동 마스크의 세 가지 버릇
  - 서로 겹친다
  - 이미지 전체를 덮지 않는다
  - 한 마스크가 여러 덩어리일 수 있다
그리고 공원 사진의 나뭇잎처럼, 큰 영역 안에 작은 구멍이 수없이 뚫린다.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.pixel.segment import (
    check_contract,
    components4,
    masks_to_labels,
    region_meta,
    save_preview,
)

H, W = 60, 80


def rect(r0, r1, c0, c1):
    m = np.zeros((H, W), bool)
    m[r0:r1, c0:c1] = True
    return m


def test_overlap_smaller_mask_wins():
    big = rect(0, 60, 0, 80)
    small = rect(20, 40, 20, 40)
    lab, _, st = masks_to_labels([small, big], (H, W), min_area=10)
    check_contract(lab)
    assert st.n_regions == 2
    assert lab[30, 30] != lab[5, 5], "겹친 곳에서 작은 마스크가 이겨야 한다"


def test_large_uncovered_area_becomes_its_own_region():
    """SAM 이 놓친 큰 영역은 흡수하지 않는다 — 진짜 영역일 가능성이 높다."""
    left = rect(0, 60, 0, 40)
    lab, filled, st = masks_to_labels([left], (H, W), min_area=10)
    check_contract(lab)
    assert st.n_regions == 2
    assert st.unassigned_ratio == pytest.approx(0.5)
    assert filled[:, 40:].all()


def test_small_gap_is_absorbed():
    a, b = rect(0, 60, 0, 40), rect(0, 60, 42, 80)  # 2px 틈
    lab, _, st = masks_to_labels([a, b], (H, W), min_area=200)
    check_contract(lab)
    assert st.n_regions == 2, "틈(120px)이 이웃에 흡수되어야 한다"


def test_split_mask_becomes_two_regions():
    """한 마스크가 두 덩어리면 두 영역이다 (4-연결 단일 성분 계약)."""
    base = rect(0, 60, 0, 80)
    two = rect(10, 25, 5, 25) | rect(35, 50, 50, 75)
    lab, _, st = masks_to_labels([base, two], (H, W), min_area=10)
    check_contract(lab)
    assert st.n_regions == 3
    assert lab[15, 10] != lab[40, 60]


def test_leaf_holes_are_absorbed_into_tree():
    """공원 사진 상황 — 나무 마스크에 작은 구멍이 수없이 뚫려 하늘이 비친다."""
    rng = np.random.default_rng(0)
    sky = rect(0, 60, 0, 80)
    tree = rect(5, 55, 15, 65)
    holes = rng.random((H, W)) < 0.15
    tree_holey = tree & ~holes
    lab, _, st = masks_to_labels([sky, tree_holey], (H, W), min_area=30)
    check_contract(lab)
    assert st.n_components_before > 50, "흡수 전에는 구멍마다 조각이어야 테스트가 의미 있다"
    assert st.n_regions == 2, f"하늘 + 나무 둘이어야 한다. 실제 {st.n_regions}"
    assert lab[30, 40] == lab[10, 20], "나무 안쪽 구멍이 나무에 흡수되어야 한다"


def test_labels_are_contiguous_and_deterministic():
    masks = [rect(0, 60, 0, 80), rect(5, 20, 5, 20), rect(30, 55, 40, 75)]
    a, _, _ = masks_to_labels(masks, (H, W), min_area=10)
    b, _, _ = masks_to_labels(list(reversed(masks)), (H, W), min_area=10)
    check_contract(a)
    assert set(np.unique(a)) == set(range(a.max() + 1))
    assert (a == b).all(), "마스크 순서가 달라도 결과가 같아야 한다"


def test_check_contract_catches_violations():
    ok = np.zeros((4, 4), np.int32)
    ok[:, 2:] = 1
    check_contract(ok)
    split = ok.copy()
    split[0, 0] = 1  # 1 이 두 덩어리
    with pytest.raises(AssertionError):
        check_contract(split)
    gap = ok.copy()
    gap[:, 2:] = 2  # 1 이 빠짐
    with pytest.raises(AssertionError):
        check_contract(gap)
    with pytest.raises(AssertionError):
        check_contract(ok.astype(np.int64))


def test_toy_fixture_roundtrip():
    """합성 표본의 라벨을 마스크로 되먹이면 같은 7 영역이 나와야 한다."""
    fx = Path(__file__).resolve().parents[1] / "fixtures" / "toy_labels.npy"
    if not fx.exists():
        pytest.skip("합성 표본이 없다 (feat/pixel-toy-fixture 브랜치)")
    toy = np.load(fx)
    masks = [toy == i for i in range(toy.max() + 1)]
    # 표본은 64x64 축척이라 작업 해상도(장변 1024) 기준인 폭 규칙을 끈다
    lab, _, st = masks_to_labels(masks, toy.shape, min_area=10, min_width=1)
    check_contract(lab)
    assert st.n_regions == 7
    n_toy, _ = components4(toy)
    assert n_toy == 7


def test_region_meta_fields():
    lab = np.zeros((10, 10), np.int32)
    lab[:, 5:] = 1
    depth = np.tile(np.linspace(0, 1, 10, dtype=np.float32), (10, 1))
    regs = region_meta(lab, depth=depth)
    assert [r["id"] for r in regs] == [0, 1]
    assert regs[0]["area_px"] == 50
    assert regs[0]["bbox_px"] == [0, 0, 5, 10]
    assert regs[0]["touches_image_border"]
    assert regs[0]["depth_median"] < regs[1]["depth_median"], "오른쪽이 더 멀다"


def test_thin_strip_is_absorbed_even_if_area_is_large():
    """사진 위 가장자리 2줄짜리 띠 — 면적은 기준을 넘어도 흡수되어야 한다.

    p001_landscape_own 첫 실행에서 실제로 나온 경우다 (1024x2 = 2048px).
    """
    sky = rect(2, 60, 0, 80)  # 맨 위 2줄을 안 덮었다
    lab, _, st = masks_to_labels([sky], (H, W), min_area=100, min_width=4)
    check_contract(lab)
    assert st.n_regions == 1, f"띠(160px)가 하늘에 흡수되어야 한다. 실제 {st.n_regions}"


def test_thick_region_is_not_absorbed_by_width_rule():
    a, b = rect(0, 60, 0, 40), rect(0, 60, 40, 80)
    _, _, st = masks_to_labels([a, b], (H, W), min_area=10, min_width=4)
    assert st.n_regions == 2


def test_save_preview_follows_label_size(tmp_path):
    """미리보기는 설정값이 아니라 라벨맵 크기를 따른다 (PR #21 리뷰)."""
    Image = pytest.importorskip("PIL.Image")

    img = np.zeros((300, 200, 3), np.uint8)
    labels = np.zeros((60, 40), np.int32)
    labels[:, 20:] = 1
    save_preview(img, labels, tmp_path / "p.png")
    assert Image.open(tmp_path / "p.png").size == (40 * 2 + 8, 60)


def test_region_meta_rejects_depth_size_mismatch():
    """깊이맵이 라벨맵과 크기가 다르면 잘못된 화소로 통계를 내지 않고 멈춘다."""
    labels = np.zeros((10, 12), np.int32)
    with pytest.raises(ValueError):
        region_meta(labels, depth=np.zeros((20, 24), np.float32))

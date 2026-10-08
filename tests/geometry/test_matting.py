"""J4-3: 매팅 파이프라인 — trimap → 타일 매팅 → 알파 임계 / 라벨맵 argmax."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from paper_theater.geometry.matting import (
    _restore_contract,
    estimate_alpha,
    estimate_alpha_tiled,
    make_trimap,
    matte_labels,
    matte_mask,
)
from paper_theater.pixel.segment import check_contract

FIXTURES = Path(__file__).resolve().parent.parent / "fixtures"
SIZE = 96


def circle(r: float, cy: float = SIZE / 2, cx: float = SIZE / 2) -> np.ndarray:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    return (yy - cy) ** 2 + (xx - cx) ** 2 <= r**2


def paint(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """영역마다 다른 색 + 약한 잡음. uint8."""
    rng = np.random.default_rng(seed)
    colors = rng.uniform(0.05, 0.95, (int(labels.max()) + 1, 3))
    img = colors[labels] + rng.normal(0, 0.02, (*labels.shape, 3))
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / (a | b).sum())


# ---------------------------------------------------------------------------
# trimap
# ---------------------------------------------------------------------------


def test_trimap_does_not_erode_at_image_border():
    """가장자리에 닿은 영역(하늘)은 가장자리 둘레가 전경이어야 한다."""
    mask = np.zeros((SIZE, SIZE), bool)
    mask[:40] = True
    tri = make_trimap(mask, band=4)
    assert (tri[0] == 1.0).all()
    assert (tri[:, 0][:36] == 1.0).all()
    assert (tri[36:44] == 0.5).all()


# ---------------------------------------------------------------------------
# 타일 매팅
# ---------------------------------------------------------------------------


def test_tiled_matches_single_solve():
    truth = circle(30)
    img = paint(truth.astype(np.int32)).astype(np.float64) / 255
    tri = make_trimap(truth)
    whole = estimate_alpha(img, tri) >= 0.5
    tiled = estimate_alpha_tiled(img, tri, tile=24) >= 0.5
    assert iou(whole, tiled) > 0.99


def test_tiled_fills_tiles_with_one_side_only():
    """크롭에 전경이 없는 타일은 pymatting 이 오류를 내므로 상수해로 채운다."""
    tri = np.zeros((SIZE, SIZE))
    tri[:, :4] = 0.5  # 전경이 어디에도 없다
    alpha = estimate_alpha_tiled(np.zeros((SIZE, SIZE, 3)), tri, tile=16, margin=2)
    assert (alpha == 0.0).all()


# ---------------------------------------------------------------------------
# 마스크 하나
# ---------------------------------------------------------------------------


def test_matte_mask_snaps_shifted_mask_to_color_edge():
    """SAM 마스크가 4 px 어긋나도 사진 색 경계로 돌아온다."""
    truth = circle(30)
    img = paint(truth.astype(np.int32))
    sam = circle(30, cx=SIZE / 2 + 4)
    res = matte_mask(img, sam, band=6)
    assert res.status == "matted"
    assert iou(res.mask, truth) > 0.97 > iou(sam, truth)


def test_matte_mask_keeps_thin_mask():
    mask = np.zeros((SIZE, SIZE), bool)
    mask[40:43, 10:80] = True  # 폭 3 px — 침식하면 사라진다
    res = matte_mask(paint(mask.astype(np.int32)), mask, band=4)
    assert res.status == "no_fg"
    assert (res.mask == mask).all()


def test_matte_mask_rejects_shape_mismatch():
    with pytest.raises(ValueError):
        matte_mask(np.zeros((10, 10, 3)), np.zeros((10, 11), bool))


# ---------------------------------------------------------------------------
# 라벨맵 전체
# ---------------------------------------------------------------------------


def shifted(labels: np.ndarray, dx: int) -> np.ndarray:
    """라벨맵을 오른쪽으로 dx px 민다 (왼쪽 가장자리는 복제). SAM 경계 어긋남 흉내."""
    cols = np.clip(np.arange(labels.shape[1]) - dx, 0, None)
    return labels[:, cols]


def test_matte_labels_recovers_toy_boundaries():
    truth = np.load(FIXTURES / "toy_labels.npy")
    img = paint(truth)
    sam = shifted(truth, 2)
    check_contract(sam)
    before = sam.copy()

    res = matte_labels(img, sam, band=3, tile=24)

    check_contract(res.labels)
    assert set(np.unique(res.labels)) == set(np.unique(truth))
    assert (res.labels == truth).mean() > (sam == truth).mean()
    assert (res.labels == truth).mean() > 0.99
    assert (sam == before).all()  # 입력은 그대로
    assert set(res.status) == set(range(int(truth.max()) + 1))


def test_matte_labels_protects_unmatted_regions():
    labels = np.zeros((SIZE, SIZE), np.int32)
    labels[:, 48:] = 1
    labels[40:42, 10:40] = 2  # 폭 2 px — 매팅 못 함
    img = paint(labels)
    res = matte_labels(img, labels, band=4, tile=32)
    assert res.status[2] == "no_fg"
    assert ((res.labels == 2) == (labels == 2)).all()


def test_matte_labels_single_region_is_unchanged():
    labels = np.zeros((20, 20), np.int32)
    res = matte_labels(np.zeros((20, 20, 3), np.uint8), labels)
    assert res.status == {0: "no_unknown"}  # 가장자리는 경계가 아니라 미정 띠가 없다
    assert (res.labels == labels).all()


def test_restore_contract_undoes_only_the_island():
    original = np.zeros((10, 10), np.int32)
    original[:, 5:] = 1
    refined = original.copy()
    refined[2, 1] = 1  # 1 의 섬 — 4-연결이 깨진다
    refined[5, 5] = 0  # 0 이 정상적으로 넓어진 것 — 남아야 한다
    out, reverted = _restore_contract(original, refined)
    check_contract(out)
    assert reverted == []
    assert out[2, 1] == 0 and out[5, 5] == 0


def test_restore_contract_reconnects_cut_neck():
    original = np.zeros((10, 10), np.int32)
    original[:, 5:] = 1
    original[2, 2:5] = 1  # 1 의 가는 팔
    refined = original.copy()
    refined[2, 4] = (
        0  # 0 이 목을 가져가 팔 (2, 2..3) 이 떨어진다 — 팔은 바뀌지 않은 화소
    )
    out, reverted = _restore_contract(original, refined)
    check_contract(out)
    assert reverted == []
    assert (out == original).all()


def test_restore_contract_brings_back_vanished_region():
    original = np.zeros((10, 10), np.int32)
    original[:, 5:] = 1
    original[4:6, 2:4] = 2
    refined = original.copy()
    refined[refined == 2] = 0  # 2 가 통째로 먹혔다
    out, reverted = _restore_contract(original, refined)
    check_contract(out)
    assert reverted == [2]
    assert (out == original).all()


def test_restore_contract_keeps_valid_changes():
    original = np.zeros((10, 10), np.int32)
    original[:, 5:] = 1
    refined = original.copy()
    refined[:, 5] = 0  # 경계가 한 칸 밀렸을 뿐
    out, reverted = _restore_contract(original, refined)
    assert reverted == []
    assert (out == refined).all()

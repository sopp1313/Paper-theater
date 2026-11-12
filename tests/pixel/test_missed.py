"""pixel/missed.py — SAM 없이 가짜 마스크 · 가짜 예측으로 놓친 화소 처리를 본다 (#172)."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.pixel.missed import (
    fill_by_depth,
    paint_masks,
    refine_missed,
    reprompt_missed,
)
from paper_theater.pixel.segment import check_contract, masks_to_labels

H, W = 60, 90


def rect(r0, r1, c0, c1):
    m = np.zeros((H, W), bool)
    m[r0:r1, c0:c1] = True
    return m


def _scene():
    """왼쪽 가까운 물체 (깊이 0.1), 오른쪽 먼 배경 (0.8). 가운데 세로 띠와 위 가로 띠는 SAM 이 놓쳤다.

    가운데 띠의 왼쪽 반은 물체와 같은 깊이 (목처럼 앞쪽), 오른쪽 반은 배경 깊이다.
    위 띠는 물체 · 배경과 모두 깊이가 먼 하늘 (1.0 근처라 배경과도 0.2 차).
    """
    near, far = rect(10, H, 0, 40), rect(10, H, 50, W)
    d = np.full((H, W), 0.8, np.float32)
    d[:, :45] = 0.1
    d[:10, :] = 1.0
    return [near, far], d


def test_fill_by_depth_follows_depth_not_one_blob():
    masks, d = _scene()
    out, left = fill_by_depth(masks, d, tau=0.05)
    lab = paint_masks(out, (H, W))
    assert (lab >= 0).all()  # 반환 마스크가 사진을 다 덮는다
    near_id, far_id = lab[30, 10], lab[30, 70]
    assert (lab[10:, 40:45] == near_id).all()  # 앞쪽 깊이 틈 → 가까운 물체
    assert (lab[10:, 45:50] == far_id).all()  # 먼 깊이 틈 → 배경
    sky = lab[:10, :]
    assert (sky != near_id).all() and (
        sky != far_id
    ).all()  # 어느 이웃과도 멀면 새 영역
    assert left == pytest.approx(10 * W / (H * W))


def test_fill_by_depth_masks_do_not_overlap_and_pass_contract():
    masks, d = _scene()
    out, _ = fill_by_depth(masks, d)
    assert int(np.sum(out, axis=0).max()) == 1
    labels, _, _ = masks_to_labels(out, (H, W))
    check_contract(labels)


def test_reprompt_keeps_only_masks_mostly_on_missed_pixels():
    near, far = rect(0, H, 0, 30), rect(
        0, H, 50, W
    )  # 가운데 20 px 띠를 놓쳤다 (격자 점이 들어갈 폭)
    gap = rect(0, H, 30, 50)

    def predict(x, y):
        # 첫째: 띠만 덮음 (보탠다), 둘째: 띠 + 이미 잡힌 물체 (대부분 기존 화소라 버린다), 셋째: 점수 낮음
        return np.stack([gap, gap | near, gap]), np.array([0.95, 0.99, 0.5])

    added, n_seeds = reprompt_missed(
        np.zeros((H, W, 3), np.uint8), [near, far], predict=predict
    )
    assert n_seeds > 0
    assert len(added) == 1  # 같은 마스크가 여러 점에서 나와도 겹침 걸러서 하나
    assert np.array_equal(added[0], gap)


def test_reprompt_skips_thin_gaps():
    """윤곽선 같은 가는 틈에는 점을 찍지 않는다."""
    masks, _ = (
        _scene()
    )  # 가운데 틈 폭 10 px, 위 띠 높이 10 px — 안쪽 반지름이 6 px 에 못 미친다

    def predict(x, y):
        raise AssertionError("가는 틈에 재질문했다")

    added, n_seeds = reprompt_missed(
        np.zeros((H, W, 3), np.uint8), masks, predict=predict
    )
    assert (added, n_seeds) == ([], 0)


def test_refine_missed_records_stats_and_checks_shape():
    masks, d = _scene()

    def predict(x, y):
        return np.zeros((0, H, W), bool), np.zeros(0)

    _out, st = refine_missed(np.zeros((H, W, 3), np.uint8), masks, d, predict=predict)
    assert st.unassigned_before == pytest.approx(st.unassigned_after_reprompt)
    assert st.unassigned_after_fill < st.unassigned_before
    assert st.n_added == 0
    with pytest.raises(ValueError):
        refine_missed(np.zeros((H, W, 3), np.uint8), masks, d[:-1], predict=predict)


def test_segment_image_fill_missed_needs_depth(tmp_path):
    from PIL import Image

    from paper_theater.pixel.segment import segment_image

    p = tmp_path / "x.png"
    Image.fromarray(np.zeros((H, W, 3), np.uint8)).save(p)
    with pytest.raises(ValueError, match="depth"):
        segment_image(p, fill_missed=True)  # SAM 을 부르기 전에 멈춘다

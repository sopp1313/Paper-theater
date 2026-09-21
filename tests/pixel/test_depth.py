"""depth.py 테스트. 모델 없이 방향 변환과 업샘플만 검증한다."""

from __future__ import annotations

import json

import numpy as np
import pytest

from paper_theater.pixel.depth import (
    UPSAMPLE_METHODS,
    attach_depth_to_regions,
    edge_sharpness,
    normalize_far,
    upsample,
)


def test_normalize_far_flips_disparity():
    raw = np.array([[10.0, 5.0, 0.0]])  # 원출력: 왼쪽이 가장 가깝다
    d = normalize_far(raw, raw_larger_is_near=True)
    assert d.dtype == np.float32
    assert d.min() == 0.0 and d.max() == 1.0
    assert d[0, 0] == 0.0 and d[0, 2] == 1.0, "가까운 쪽이 0, 먼 쪽이 1"


def test_normalize_far_keeps_depth_direction():
    raw = np.array([[0.0, 5.0, 10.0]])
    d = normalize_far(raw, raw_larger_is_near=False)
    assert d[0, 0] == 0.0 and d[0, 2] == 1.0


def test_normalize_far_flat_input():
    assert (normalize_far(np.full((3, 3), 7.0)) == 0).all()


def _step_scene(h=64, w=96):
    """왼쪽 절반은 가깝고 어두움, 오른쪽 절반은 멀고 밝음. 경계는 x=48."""
    img = np.zeros((h, w, 3), np.uint8)
    img[:, 48:] = 220
    low = np.zeros((h // 4, w // 4), np.float32)
    low[:, 12:] = 1.0
    labels = np.zeros((h, w), np.int32)
    labels[:, 48:] = 1
    return img, low, labels


@pytest.mark.parametrize("method", UPSAMPLE_METHODS)
def test_upsample_shape_and_range(method):
    img, low, _ = _step_scene()
    d = upsample(low, img, method)
    assert d.shape == img.shape[:2] and d.dtype == np.float32
    assert d.min() >= 0.0 and d.max() <= 1.0


def test_guided_filter_survives_gray_guide():
    """R=G=B 인 guide 는 RGB 공분산이 특이해 eps 가 작으면 guidedFilter 가 망가진다.

    _step_scene 의 guide 가 정확히 그 경우다. 이 테스트가 깨지면
    config.guided_filter_eps 를 누가 너무 작게 바꾼 것이다.
    """
    img, low, labels = _step_scene()
    g = edge_sharpness(upsample(low, img, "guided_filter"), labels)
    n = edge_sharpness(upsample(low, img, "naive_blur"), labels)
    assert g > n, f"guided {g:.2f} 가 naive {n:.2f} 보다 선명해야 한다"


def test_unknown_method():
    img, low, _ = _step_scene()
    with pytest.raises(ValueError):
        upsample(low, img, "bicubic")


def test_attach_depth_to_regions(tmp_path):
    labels = np.zeros((4, 6), np.int32)
    labels[:, 3:] = 1
    np.save(tmp_path / "labels.npy", labels)
    (tmp_path / "regions.json").write_text(
        json.dumps({"regions": [{"id": 0}, {"id": 1}]}), encoding="utf-8"
    )
    depth = np.tile(np.linspace(0, 1, 6, dtype=np.float32), (4, 1))
    assert attach_depth_to_regions(tmp_path, depth) == 2
    doc = json.loads((tmp_path / "regions.json").read_text(encoding="utf-8"))
    assert doc["depth_attached"] is True
    assert doc["regions"][0]["depth_median"] < doc["regions"][1]["depth_median"]


def test_attach_depth_skips_without_segment(tmp_path):
    assert attach_depth_to_regions(tmp_path, np.zeros((2, 2), np.float32)) is None


def test_attach_depth_rejects_size_mismatch(tmp_path):
    np.save(tmp_path / "labels.npy", np.zeros((4, 4), np.int32))
    (tmp_path / "regions.json").write_text('{"regions": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        attach_depth_to_regions(tmp_path, np.zeros((5, 5), np.float32))

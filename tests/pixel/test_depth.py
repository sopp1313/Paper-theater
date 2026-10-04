"""depth.py 테스트. 모델 없이 방향 변환과 업샘플만 검증한다."""

from __future__ import annotations

import json

import numpy as np
import pytest

from paper_theater.pixel.depth import (
    UPSAMPLE_METHODS,
    DepthResult,
    apply_variant,
    estimate_uncertainty,
    guided_radius,
    normalize_far,
    region_depth_stats,
    save_depth,
    sharpness_stats,
    undo_variant,
    upsample,
)


def test_normalize_far_flips_disparity():
    raw = np.array([[10.0, 5.0, 0.0]])  # 원출력: 왼쪽이 가장 가깝다
    d = normalize_far(raw, raw_larger_is_near=True, mode="linear", clip=(0, 100))
    assert d.dtype == np.float32
    assert d.min() == 0.0 and d.max() == 1.0
    assert d[0, 0] == 0.0 and d[0, 2] == 1.0, "가까운 쪽이 0, 먼 쪽이 1"


def test_normalize_far_keeps_depth_direction():
    raw = np.array([[0.0, 5.0, 10.0]])
    d = normalize_far(raw, raw_larger_is_near=False, mode="linear", clip=(0, 100))
    assert d[0, 0] == 0.0 and d[0, 2] == 1.0


@pytest.mark.parametrize("near", [True, False])
def test_log_normalization_keeps_order(near):
    rng = np.random.default_rng(0)
    raw = rng.random((20, 20)) * 5
    d = normalize_far(raw, raw_larger_is_near=near, mode="log", clip=(0, 100))
    order = np.argsort(raw.ravel())
    dd = d.ravel()[order]
    assert (np.diff(dd) <= 1e-6).all() if near else (np.diff(dd) >= -1e-6).all()
    assert d.min() == 0.0 and d.max() == 1.0


def test_log_spreads_far_scene_that_linear_squashes():
    """p001 에서 실제로 겪은 문제 — 가까운 물체 하나 때문에 먼 쪽이 뭉개진다."""
    far_scene = np.linspace(0.2, 1.0, 900)  # 시차 작음 = 멀다
    near_bush = np.full(100, 6.0)  # 시차 큼 = 아주 가깝다
    raw = np.r_[far_scene, near_bush].reshape(10, 100)
    lin = normalize_far(raw, mode="linear", clip=(0, 100)).ravel()[:900]
    log = normalize_far(raw, mode="log", clip=(0, 100)).ravel()[:900]
    assert np.ptp(lin) < 0.2, "선형이면 먼 쪽 900화소가 좁은 구간에 몰린다"
    assert np.ptp(log) > 0.4, "로그는 먼 쪽을 넓게 편다"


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


def test_guided_radius_follows_upsample_ratio():
    """반경이 배율보다 크면 키우는 것보다 뭉개는 게 많다 (p001 에서 실제로 겪음)."""
    assert guided_radius(518, 709) == 2
    assert guided_radius(180, 720) == 4


def test_guided_filter_survives_gray_guide():
    """R=G=B 인 guide 는 RGB 공분산이 특이해 eps 가 작으면 guidedFilter 가 망가진다.

    _step_scene 의 guide 가 정확히 그 경우다. 이 테스트가 깨지면
    config.guided_filter_eps 를 누가 너무 작게 바꾼 것이다.
    """
    img, low, labels = _step_scene()
    g = sharpness_stats(upsample(low, img, "guided_filter"), labels)["edge"]
    n = sharpness_stats(upsample(low, img, "naive_blur"), labels)["edge"]
    assert g > n, f"guided 경계 {g:.4f} 가 naive {n:.4f} 보다 커야 한다"


def test_unknown_method():
    img, low, _ = _step_scene()
    with pytest.raises(ValueError):
        upsample(low, img, "bicubic")


def test_upsample_uses_resolved_guided_radius(monkeypatch):
    """upsample 이 config 값(0)이 아니라 배율로 계산한 반경을 실제로 넘기는지 (PR #22 리뷰)."""
    import cv2

    seen = {}
    real = cv2.ximgproc.guidedFilter

    def spy(**kw):
        seen["radius"] = kw["radius"]
        return real(**kw)

    monkeypatch.setattr(cv2.ximgproc, "guidedFilter", spy)
    low = np.random.default_rng(0).random((50, 40)).astype(np.float32)
    img = np.zeros((200, 160, 3), np.uint8)
    upsample(low, img, "guided_filter")
    assert seen["radius"] == guided_radius(50, 200) == 4


def test_region_depth_stats():
    labels = np.zeros((4, 6), np.int32)
    labels[:, 3:] = 1
    depth = np.tile(np.linspace(0, 1, 6, dtype=np.float32), (4, 1))
    regs = region_depth_stats(labels, depth)
    assert [r["id"] for r in regs] == [0, 1]
    assert regs[0]["depth_median"] < regs[1]["depth_median"]


def test_region_depth_stats_rejects_size_mismatch():
    with pytest.raises(ValueError):
        region_depth_stats(np.zeros((4, 4), np.int32), np.zeros((5, 5), np.float32))


def test_save_depth_keeps_segment_file_untouched(tmp_path):
    """깊이 통계는 depth.json 에 들어가고 regions.json 은 그대로다 (README 파일 소유 규칙)."""
    labels = np.zeros((4, 6), np.int32)
    labels[:, 3:] = 1
    reg_p = tmp_path / "regions.json"
    reg_p.write_text('{"regions": [{"id": 0}, {"id": 1}]}', encoding="utf-8")
    before = reg_p.read_bytes()
    depth = np.tile(np.linspace(0, 1, 6, dtype=np.float32), (4, 1))
    res = DepthResult("t", depth, np.zeros((4, 6, 3), np.uint8), depth, {"image_id": "t"})
    save_depth(res, tmp_path, regions=region_depth_stats(labels, depth))
    doc = json.loads((tmp_path / "depth.json").read_text(encoding="utf-8"))
    assert [r["id"] for r in doc["regions"]] == [0, 1]
    assert reg_p.read_bytes() == before


# ---------------------------------------------------------------------------
# 불확실도 (L4-1) — 모델 없이. infer_raw 를 가짜로 바꿔 계산 경로만 본다
# ---------------------------------------------------------------------------


def _img(h=24, w=32, seed=0):
    """무작위 RGB 사진."""
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def test_variant_hflip_roundtrip():
    """좌우 반전은 적용 후 되돌리면 원래대로 돌아온다."""
    img = _img()
    assert np.array_equal(apply_variant(img, "hflip"), img[:, ::-1])
    raw = np.arange(12, dtype=np.float32).reshape(3, 4)
    assert np.array_equal(undo_variant(undo_variant(raw, "hflip"), "hflip"), raw)
    assert np.array_equal(undo_variant(raw, "gamma_0.85"), raw)  # 기하가 안 바뀐다
    assert np.array_equal(undo_variant(raw, "identity"), raw)


def test_variant_gamma_darkens_or_brightens_and_keeps_input():
    """감마 변환은 밝기만 바꾸고 입력 배열을 바꾸지 않는다."""
    img = _img()
    before = img.copy()
    dark, bright = apply_variant(img, "gamma_1.15"), apply_variant(img, "gamma_0.85")
    assert dark.dtype == np.uint8 and dark.shape == img.shape
    assert dark.mean() < img.mean() < bright.mean()
    assert np.array_equal(img, before)
    assert apply_variant(img, "identity") is not img


@pytest.mark.parametrize("name", ["vflip", "gamma_", "gamma_x", "gamma_-1", "gamma_0"])
def test_variant_rejects_unknown(name):
    """모르는 변환 이름은 ValueError 를 낸다."""
    with pytest.raises(ValueError):
        apply_variant(_img(), name)
    with pytest.raises(ValueError):
        undo_variant(np.zeros((2, 2), np.float32), name)


def _fake_model(monkeypatch, fn):
    """실제 모델 대신 주어진 함수를 추론으로 쓰게 하고, 호출 횟수를 센다."""
    from paper_theater.pixel import depth as depth_mod

    calls = []

    def fake(img_rgb):
        """호출을 세고 대체 함수의 결과를 돌려준다."""
        calls.append(img_rgb.copy())
        return fn(img_rgb).astype(np.float32)

    monkeypatch.setattr(depth_mod, "infer_raw", fake)
    return calls


def test_uncertainty_is_zero_when_model_ignores_variants(monkeypatch):
    """모델이 변환에 반응하지 않으면 불확실도는 0 이다."""
    # 입력과 무관하게 같은 좌우 대칭 장면을 내는 모델 → 변환해도 깊이가 같다 → 0
    scene = np.tile(np.abs(np.arange(16) - 7.5)[None, :], (12, 1)) + 1.0
    calls = _fake_model(monkeypatch, lambda img: scene)
    img = _img()
    u = estimate_uncertainty(img, method="naive_blur")
    assert u.shape == img.shape[:2] and u.dtype == np.float32
    assert np.allclose(u, 0.0, atol=1e-6)
    assert len(calls) == 4, "변환 수만큼 추론한다"


def test_uncertainty_positive_when_variants_disagree_and_base_raw_saves_one_call(monkeypatch):
    """변환마다 결과가 다르면 불확실도가 양수이고, base_raw 를 주면 추론이 한 번 준다."""
    # 밝기에 따라 한쪽 절반의 깊이가 바뀌는 모델 → gamma 변환에서 흔들린다
    def model(img):
        """사진 평균 밝기에 따라 달라지는 가짜 깊이."""
        raw = np.ones((12, 16))
        raw[:, 8:] += img.mean() / 255.0 * 5
        raw[0, 0] = 0.0  # 범위가 0 이 되지 않게
        return raw

    calls = _fake_model(monkeypatch, model)
    img = _img()
    base = model(img).astype(np.float32)
    u = estimate_uncertainty(img, method="naive_blur", base_raw=base)
    assert len(calls) == 3, "identity 는 base_raw 를 쓴다"
    assert np.isfinite(u).all() and u.min() >= 0.0
    assert u.max() > 0.0


def test_uncertainty_needs_two_variants(monkeypatch):
    """변환이 둘 미만이면 ValueError 를 낸다."""
    _fake_model(monkeypatch, lambda img: np.ones((4, 4)))
    with pytest.raises(ValueError):
        estimate_uncertainty(_img(), method="naive_blur", variants=("identity",))


def test_save_depth_writes_uncertainty_only_when_measured(tmp_path):
    """불확실도를 잰 경우에만 npz 에 uncertainty 키를 쓴다."""
    depth = np.linspace(0, 1, 24, dtype=np.float32).reshape(4, 6)
    img = np.zeros((4, 6, 3), np.uint8)
    save_depth(DepthResult("a", depth, img, depth, {"image_id": "a"}), tmp_path / "a")
    assert "uncertainty" not in np.load(tmp_path / "a" / "depth.npz").files
    unc = np.full((4, 6), 0.01, np.float32)
    save_depth(DepthResult("b", depth, img, depth, {"image_id": "b"}, unc), tmp_path / "b")
    z = np.load(tmp_path / "b" / "depth.npz")
    assert np.array_equal(z["uncertainty"], unc)
    assert z["uncertainty"].dtype == np.float32


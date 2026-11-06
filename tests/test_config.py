"""상수 정본의 유도값 검사.

docs/constants.md 에 적힌 숫자와 코드가 어긋나지 않게 고정한다.
"""

from __future__ import annotations

import math

import pytest

from paper_theater import config as config_module
from paper_theater.config import Config, is_tbd

# 기본값 검사는 PT_* 환경변수와 무관해야 한다. 전역 CFG 대신 기본 Config 를 쓴다
CFG = Config()


def test_pixel_scale():
    assert CFG.s_mm_per_px == pytest.approx(148.0 / 1024)
    assert CFG.s_mm_per_px == pytest.approx(0.14453, abs=1e-5)


def test_theta_is_20_degrees():
    """0-19에서 확정. 바꿀 때 docs/constants.md 를 함께 고친다."""
    assert CFG.viewing.theta_deg == 20.0


def test_nonadjacent_radius_matches_docs():
    """T_mm·tanθ/s = 126 px, 이미지 폭의 12.3 %. docs/constants.md 표의 값."""
    r = CFG.nonadjacent_radius_px
    assert r == pytest.approx(126.0, abs=1.0)
    assert r / CFG.output.long_side_px == pytest.approx(0.123, abs=0.002)


@pytest.mark.parametrize(
    "theta_deg,expected_px",
    [(15.0, 93.0), (20.0, 126.0), (30.0, 200.0)],
)
def test_radius_table_in_docs_is_correct(theta_deg, expected_px):
    """docs/constants.md 의 θ 비교표를 검증한다."""
    r = CFG.output.T_mm * math.tan(math.radians(theta_deg)) / CFG.s_mm_per_px
    assert r == pytest.approx(expected_px, abs=1.5)


def test_inpaint_band_equals_nonadjacent_radius():
    """제안서 4절의 최대 띠 폭과 2.3의 검사 반경은 같은 식이다."""
    assert CFG.max_exposure_band_px == CFG.nonadjacent_radius_px


def test_tbd_constants_raise_on_arithmetic():
    """미정 상수는 그럴듯한 기본값이 아니라 예외여야 한다."""
    e = CFG.placement.allowed_exposure_mm2
    assert is_tbd(e)
    with pytest.raises(NotImplementedError):
        _ = e * 2.0
    with pytest.raises(NotImplementedError):
        _ = float(e)


def test_merge_tau_decided():
    """τ 는 0.05 로 확정했다 (2026-10-28). 주석 · fixtures/v1 이 이 값의 라벨맵에 고정돼 있다."""
    assert CFG.pixel.merge_depth_range_tau == pytest.approx(0.05)
    assert CFG.pixel.split_min_depth_gap == pytest.approx(
        CFG.pixel.merge_depth_range_tau
    )
    assert CFG.pixel.merge_depth_range_tau in CFG.pixel.merge_tau_sweep


def test_known_tbd_set():
    """아직 확정되지 않은 상수 목록이 줄어들지 않았는지 본다.

    값이 정해지면 이 테스트가 깨진다. 깨지는 것이 목적이다 — docs/constants.md
    의 미정 표를 함께 고치라는 신호다.
    """
    pending = {
        CFG.placement.allowed_exposure_mm2,
    }
    names = {t.name for t in pending if is_tbd(t)}
    assert names == {
        "allowed_exposure_mm2",
    }


def test_min_sheet_width_decided_in_mm():
    """w_min 은 mm 로 저장하고 (1 mm, 다리 실험) 쓸 때 px 로 바꾼다."""
    assert CFG.optimization.min_sheet_width_mm == pytest.approx(1.0)
    assert CFG.w_min_px == pytest.approx(1.0 / CFG.s_mm_per_px)
    assert 6.9 < CFG.w_min_px < 7.0  # 6.92 px — 정수 화소로는 7 px 부터 통과


def test_sheet_thickness_and_slot_width():
    """종이 두께 0.24 mm 실측 (2026-10-13). 슬롯 폭 = 두께 + 여유 0.5 = 0.74 mm."""
    assert CFG.assembly.sheet_thickness_mm == pytest.approx(0.24)
    slot = CFG.assembly.sheet_thickness_mm + CFG.placement.slot_clearance_mm
    assert slot == pytest.approx(0.74)
    # 이웃 슬롯 사이에 재료가 남는다
    assert slot + CFG.optimization.min_sheet_width_mm < CFG.output.g_min_mm


def test_fill_confidence_tau_c_decided_in_mm():
    """τ_c 는 mm 로 저장하고 (1.44 mm) 쓸 때 px 로 바꾼다."""
    assert CFG.placement.fill_confidence_tau_c_mm == pytest.approx(1.44)
    assert CFG.fill_confidence_tau_c_px == pytest.approx(1.44 / CFG.s_mm_per_px)


def test_depth_uncertainty_method_decided():
    """L2-1a (2026-10-04): 입력 변환 추론의 표준편차로 확정. 근거는 docs/constants.md."""
    assert CFG.pixel.depth_uncertainty_method == "tta_std"
    assert CFG.pixel.depth_uncertainty_variants[0] == "identity"
    assert len(CFG.pixel.depth_uncertainty_variants) >= 3


def test_potrace_backend_decided():
    """0-11e = 정아람 J1-9 (2026-10-13): potracer. 근거는 docs/constants.md."""
    assert CFG.models.potrace_backend == "potracer"
    import potrace  # noqa: F401  potracer 의 모듈 이름


def test_potrace_turdsize_is_w_min_disk_area():
    """turdsize = 지름 w_min 원판의 넓이 (내림). w_min 1 mm ≈ 6.92 px 에서 37 px²."""
    assert CFG.potrace_turdsize == math.floor(math.pi * (CFG.w_min_px / 2) ** 2)
    assert CFG.potrace_turdsize == 37


def test_device_is_cpu_by_default():
    """팀 기본 환경에 NVIDIA GPU가 없다. 3인이 같은 장치를 써야 한다."""
    assert CFG.runtime.device == "cpu"
    assert CFG.resolve_device() == "cpu"


def test_sam_variant_is_vit_b():
    """0-11b 확정. 버전이 다르면 3인의 분할 결과가 달라 지표 비교가 무의미해진다."""
    assert CFG.models.sam_variant == "vit_b"


def test_env_overrides_apply(monkeypatch):
    """PT_THETA_DEG·PT_DEVICE·PT_TAU 가 실제로 반영된다."""
    monkeypatch.setenv("PT_THETA_DEG", "15")
    monkeypatch.setenv("PT_DEVICE", "auto")
    monkeypatch.setenv("PT_TAU", "0.1")
    cfg = config_module._build()
    assert cfg.viewing.theta_deg == 15.0
    assert cfg.runtime.device == "auto"
    assert cfg.pixel.merge_depth_range_tau == 0.1


def test_pipeline_merge_tau_follows_config(monkeypatch):
    """관통 병합 (``run_pipeline --tau`` 기본값) 도 PT_TAU 를 따른다 — 분할 후보 기준과 어긋나지 않게."""
    import argparse
    import runpy
    from pathlib import Path

    monkeypatch.setenv("PT_TAU", "0.1")
    monkeypatch.setattr(config_module, "CFG", config_module._build())
    seen = {}
    real = argparse.ArgumentParser.parse_args

    def grab(self, args=None, namespace=None):
        seen["tau"] = real(self, ["p054_portrait_cc0"]).tau
        raise SystemExit(0)

    monkeypatch.setattr(argparse.ArgumentParser, "parse_args", grab)
    script = Path(__file__).resolve().parents[1] / "scripts" / "run_pipeline.py"
    with pytest.raises(SystemExit):
        runpy.run_path(str(script), run_name="__main__")
    assert seen["tau"] == 0.1


def test_no_env_gives_defaults(monkeypatch):
    for k in ("PT_THETA_DEG", "PT_DEVICE", "PT_TAU"):
        monkeypatch.delenv(k, raising=False)
    cfg = config_module._build()
    assert cfg.viewing.theta_deg == 20.0
    assert cfg.pixel.merge_depth_range_tau == 0.05

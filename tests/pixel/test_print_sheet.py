"""시트별 인쇄 그림 (pixel/print_sheet.py)."""

from __future__ import annotations

import json

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.pixel.band import compute_band_width_px
from paper_theater.pixel.print_sheet import (
    band_masks,
    band_widths_from_z,
    compose_sheet_prints,
    save_sheet_prints,
    support_masks,
)

FILL = np.array([255, 0, 255], np.uint8)  # 인페인터가 채우는 색 (사진에 없는 색)


def _scene():
    """1: 가운데 네모 (앞 시트 0), 0: 왼쪽, 2: 오른쪽 (뒤 시트 1). 0 과 2 는 1 을 사이에 두고 떨어져 있다."""
    labels = np.zeros((120, 160), np.int32)
    labels[:, 60:100] = 1
    labels[:, 100:] = 2
    image = np.zeros((*labels.shape, 3), np.uint8)
    image[labels == 0] = (200, 50, 50)
    image[labels == 1] = (50, 200, 50)
    image[labels == 2] = (50, 50, 200)
    sheet = {0: 1, 1: 0, 2: 1}
    z = {0: 0.0, 1: 3.5}
    return image, labels, sheet, z


def _const_inpainter(image, mask_u8):
    out = image.copy()
    out[mask_u8 > 0] = FILL
    return out


def test_band_widths_follow_sheet_gap():
    _, labels, sheet, z = _scene()
    widths = band_widths_from_z(labels, sheet, z)
    assert set(widths) == {
        (1, 0),
        (1, 2),
    }  # 앞 1 → 뒤 0, 2. 같은 시트 쌍은 없음 (0-2 는 안 맞닿음)
    fs, bs, gap, wpx = widths[(1, 0)]
    assert (fs, bs, gap) == (0, 1, 3.5)
    assert wpx == pytest.approx(compute_band_width_px(3.5))
    # z 를 뒤집으면 앞뒤도 뒤집힌다
    flipped = band_widths_from_z(labels, sheet, {0: 7.0, 1: 0.0})
    assert set(flipped) == {(0, 1), (2, 1)}


def test_inpaint_mode_puts_band_inside_front_region_on_back_sheet():
    image, labels, sheet, z = _scene()
    prints = compose_sheet_prints(
        image, labels, sheet, z, inpainter=_const_inpainter, frame_px=0
    )
    assert [s.sheet for s in prints.sheets] == [0, 1]
    front, back = prints.sheets
    assert front.n_band_px == 0 and front.n_frame_px == 0
    assert front.n_region_px == int((labels == 1).sum())
    assert back.n_band_px > 0
    band = (back.rgba[:, :, 3] > 0) & (labels == 1)
    assert band.sum() == back.n_band_px
    assert (back.rgba[band, :3] == FILL).all()  # 띠는 인페인터가 채운 값
    # 띠 폭: 앞 영역 1 안쪽, 경계에서 w px 이내만
    w = compute_band_width_px(3.5)
    cols = np.nonzero(band.any(axis=0))[0]
    assert cols.min() == 60 and cols.max() == 99  # 양쪽 경계에서 시작
    assert np.nonzero(band[0, :80])[0].max() == 60 + int(
        w
    )  # 경계 화소 (거리 0) 부터 w 이내
    assert np.nonzero(band[0, 80:])[0].min() + 80 == 99 - int(w)
    assert not band[:, 60 + int(w) + 2 : 100 - int(w) - 2].any()  # 가운데는 비어 있다
    # 영역 화소는 원본
    assert (back.rgba[labels == 0, :3] == (200, 50, 50)).all()
    assert (back.rgba[labels == 2, :3] == (50, 50, 200)).all()
    # 쌍별 기록 합 = 띠 화소 수, 두 쌍 다 들어 있다
    assert sum(b.n_px for b in back.bands) == back.n_band_px
    assert {(b.front_id, b.back_id) for b in back.bands} == {(1, 0), (1, 2)}
    assert all(b.n_px > 0 for b in back.bands)
    assert back.mask.sum() == back.n_region_px + back.n_band_px


def test_plain_mode_has_no_band_and_needs_no_inpainter():
    image, labels, sheet, z = _scene()
    prints = compose_sheet_prints(image, labels, sheet, z, mode="plain", frame_px=0)
    back = prints.sheets[1]
    assert back.n_band_px == 0 and back.bands == ()
    assert back.mask.sum() == back.n_region_px
    with pytest.raises(ValueError, match="inpainter"):
        compose_sheet_prints(image, labels, sheet, z, mode="inpaint", frame_px=0)


def test_frame_band_is_printed_on_every_sheet():
    image, labels, sheet, z = _scene()
    prints = compose_sheet_prints(image, labels, sheet, z, mode="plain", frame_px=5)
    for s in prints.sheets:
        assert s.n_frame_px > 0
        assert s.mask[0, :].all() and s.mask[:, 0].all()  # 테두리 줄은 전부 그림
        assert (s.rgba[0, :, 3] == 255).all()
    # 프레임은 영역 · 띠가 아닌 자리에만 센다
    assert (
        prints.sheets[0].n_frame_px + prints.sheets[0].n_region_px
        == prints.sheets[0].mask.sum()
    )


def test_geometry_metadata_and_save(tmp_path):
    image, labels, sheet, z = _scene()
    prints = compose_sheet_prints(image, labels, sheet, z, mode="plain", frame_px=0)
    assert prints.dpi == pytest.approx(25.4 / CFG.s_mm_per_px)
    assert prints.width_mm == pytest.approx(160 * CFG.s_mm_per_px)
    files = save_sheet_prints(prints, tmp_path)
    assert sorted(p.name for p in files) == [
        "print_00.png",
        "print_00_flat.png",
        "print_01.png",
        "print_01_flat.png",
    ]
    from PIL import Image

    im = Image.open(tmp_path / "print_01.png")
    assert im.mode == "RGBA" and im.size == (160, 120)
    assert im.info["dpi"][0] == pytest.approx(prints.dpi, abs=0.01)
    flat = np.asarray(Image.open(tmp_path / "print_01_flat.png"))
    assert (flat[labels == 1] == 255).all()  # 흰 바탕
    doc = json.loads(json.dumps(prints.to_doc()))
    assert doc["sheets"][1]["file"] == "print_01.png"


def test_rejects_bad_inputs():
    image, labels, sheet, z = _scene()
    with pytest.raises(ValueError, match="시트가 배정되지 않은"):
        compose_sheet_prints(image, labels, {0: 1, 1: 0}, z, mode="plain")
    with pytest.raises(ValueError, match="z"):
        compose_sheet_prints(image, labels, sheet, {0: 0.0}, mode="plain")
    with pytest.raises(ValueError, match="크기"):
        compose_sheet_prints(image[:100], labels, sheet, z, mode="plain")
    with pytest.raises(ValueError, match="z 가 같다"):
        band_widths_from_z(labels, sheet, {0: 1.0, 1: 1.0})


def test_band_masks_match_print_band_pixels():
    """도면에 넘기는 띠 모양 = 인쇄 그림에서 영역 · 프레임을 뺀 띠 화소."""
    image, labels, sheet, z = _scene()
    masks = band_masks(labels, sheet, z)
    assert set(masks) == {0, 1}
    assert not masks[0].any()  # 맨 앞 시트는 띠가 없다
    prints = compose_sheet_prints(
        image, labels, sheet, z, inpainter=_const_inpainter, frame_px=0
    )
    back = prints.sheets[1]
    region = np.isin(labels, back.region_ids)
    assert np.array_equal(masks[1], back.mask & ~region)


def _island_scene():
    """0: 배경 (뒤 시트 1, 테두리에 닿음), 1: 가운데 섬 (앞 시트 0, 혼자 떠 있다)."""
    labels = np.zeros((120, 160), np.int32)
    labels[50:70, 70:90] = 1
    image = np.zeros((*labels.shape, 3), np.uint8)
    image[..., 0] = np.arange(160, dtype=np.uint8)[None, :]  # 화소마다 다른 색
    image[..., 1] = np.arange(120, dtype=np.uint8)[:, None]
    image[labels == 1, 2] = 200
    return image, labels, {0: 1, 1: 0}, {0: 0.0, 1: 3.5}


def test_floating_piece_gets_a_support_painted_with_the_photo():
    image, labels, sheet, z = _island_scene()
    prints = compose_sheet_prints(image, labels, sheet, z, mode="plain", frame_px=0)
    front, back = prints.sheets
    assert len(front.supports) == 1 and front.n_support_px > 0
    assert back.supports == () and back.n_support_px == 0  # 배경은 테두리에 닿아 있다
    region = labels == 1
    support = front.mask & ~region
    assert support.sum() == front.n_support_px
    # 지지대 자리는 그 자리의 사진 그림 (지어내지 않는다)
    assert (front.rgba[support, :3] == image[support]).all()
    # 알파 = 마스크
    assert np.array_equal(front.rgba[..., 3] > 0, front.mask)
    # 섬에서 가장 가까운 테두리 (위, 50 px) 쪽으로 곧게 — 폭 w 만큼 번진 것 말고는 섬 위쪽
    rows, cols = np.nonzero(support)
    w = CFG.w_min_px
    assert rows.min() < 50 - w and rows.max() < 50 + w
    assert cols.min() >= 70 - w and cols.max() < 70 + w


def test_support_masks_match_print_support_pixels():
    """도면에 넘기는 지지대 모양 = 인쇄 그림에서 영역을 뺀 지지대 화소."""
    image, labels, sheet, z = _island_scene()
    masks = support_masks(labels, sheet)
    assert set(masks) == {0, 1}
    assert not masks[1].any()
    prints = compose_sheet_prints(image, labels, sheet, z, mode="plain", frame_px=0)
    front = prints.sheets[0]
    region = labels == 1
    assert np.array_equal(masks[0] & ~region, front.mask & ~region)
    # 폭을 바꾸면 같이 바뀐다
    wide = support_masks(labels, sheet, support_px=2 * CFG.w_min_px)
    assert wide[0].sum() > masks[0].sum()


def test_support_px_zero_turns_supports_off():
    image, labels, sheet, z = _island_scene()
    prints = compose_sheet_prints(
        image, labels, sheet, z, mode="plain", frame_px=0, support_px=0
    )
    front = prints.sheets[0]
    assert front.supports == () and front.n_support_px == 0
    assert np.array_equal(front.mask, labels == 1)
    assert not any(m.any() for m in support_masks(labels, sheet, support_px=0).values())


def test_supports_are_recorded_in_the_doc():
    image, labels, sheet, z = _island_scene()
    doc = compose_sheet_prints(image, labels, sheet, z, mode="plain").to_doc()
    front = doc["sheets"][0]
    assert front["n_support_px"] > 0
    assert len(front["supports"]) == 1 and len(front["supports"][0]) == 4
    json.dumps(doc)  # 직렬화 가능

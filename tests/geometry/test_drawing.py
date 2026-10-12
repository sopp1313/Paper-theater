"""J5-1: 시트 배정 → 시트별 절단 SVG (탭 · 슬롯 없음)."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from functools import reduce

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.geometry.drawing import (
    build_sheet_drawings,
    frame_band,
    label_connectivity,
    print_dpi,
    sheet_masks,
)
from paper_theater.graph.connectivity import anchored_on_frame_ring

pytest.importorskip("potrace")
shapely = pytest.importorskip("shapely")

SVG_NS = "{http://www.w3.org/2000/svg}"
S = 0.5  # 합성 입력의 mm/px — 장변 1024 가 아니므로 명시한다
FRAME_PX = 6


def toy_labels() -> np.ndarray:
    """120×160. 0 배경 · 1 원 (가운데) · 2 막대 (오른쪽 아래, 프레임에 닿음)."""
    h, w = 120, 160
    yy, xx = np.mgrid[:h, :w]
    labels = np.zeros((h, w), np.int32)
    labels[np.hypot(yy - 55, xx - 60) <= 25] = 1
    labels[(yy >= 70) & (xx >= 110)] = 2
    return labels


SHEET = {0: 1, 1: 0, 2: 0}  # 원 · 막대는 앞 시트 0, 배경은 뒤 시트 1


def build(**kw):
    kw = {"matte": False, "mm_per_px": S, "frame_px": FRAME_PX, **kw}
    return build_sheet_drawings(None, toy_labels(), SHEET, **kw)


def svg_geometry(svg: str):
    """SVG path 를 다시 읽어 짝홀 규칙 도형으로 (SVG 가 단독으로 도형을 담는지 확인)."""
    root = ET.fromstring(svg.split("\n", 1)[1])
    d = root.find(f"{SVG_NS}path").get("d")
    rings = []
    for sub in d.split("M")[1:]:
        assert sub.endswith("Z"), "열린 경로"
        pts = [tuple(map(float, p.split(","))) for p in sub[:-1].split()]
        rings.append(shapely.Polygon(pts))
    return reduce(shapely.symmetric_difference, rings)


def test_frame_band_matches_connectivity_ring():
    """프레임 띠는 anchored_on_frame_ring 이 재는 고리 바로 바깥까지다."""
    band = 5.3
    shape = (40, 50)
    frame = frame_band(shape, band)
    t = 6  # ceil(5.3)
    assert frame[t - 1, 25] and not frame[t, 25]
    assert frame[20, t - 1] and not frame[20, t]
    # 띠 안쪽 첫 줄 = 고리. 고리를 다 차지한 영역은 고정이다
    labels = np.where(frame, 1, 0).astype(np.int32)
    labels[t, :] = 2
    labels[:, t] = 2
    labels[shape[0] - 1 - t, :] = 2
    labels[:, shape[1] - 1 - t] = 2
    labels[frame] = 1
    assert 2 in anchored_on_frame_ring(labels, min_contact_px=1, band_px=band)


def test_frame_default_is_w_f():
    frame = frame_band((617, 1024))
    t = int(np.ceil(CFG.w_f_px))
    assert t == 35
    assert frame[t - 1, 500] and not frame[t, 500]


def test_sheet_masks_partition_inside_frame():
    labels = toy_labels()
    masks = sheet_masks(labels, SHEET, frame_px=FRAME_PX)
    assert list(masks) == [0, 1]
    frame = frame_band(labels.shape, FRAME_PX)
    inner = [m & ~frame for m in masks.values()]
    assert not (inner[0] & inner[1]).any()  # 겹치지 않는다
    assert ((inner[0] | inner[1]) == ~frame).all()  # 빈틈이 없다
    assert all((m & frame == frame).all() for m in masks.values())  # 프레임은 모든 시트에


def test_sheet_masks_requires_every_region():
    with pytest.raises(ValueError, match="배정되지 않은"):
        sheet_masks(toy_labels(), {0: 0, 1: 0})


def test_drawings_match_masks_and_are_closed():
    out = build()
    assert [d.sheet for d in out.sheets] == [0, 1]
    assert out.width_mm == pytest.approx(160 * S)
    assert out.height_mm == pytest.approx(120 * S)
    for d in out.sheets:
        assert d.iou >= 0.98
        assert d.off_boundary_px == 0
        # 외곽은 사진 직사각형 그대로
        assert d.geometry_mm.bounds == pytest.approx((0, 0, out.width_mm, out.height_mm))
        assert d.geometry_mm.area == pytest.approx(d.mask.sum() * S * S, rel=0.01)
        # SVG 만 읽어도 같은 도형이 나온다 (닫힌 경로 · 짝홀 규칙). 좌표를 1 µm 로 반올림한 만큼만 다르다
        diff = svg_geometry(d.svg).symmetric_difference(d.geometry_mm).area
        assert diff < d.geometry_mm.length * 1e-3


def test_svg_is_in_mm():
    d = build().sheets[0]
    root = ET.fromstring(d.svg.split("\n", 1)[1])
    assert root.get("width") == f"{160 * S:.3f}mm"
    assert root.get("height") == f"{120 * S:.3f}mm"
    assert root.get("viewBox") == f"0 0 {160 * S:.3f} {120 * S:.3f}"
    nums = [float(n) for n in re.findall(r"-?\d+\.\d+", root.find(f"{SVG_NS}path").get("d"))]
    assert min(nums) >= 0 and max(nums) <= 160 * S


def test_floating_piece_is_recorded():
    """원은 프레임에 닿지 않는다. 막대와 같은 시트면 떨어진 조각, 배경과 같은 시트면 붙는다."""
    assert {d.sheet: d.floating for d in build().sheets} == {0: ((1,),), 1: ()}
    with_background = {0: 0, 1: 0, 2: 1}
    out = build_sheet_drawings(
        None, toy_labels(), with_background, matte=False, mm_per_px=S, frame_px=FRAME_PX
    )
    assert all(d.n_floating == 0 for d in out.sheets)


@pytest.mark.parametrize("image_id", ["p054_portrait_cc0", "p046_object_cc0"])
def test_label_connectivity_matches_frame_connectivity(image_id):
    """매팅 전 라벨맵에서는 예은의 frame_connectivity (그래프 경계 길이) 와 똑같다."""
    from paper_theater.graph.connectivity import frame_connectivity
    from paper_theater.io.fixtures import load_fixture_v1

    fx = load_fixture_v1(image_id, "all")
    assert label_connectivity(fx.labels) == frame_connectivity(fx.graph, fx.labels)


def test_contact_narrower_than_w_min_is_not_connected():
    """연결 기준 (J1-12): 화소로 3 px 만 맞닿으면 w_min (6.92 px) 보다 좁아 이어진 것이 아니다."""
    labels = toy_labels()
    labels[labels == 1] = 0
    labels[40:70, 60:113] = 1  # 막대 (행 70~, 열 110~) 와 열 110..112 의 3 px 만 맞닿는다
    out = build_sheet_drawings(
        None, labels, SHEET, matte=False, mm_per_px=S, frame_px=FRAME_PX
    )
    assert out.sheets[0].floating == ((1,),)
    # 맞닿는 폭을 8 px 로 넓히면 이어진다
    labels[40:70, 60:118] = 1
    out = build_sheet_drawings(
        None, labels, SHEET, matte=False, mm_per_px=S, frame_px=FRAME_PX
    )
    assert out.sheets[0].floating == ()


def test_kerf_offset_grows_outward():
    base = build().sheets[1]
    kerf = 0.2
    grown = build(kerf_mm=kerf).sheets[1]
    assert grown.geometry_mm.contains(base.geometry_mm.buffer(-1e-6))
    perimeter = base.geometry_mm.length
    assert grown.geometry_mm.area - base.geometry_mm.area == pytest.approx(
        perimeter * kerf, rel=0.05
    )
    assert grown.iou == base.iou  # 검증은 오프셋 전 도형으로 한다


def test_default_scale_requires_working_resolution():
    with pytest.raises(ValueError, match="장변"):
        build_sheet_drawings(None, toy_labels(), SHEET, matte=False)


def test_matte_requires_image():
    with pytest.raises(ValueError, match="image"):
        build_sheet_drawings(None, toy_labels(), SHEET, mm_per_px=S)


def test_matting_snaps_to_photo_edges():
    """라벨 경계가 사진 색 경계에서 3 px 어긋나 있으면 매팅이 사진 쪽으로 당긴다."""
    labels = toy_labels()
    truth = labels == 1
    image = np.where(truth[..., None], (230, 120, 30), (20, 50, 150)).astype(np.uint8)
    shifted = np.roll(labels, 3, axis=1)
    out = build_sheet_drawings(
        image, shifted, SHEET, mm_per_px=S, frame_px=FRAME_PX, band=5
    )
    circle = out.labels == 1
    assert out.matting[1] == "matted"
    before = np.count_nonzero((shifted == 1) ^ truth)
    after = np.count_nonzero(circle ^ truth)
    assert after < before / 3


def test_print_dpi():
    assert print_dpi() == pytest.approx(25.4 / CFG.s_mm_per_px)
    assert 175 < print_dpi() < 176

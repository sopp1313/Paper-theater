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
from paper_theater.graph.adjacency import build_adjacency
from paper_theater.graph.connectivity import anchored_on_frame_ring, find_unanchored
from paper_theater.io.sources import JUDGED_SAMPLE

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


def contact_labels(contact: int) -> np.ndarray:
    """toy_labels 에서 원 대신 직사각형 region 1 이 막대 (region 2) 와 contact px 만 맞닿는다."""
    labels = toy_labels()
    labels[labels == 1] = 0
    labels[40:70, 60 : 110 + contact] = 1  # 막대 (행 70~, 열 110~) 와 열 110.. 의 contact px
    return labels


SHEET ={0: 1, 1: 0, 2: 0}  # 원 · 막대는 앞 시트 0, 배경은 뒤 시트 1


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


@pytest.mark.parametrize("image_id", JUDGED_SAMPLE)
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


@pytest.mark.parametrize("contact", [7, 6])
def test_label_connectivity_measures_contact_on_labels(contact):
    """접촉 폭은 라벨맵에서 다시 잰다. 매팅으로 폭이 바뀌면 그래프의 boundary_len 이 아니라 이 값을 따른다.

    w_min (6.92 px) 바로 양쪽 — 7 px 은 이어지고 6 px 은 끊긴다.
    """
    assert 6 < CFG.w_min_px <= 7  # 이게 깨지면 아래 7 / 6 을 새 w_min 양쪽으로 옮긴다
    labels = contact_labels(contact)
    assert build_adjacency(labels).pairs[(1, 2)] == contact

    conn = label_connectivity(labels, band_px=FRAME_PX)
    assert 2 in conn.anchored and 1 not in conn.anchored
    if contact >= CFG.w_min_px:
        assert (1, 2) in conn.pairs
        assert find_unanchored(SHEET, conn) == []
    else:
        assert (1, 2) not in conn.pairs
        assert find_unanchored(SHEET, conn) == [(1,)]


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


@pytest.mark.parametrize("label_c, photo_c", [(4, 7), (9, 6)])
def test_floating_follows_contact_after_matting(label_c, photo_c):
    """매팅이 접촉 폭을 w_min 너머로 옮기면 떠 있는 조각 판정은 매팅 후 폭을 따른다.

    라벨맵은 label_c px, 사진 색 경계는 photo_c px 로 맞닿는다. 매팅이 라벨맵을 사진에 맞추므로
    판정은 photo_c 기준이어야 한다. 매팅 전 라벨맵이나 그래프의 boundary_len 으로 재도록
    되돌리면 이 테스트가 깨진다.
    """
    assert 6 < CFG.w_min_px <= 7  # 이게 깨지면 7 / 6 을 새 w_min 양쪽으로 옮긴다
    labels = contact_labels(label_c)
    colors = np.array([(20, 50, 150), (230, 120, 30), (40, 180, 60)], np.uint8)
    image = colors[contact_labels(photo_c)]

    before = build_adjacency(labels).pairs[(1, 2)]
    assert before == label_c
    assert (before >= CFG.w_min_px) != (photo_c >= CFG.w_min_px)  # 매팅이 w_min 을 건너게 한다

    out = build_sheet_drawings(image, labels, SHEET, mm_per_px=S, frame_px=FRAME_PX, band=5)
    assert out.matting == {0: "matted", 1: "matted", 2: "matted"}
    assert out.matting_reverted == ()
    assert build_adjacency(out.labels).pairs[(1, 2)] == photo_c

    floating = () if photo_c >= CFG.w_min_px else ((1,),)
    assert out.sheets[0].floating == floating
    # 매팅 전 라벨맵으로 쟀다면 반대로 나온다
    stale = find_unanchored(SHEET, label_connectivity(labels, band_px=FRAME_PX))
    assert tuple(stale) != floating


def test_print_dpi():
    assert print_dpi() == pytest.approx(25.4 / CFG.s_mm_per_px)
    assert 175 < print_dpi() < 176


def _band_scene():
    """가운데 네모 (앞 시트 0) 를 사이에 둔 왼쪽 · 오른쪽 (뒤 시트 1). pixel/test_print_sheet.py 와 같다."""
    labels = np.zeros((120, 160), np.int32)
    labels[:, 60:100] = 1
    labels[:, 100:] = 2
    return labels, {0: 1, 1: 0, 2: 1}, {0: 0.0, 1: 3.5}


def test_z_mm_adds_bands_to_the_back_sheet_mask():
    """z 를 주면 뒤 시트 마스크에 노출 띠가 더해진다 (인쇄 그림이 절단선에서 잘리지 않게)."""
    from paper_theater.pixel.print_sheet import band_masks

    labels, sheet, z = _band_scene()
    kw = {"matte": False, "mm_per_px": S, "frame_px": FRAME_PX}
    plain = {d.sheet: d.mask for d in build_sheet_drawings(None, labels, sheet, **kw).sheets}
    with_z = {
        d.sheet: d.mask
        for d in build_sheet_drawings(None, labels, sheet, z_mm=z, support_px=0, **kw).sheets
    }
    bands = band_masks(labels, sheet, z)
    assert bands[1].any()
    assert np.array_equal(with_z[0], plain[0])  # 맨 앞 시트는 그대로
    assert np.array_equal(with_z[1], plain[1] | bands[1])
    assert (with_z[1] & ~plain[1]).any()


def test_z_mm_without_bands_keeps_plain_shape():
    """인쇄를 plain (띠 없음) 으로 만들면 도면도 띠 없이 — 지지대가 없으면 이전 모양 그대로."""
    labels, sheet, z = _band_scene()
    kw = {"matte": False, "mm_per_px": S, "frame_px": FRAME_PX}
    plain = build_sheet_drawings(None, labels, sheet, **kw)
    off = build_sheet_drawings(None, labels, sheet, z_mm=z, bands=False, support_px=0, **kw)
    for a, b in zip(plain.sheets, off.sheets):
        assert np.array_equal(a.mask, b.mask)

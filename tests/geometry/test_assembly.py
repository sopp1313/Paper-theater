"""J5-2: 시트 하단 탭 · 바닥판 슬롯 · 정합 검사."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.geometry.assembly import (
    AssemblyParams,
    build_assembly,
    needs_side_tabs,
    tab_centers,
)
from paper_theater.geometry.drawing import build_sheet_drawings

pytest.importorskip("potrace")
shapely = pytest.importorskip("shapely")

SVG_NS = "{http://www.w3.org/2000/svg}"
S = 0.5  # mm/px — 120×160 px 가 60 × 80 mm
FRAME_PX = 6
H_PX, W_PX = 120, 160


def stripes(K: int):
    """세로 띠 K 개 (영역 k = 시트 k). 띠마다 프레임에 닿는다."""
    labels = np.repeat(np.arange(W_PX)[None, :] * K // W_PX, H_PX, axis=0).astype(
        np.int32
    )
    return build_sheet_drawings(
        None,
        labels,
        {k: k for k in range(K)},
        matte=False,
        mm_per_px=S,
        frame_px=FRAME_PX,
    )


def zs(K: int, gaps=(3.0, 4.2, 3.5, 10.0)) -> dict[int, float]:
    return {k: float(sum(gaps[:k])) for k in range(K)}


@pytest.mark.parametrize("K", [2, 3, 4, 5])
def test_slots_match_placement(K):
    z = zs(K)
    a = build_assembly(stripes(K), z)
    c = a.check
    assert c.ok, c.problems
    assert (
        c.n_slots
        == K * CFG.assembly.tab_count
        == len([s for ss in a.base.slots.values() for s in ss])
    )
    assert c.z_err_mm <= CFG.assembly.z_tol_mm
    # 슬롯 중심 Y − 앞 여백 = z, 시트 순서대로
    p = a.params
    for k, ss in a.base.slots.items():
        for s in ss:
            assert (s.bounds[1] + s.bounds[3]) / 2 - p.front_mm == pytest.approx(
                z[k], abs=1e-9
            )
    # 이웃 슬롯 사이 재료 = 간격 − 슬롯 폭
    gaps = np.diff(sorted(z.values()))
    assert c.min_web_mm == pytest.approx(min(gaps.min() - p.slot_width_mm, p.margin_mm))
    assert c.min_web_mm >= CFG.optimization.min_sheet_width_mm


def test_slot_size_is_thickness_and_tab_plus_clearance():
    a = build_assembly(stripes(2), zs(2))
    p = a.params
    assert p.thickness_mm == pytest.approx(0.24)
    assert p.slot_width_mm == pytest.approx(0.24 + CFG.placement.slot_clearance_mm)
    assert p.slot_length_mm == pytest.approx(
        CFG.assembly.tab_width_mm + CFG.placement.slot_clearance_mm
    )
    for ss in a.base.slots.values():
        for s in ss:
            x0, y0, x1, y1 = s.bounds
            assert y1 - y0 == pytest.approx(p.slot_width_mm)
            assert x1 - x0 == pytest.approx(p.slot_length_mm)
    assert a.check.slot_width_err_mm < 1e-9
    assert a.check.slot_length_err_mm < 1e-9
    assert a.check.slot_x_err_mm < 1e-9


def test_tabs_sit_under_the_frame_and_keep_one_piece():
    d = stripes(3)
    a = build_assembly(d, zs(3))
    W, H = d.width_mm, d.height_mm
    for s in a.sheets:
        assert len(shapely.get_parts(s.geometry)) == 1
        assert s.geometry.bounds == pytest.approx(
            (0, 0, W, H + CFG.assembly.tab_height_mm)
        )
        for t, cx in zip(
            s.bottom_tabs, tab_centers(W, CFG.assembly.tab_count), strict=True
        ):
            assert (t.bounds[0] + t.bounds[2]) / 2 == pytest.approx(cx)
    assert a.check.tabs_attached


def test_floating_piece_is_not_hidden_by_tabs():
    """떨어진 조각은 탭으로 고쳐지지 않는다. 조각 수가 늘지 않는 것만 본다."""
    yy, xx = np.mgrid[:H_PX, :W_PX]
    labels = np.zeros((H_PX, W_PX), np.int32)
    labels[np.hypot(yy - 60, xx - 80) <= 20] = 1
    d = build_sheet_drawings(
        None, labels, {0: 1, 1: 0}, matte=False, mm_per_px=S, frame_px=FRAME_PX
    )
    a = build_assembly(d, zs(2))
    assert a.check.parts_before == {0: 2, 1: 1}
    assert a.check.parts_after == a.check.parts_before
    assert a.check.ok


def test_too_close_sheets_are_reported():
    """간격이 슬롯 폭 + w_min 보다 좁으면 슬롯 사이 재료가 모자란다."""
    a = build_assembly(stripes(2), {0: 0.0, 1: 1.2})
    assert not a.check.ok
    assert a.check.min_web_mm == pytest.approx(1.2 - a.params.slot_width_mm)
    assert any("재료" in m for m in a.check.problems)


def test_mismatched_sheets_are_reported():
    a = build_assembly(stripes(2), {0: 0.0, 1: 3.0, 2: 6.0})
    assert not a.check.ok
    assert any("z 의 시트" in m for m in a.check.problems)


def test_side_tabs_follow_ratio():
    d = stripes(2)
    H = d.height_mm
    p = AssemblyParams.from_config()
    ratio = H / (p.tab_count * p.tab_width_mm)  # 60 / 20 = 3
    assert not needs_side_tabs(H, AssemblyParams.from_config(side_tab_ratio=ratio))
    assert needs_side_tabs(H, AssemblyParams.from_config(side_tab_ratio=ratio - 0.1))

    off = build_assembly(d, zs(2))
    assert off.side_wall is None and off.side_wall_svg is None
    assert all(s.side_tabs == () for s in off.sheets)

    on = build_assembly(d, zs(2), side_tab_ratio=1.0)
    assert on.check.ok, on.check.problems
    assert all(len(s.side_tabs) == 2 for s in on.sheets)
    assert len(shapely.get_parts(on.sheets[0].geometry)) == 1
    x0, _, x1, _ = on.sheets[0].geometry.bounds
    assert (x0, x1) == pytest.approx((-p.tab_height_mm, d.width_mm + p.tab_height_mm))
    # 옆벽 슬롯은 z 위치, 높이 가운데
    for k, (s,) in on.side_wall.slots.items():
        sx0, sy0, sx1, sy1 = s.bounds
        assert (sx0 + sx1) / 2 - p.front_mm == pytest.approx(zs(2)[k])
        assert (sy0 + sy1) / 2 == pytest.approx(H / 2)


def parse(svg: str):
    return ET.fromstring(svg.split("\n", 1)[1])


def test_svgs_have_cut_and_mark_layers():
    d = stripes(3)
    a = build_assembly(d, zs(3), title="toy")
    sheet = parse(a.sheets[1].svg)
    assert sheet.get("height") == f"{d.height_mm + CFG.assembly.tab_height_mm:.3f}mm"
    cut = sheet.find(f"{SVG_NS}path").get("d")
    assert all(sub.endswith("Z") for sub in cut.split("M")[1:])
    assert [t.text for t in sheet.iter(f"{SVG_NS}text")] == ["1"]

    base = parse(a.base_svg)
    assert base.get("width") == f"{a.base.width_mm:.3f}mm"
    assert sorted(t.text for t in base.iter(f"{SVG_NS}text")) == ["0", "1", "2"]
    # 바닥판 절단선: 바깥 사각형 1 + 슬롯 K × 탭 수
    n_rings = len(base.find(f"{SVG_NS}path").get("d").split("M")) - 1
    assert n_rings == 1 + 3 * CFG.assembly.tab_count


def test_kerf_grows_outline_and_shrinks_slots():
    a = build_assembly(stripes(2), zs(2), kerf_mm=0.1)
    assert a.check.ok  # 검사는 오프셋 전 도형
    d = parse(a.base_svg).find(f"{SVG_NS}path").get("d")
    rings = [
        shapely.Polygon([tuple(map(float, p.split(","))) for p in sub[:-1].split()])
        for sub in d.split("M")[1:]
    ]
    outer, *slots = sorted(rings, key=lambda r: -r.area)
    assert outer.bounds[2] - outer.bounds[0] == pytest.approx(
        a.base.width_mm + 0.2, abs=1e-3
    )
    assert all(
        s.bounds[3] - s.bounds[1]
        == pytest.approx(a.params.slot_width_mm - 0.2, abs=1e-3)
        for s in slots
    )

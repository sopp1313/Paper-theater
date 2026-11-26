"""J5-2: 시트 하단 · 상단 탭 · 바닥판 · 위판 슬롯 · 정합 검사."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import replace

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.geometry.assembly import (
    AssemblyParams,
    base_plate,
    build_assembly,
    check_assembly,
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
    # 바닥판 + 위판
    assert (
        c.n_slots
        == 2 * K * CFG.assembly.tab_count
        == 2 * len([s for ss in a.base.slots.values() for s in ss])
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
        th = CFG.assembly.tab_height_mm
        assert s.geometry.bounds == pytest.approx((0, -th, W, H + th))
        centers = tab_centers(W, CFG.assembly.tab_count)
        for t, cx in zip(s.bottom_tabs, centers, strict=True):
            assert (t.bounds[0] + t.bounds[2]) / 2 == pytest.approx(cx)
        # 상단 탭은 하단 탭과 같은 x, 사진 위로 나온다
        for t, b in zip(s.top_tabs, s.bottom_tabs, strict=True):
            assert (t.bounds[0], t.bounds[2]) == pytest.approx(
                (b.bounds[0], b.bounds[2])
            )
            assert t.bounds[1] == pytest.approx(-th)
    assert a.check.tabs_attached


def test_top_plate_matches_base_and_holds_top_tabs():
    """위판은 바닥판과 같은 도형이고, 검사는 상단 탭과 따로 맞춘다."""
    a = build_assembly(stripes(3), zs(3), title="toy")
    assert a.top is not None and a.top_svg is not None
    assert a.top.geometry.equals(a.base.geometry)
    assert a.top_svg.replace("toy top", "toy base") == a.base_svg
    assert a.check.ok, a.check.problems


def test_top_tabs_can_be_turned_off():
    d = stripes(2)
    a = build_assembly(d, zs(2), top_tabs=False)
    assert a.top is None and a.top_svg is None
    assert all(s.top_tabs == () for s in a.sheets)
    assert a.sheets[0].geometry.bounds[1] == pytest.approx(0)
    assert a.check.ok and a.check.n_slots == 2 * CFG.assembly.tab_count


def test_check_catches_top_plate_without_slots():
    """위판 구멍이 없으면 상단 탭 슬롯이 없다고 나온다 (바닥판이 멀쩡해도)."""
    a = build_assembly(stripes(2), zs(2))
    solid = replace(a.top, geometry=shapely.box(0, 0, a.top.width_mm, a.top.height_mm))
    c = check_assembly(a.sheets, a.base, a.z_mm, a.params, None, solid)
    assert not c.ok
    assert any("상단 탭" in m and "판에 없다" in m for m in c.problems)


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


def test_side_wall_is_held_by_tabs_in_base_slots():
    """옆벽은 하단 탭으로 바닥판에 끼운다. 바닥판에 왼쪽 · 오른쪽 옆벽 슬롯이 뚫린다."""
    d = stripes(3)
    a = build_assembly(d, zs(3), side_tab_ratio=1.0)
    p, wall, base = a.params, a.side_wall, a.base
    assert a.check.ok, a.check.problems
    assert len(shapely.get_parts(wall.geometry)) == 1
    assert wall.tabs and all(
        t.bounds[1] == pytest.approx(d.height_mm) for t in wall.tabs
    )
    assert wall.geometry.bounds[1] == pytest.approx(-p.tab_height_mm)
    assert wall.geometry.bounds[3] == pytest.approx(d.height_mm + p.tab_height_mm)
    # 옆벽 상단 탭은 하단 탭과 같은 X
    assert [t.bounds[0] for t in wall.top_tabs] == pytest.approx(
        [t.bounds[0] for t in wall.tabs]
    )
    # 바닥판 구멍 = 시트 슬롯 + 옆벽 슬롯 (양쪽). 위판도 같다
    n_holes = len(base.geometry.interiors)
    assert n_holes == 3 * p.tab_count + 2 * len(wall.tabs)
    assert len(a.top.geometry.interiors) == n_holes
    assert a.check.n_slots == a.check.expected_slots == 2 * n_holes + 3
    # 옆벽 슬롯: x = −탭 높이 / 2, W + 탭 높이 / 2 · Y 는 옆벽 탭 X 와 같다
    xs = sorted({round((s.bounds[0] + s.bounds[2]) / 2, 9) for s in base.wall_slots})
    assert xs == pytest.approx(
        [
            base.origin_mm - p.tab_height_mm / 2,
            base.origin_mm + d.width_mm + p.tab_height_mm / 2,
        ]
    )
    ys = sorted({round((s.bounds[1] + s.bounds[3]) / 2, 9) for s in base.wall_slots})
    assert ys == pytest.approx(
        sorted((t.bounds[0] + t.bounds[2]) / 2 for t in wall.tabs)
    )
    assert a.check.min_web_mm >= p.w_min_mm


def test_short_wall_shrinks_tabs_to_fit():
    """깊이가 탭 두 개보다 짧은 옆벽은 탭을 하나로 줄이고 폭도 판 안에 들어가게 한다."""
    a = build_assembly(stripes(2), {0: 0.0, 1: 3.0}, side_tab_ratio=1.0)
    assert a.check.ok, a.check.problems
    (t,) = a.side_wall.tabs
    assert 0 < t.bounds[0] and t.bounds[2] < a.side_wall.width_mm


# ---- 정합 검사가 판 도형을 실제로 재는지: 도형을 일부러 망가뜨린다 -----------------


def broken(a, geometry):
    return check_assembly(
        a.sheets, replace(a.base, geometry=geometry), a.z_mm, a.params, a.side_wall
    )


def test_check_catches_missing_difference():
    """difference 를 빠뜨려 구멍이 없는 판. Plate.slots 는 그대로라도 걸려야 한다."""
    a = build_assembly(stripes(3), zs(3))
    c = broken(a, shapely.box(0, 0, a.base.width_mm, a.base.height_mm))
    assert not c.ok
    assert c.n_slots == 0 and c.expected_slots == 3 * a.params.tab_count
    assert any("판에 없다" in m for m in c.problems)


def test_check_catches_shifted_slot():
    """한 시트의 슬롯 구멍을 z 로 0.5 mm 밀면 z 오차로 나온다."""
    from shapely import affinity

    a = build_assembly(stripes(3), zs(3))
    shifted = [
        affinity.translate(s, 0, 0.5) if k == 1 else s
        for k, ss in a.base.slots.items()
        for s in ss
    ]
    geom = shapely.box(0, 0, a.base.width_mm, a.base.height_mm).difference(
        shapely.union_all(shifted)
    )
    c = broken(a, geom)
    assert not c.ok
    assert c.z_err_mm == pytest.approx(0.5)
    assert any("z 오차" in m for m in c.problems)


def test_check_catches_slot_outside_plate():
    """맨 뒤 슬롯이 판 밖으로 나가면 구멍이 아니라 홈이 된다 — 슬롯이 모자란다."""
    a = build_assembly(stripes(2), zs(2))
    p = a.params
    # 뒤 슬롯 가운데에서 판을 자른다
    short = a.base.height_mm - p.margin_mm - p.slot_width_mm / 2
    geom = shapely.box(0, 0, a.base.width_mm, short).difference(
        shapely.union_all([s for ss in a.base.slots.values() for s in ss])
    )
    c = broken(a, geom)
    assert not c.ok
    assert c.n_slots == p.tab_count
    assert any("바깥 윤곽" in m for m in c.problems)
    assert any("시트 1" in m and "판에 없다" in m for m in c.problems)


def test_check_catches_wrong_slot_width():
    """두께를 다르게 잡고 뚫은 판은 슬롯 폭 오차로 나온다."""
    a = build_assembly(stripes(2), zs(2))
    thin = base_plate(
        a.z_mm, a.sheets[0].base_geometry.bounds[2], replace(a.params, thickness_mm=0.1)
    )
    c = broken(a, thin.geometry)
    assert not c.ok
    assert any("슬롯 폭" in m for m in c.problems)


def test_check_catches_merged_slots():
    """시트 간격이 슬롯 폭보다 좁으면 구멍이 합쳐져 개수가 모자란다."""
    a = build_assembly(stripes(2), {0: 0.0, 1: 0.5})
    assert not a.check.ok
    # 바닥판 · 위판 모두 합쳐진다
    assert a.check.n_slots == 2 * a.params.tab_count < a.check.expected_slots


def parse(svg: str):
    return ET.fromstring(svg.split("\n", 1)[1])


def test_svgs_have_cut_and_mark_layers():
    d = stripes(3)
    a = build_assembly(d, zs(3), title="toy")
    sheet = parse(a.sheets[1].svg)
    th = CFG.assembly.tab_height_mm
    assert sheet.get("height") == f"{d.height_mm + 2 * th:.3f}mm"
    # 원점 = 사진 왼쪽 위 그대로, viewBox 가 상단 탭만큼 위로 넓어진다
    assert sheet.get("viewBox").split()[:2] == ["0.000", f"{-th:.3f}"]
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

"""J3-12 · J5-3: 시트 마스크 · 절단 SVG 의 위반 영역과 통과율."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.geometry.drawing import build_sheet_drawings, sheet_masks
from paper_theater.geometry.validity import (
    EMPTY,
    FRAME,
    JUDGE_RULE,
    evaluate_sheet,
    mask_canvas,
    rasterize_sheet,
    read_svg,
    region_map,
)
from paper_theater.geometry.width import provisional_rule
from paper_theater.metrics.validity_rate import compare, summarize, validity_rate

pytest.importorskip("potrace")
shapely = pytest.importorskip("shapely")

S = 1 / 7  # mm/px — w_min 1 mm = 7 px 로 실제 (6.92 px) 와 비슷하게
FRAME_PX = 6
H, W = 120, 160
KW = {"w_min_mm": 1.0, "frame_px": FRAME_PX}


def mask_stage(labels, sheet, k):
    m = sheet_masks(labels, sheet, frame_px=FRAME_PX)[k]
    return evaluate_sheet(mask_canvas(m, S), labels, sheet, k, **KW)


def dumbbell() -> np.ndarray:
    """0 배경 · 1 = 왼쪽 덩어리 (프레임에 닿음) + 폭 3 px 목 + 오른쪽 덩어리."""
    labels = np.zeros((H, W), np.int32)
    labels[30:90, 0:60] = 1
    labels[59:62, 60:100] = 1  # 목 (3 px < 7 px)
    labels[30:90, 100:140] = 1
    return labels


def test_rule_is_the_provisional_rule():
    assert JUDGE_RULE is provisional_rule


def test_thin_neck_marks_the_region():
    labels = dumbbell()
    res = mask_stage(labels, {0: 1, 1: 0}, 0)
    assert res.regions == (1,)
    thin = [v for v in res.violations if v.kind == "thin"]
    assert len(thin) == 1
    v = thin[0]
    assert v.regions == (1,) and v.thin_kind == "neck"
    # 목 자리 (열 60..99, 행 59..61) 근처 mm 좌표
    x0, y0, x1, y1 = v.bbox_mm
    assert 55 * S <= x0 and x1 <= 105 * S
    assert 55 * S <= y0 and y1 <= 66 * S
    assert res.violating == {1}


def test_wide_neck_is_not_a_violation():
    labels = dumbbell()
    labels[55:66, 60:100] = 1  # 목 11 px
    res = mask_stage(labels, {0: 1, 1: 0}, 0)
    assert not [v for v in res.violations if v.kind == "thin"]


def test_isolated_region():
    """원은 프레임에 닿지 않는다. 막대와 같은 시트면 고립, 배경과 같은 시트면 아니다."""
    yy, xx = np.mgrid[:H, :W]
    labels = np.zeros((H, W), np.int32)
    labels[np.hypot(yy - 55, xx - 60) <= 25] = 1
    labels[(yy >= 70) & (xx >= 110)] = 2
    res = mask_stage(labels, {0: 1, 1: 0, 2: 0}, 0)
    iso = [v for v in res.violations if v.kind == "isolated"]
    assert [v.regions for v in iso] == [(1,)]
    x0, y0, x1, y1 = iso[0].bbox_mm
    assert (x0, y0, x1, y1) == pytest.approx((35 * S, 30 * S, 86 * S, 81 * S), abs=S)
    assert res.violating == {1}
    ok = mask_stage(labels, {0: 0, 1: 0, 2: 1}, 0)
    assert not [v for v in ok.violations if v.kind == "isolated"]


def test_contact_narrower_than_w_min_is_isolated():
    """J1-12: 경계 합계 3 px 는 이어진 것이 아니다. 8 px 면 이어진다."""
    labels = np.zeros((H, W), np.int32)
    labels[(np.arange(H)[:, None] >= 70) & (np.arange(W)[None, :] >= 110)] = 2
    labels[40:70, 60:113] = 1  # 막대와 열 110..112 의 3 px 만 맞닿음
    sheet = {0: 1, 1: 0, 2: 0}
    iso = [
        v.regions
        for v in mask_stage(labels, sheet, 0).violations
        if v.kind == "isolated"
    ]
    assert iso == [(1,)]
    labels[40:70, 60:118] = 1
    iso = [
        v.regions
        for v in mask_stage(labels, sheet, 0).violations
        if v.kind == "isolated"
    ]
    assert iso == []


def test_support_strip_connects_floating_region():
    """이음 재료: 프레임까지 폭 w_min 이상의 지지 띠로 이은 원은 고립이 아니다 (예전 규칙이면 고립)."""
    yy, xx = np.mgrid[:H, :W]
    labels = np.zeros((H, W), np.int32)
    labels[np.hypot(yy - 55, xx - 60) <= 25] = 1
    sheet = {0: 1, 1: 0}
    m = sheet_masks(labels, sheet, frame_px=FRAME_PX)[0].copy()
    canvas_strip = np.zeros_like(m)
    canvas_strip[51:59, 0:40] = True  # 원 왼쪽에서 프레임까지 폭 8 px
    m |= canvas_strip
    canvas = mask_canvas(m, S)

    def iso(**kw):
        res = evaluate_sheet(canvas, labels, sheet, 0, **KW, **kw)
        return [v.regions for v in res.violations if v.kind == "isolated"]

    assert iso() == []
    assert iso(connectors=False) == [(1,)]
    # 띠가 프레임까지 닿지 않으면 여전히 고립
    m2 = sheet_masks(labels, sheet, frame_px=FRAME_PX)[0].copy()
    m2[51:59, 20:40] = True
    res = evaluate_sheet(mask_canvas(m2, S), labels, sheet, 0, **KW)
    assert [v.regions for v in res.violations if v.kind == "isolated"] == [(1,)]


def test_region_inside_frame_band_is_attached():
    """프레임 띠 안에만 있는 작은 영역은 띠 재료와 붙어 있다 (예전 규칙이면 고리에 안 닿아 고립)."""
    labels = np.zeros((H, W), np.int32)
    labels[1:5, 70:90] = 1  # 띠 (6 px) 안
    labels[30:90, 0:60] = 2  # 같은 시트, 프레임에 닿는 덩어리
    sheet = {0: 1, 1: 0, 2: 0}
    canvas = mask_canvas(sheet_masks(labels, sheet, frame_px=FRAME_PX)[0], S)

    def iso(**kw):
        res = evaluate_sheet(canvas, labels, sheet, 0, **KW, **kw)
        return [v.regions for v in res.violations if v.kind == "isolated"]

    assert iso() == []
    assert iso(connectors=False) == [(1,)]


@pytest.mark.parametrize("image_id", ["p054_portrait_cc0", "p046_object_cc0"])
def test_isolated_matches_connectivity_on_fixtures(image_id):
    """예전 규칙 (connectors=False) 의 고립 영역 = 예은의 연결 기준 (frame_connectivity + find_unanchored)."""
    from paper_theater.config import CFG
    from paper_theater.graph.connectivity import find_unanchored, frame_connectivity
    from paper_theater.io.fixtures import load_fixture_v1

    fx = load_fixture_v1(image_id, "all")
    expected = sorted(
        find_unanchored(fx.sheet, frame_connectivity(fx.graph, fx.labels))
    )
    masks = sheet_masks(fx.labels, fx.sheet)
    got = []
    for k, m in masks.items():
        res = evaluate_sheet(mask_canvas(m), fx.labels, fx.sheet, k, connectors=False)
        got += [v.regions for v in res.violations if v.kind == "isolated"]
    assert sorted(got) == expected
    assert CFG.w_min_px < 7  # 7 px 부터 통과 (논의 기준)


def test_region_map_marks_frame_and_empty():
    labels = dumbbell()
    sheet = {0: 1, 1: 0}
    m = sheet_masks(labels, sheet, frame_px=FRAME_PX)[0]
    rmap = region_map(mask_canvas(m, S), labels, sheet, 0)
    assert rmap[60, 20] == 1  # 왼쪽 덩어리
    assert rmap[2, 80] == FRAME  # 위쪽 프레임 띠 (배경 영역 자리)
    assert rmap[15, 80] == EMPTY  # 띠 안쪽 배경


def test_svg_round_trip_matches_mask_stage(tmp_path):
    """SVG 를 다시 읽어 래스터화하면 마스크와 거의 같고, 위반 영역도 같다."""
    yy, xx = np.mgrid[:H, :W]
    labels = np.zeros((H, W), np.int32)
    labels[np.hypot(yy - 55, xx - 60) <= 25] = 1
    labels[(yy >= 70) & (xx >= 110)] = 2
    sheet = {0: 1, 1: 0, 2: 0}
    d = build_sheet_drawings(
        None, labels, sheet, matte=False, mm_per_px=S, frame_px=FRAME_PX
    )
    for s in d.sheets:
        path = tmp_path / f"sheet_{s.sheet}.svg"
        path.write_text(s.svg, encoding="utf-8")
        canvas = rasterize_sheet(read_svg(path), labels.shape, S)
        assert (canvas.ox, canvas.oy) == (0, 0)
        inter = np.count_nonzero(canvas.material & s.mask)
        assert inter / np.count_nonzero(canvas.material | s.mask) >= 0.99
        svg_res = evaluate_sheet(canvas, labels, sheet, s.sheet, **KW)
        mask_res = mask_stage(labels, sheet, s.sheet)
        assert svg_res.violating == mask_res.violating


def test_tabs_extend_the_canvas(tmp_path):
    """탭이 사진 위 · 아래로 나오면 격자가 넓어지고, 탭 화소는 프레임이다."""
    from paper_theater.geometry.assembly import build_assembly

    labels = np.repeat(np.arange(W)[None, :] * 2 // W, H, axis=0).astype(np.int32)
    sheet = {0: 0, 1: 1}
    d = build_sheet_drawings(
        None, labels, sheet, matte=False, mm_per_px=S, frame_px=FRAME_PX
    )
    a = build_assembly(
        d, {0: 0.0, 1: 3.5}, tab_width_mm=3.0, tab_height_mm=2.0, frame_mm=FRAME_PX * S
    )
    path = tmp_path / "sheet_0.svg"
    path.write_text(a.sheets[0].svg, encoding="utf-8")
    canvas = rasterize_sheet(read_svg(path), labels.shape, S)
    assert canvas.material.shape[0] == H + 28  # 위 · 아래 2 mm = 14 px 씩
    assert canvas.oy == 14
    rmap = region_map(canvas, labels, sheet, 0)
    outside = np.ones(canvas.material.shape[0], bool)
    outside[canvas.oy : canvas.oy + H] = False  # 사진 밖 (탭) 행
    assert canvas.material[outside].any()
    assert (rmap[outside][canvas.material[outside]] == FRAME).all()
    res = evaluate_sheet(canvas, labels, sheet, 0, **KW)
    assert res.violating == set()


def test_missing_region_in_svg(tmp_path):
    """potrace 가 지운 작은 영역 (넓이 < turdsize) 은 SVG 단계에서 사라짐 위반이다."""
    labels = np.zeros((H, W), np.int32)
    labels[(np.arange(H)[:, None] >= 70) & (np.arange(W)[None, :] >= 110)] = 2
    labels[50:54, 50:54] = 1  # 16 px²
    sheet = {0: 1, 1: 0, 2: 0}
    d = build_sheet_drawings(
        None, labels, sheet, matte=False, mm_per_px=S, frame_px=FRAME_PX
    )
    path = tmp_path / "sheet_0.svg"
    path.write_text(d.sheets[0].svg, encoding="utf-8")
    res = evaluate_sheet(
        rasterize_sheet(read_svg(path), labels.shape, S), labels, sheet, 0, **KW
    )
    assert [v.regions for v in res.violations if v.kind == "missing"] == [(1,)]
    mask_kinds = {
        v.kind for v in mask_stage(labels, sheet, 0).violations if 1 in v.regions
    }
    assert "missing" not in mask_kinds and mask_kinds  # 마스크 단계에서는 가늘다 · 고립


def test_read_svg_rejects_curves(tmp_path):
    path = tmp_path / "curve.svg"
    path.write_text(
        '<svg viewBox="0 0 10 10"><path id="cut" d="M0,0 C1,1 2,2 3,3Z"/></svg>',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="꺾은선"):
        read_svg(path)


def test_summary_counts_each_region_once():
    labels = dumbbell()
    labels[100:104, 120:124] = 2  # 작고 떨어진 영역: 가늘다 + 고립
    sheet = {0: 1, 1: 0, 2: 0}
    results = [mask_stage(labels, sheet, k) for k in (0, 1)]
    summary = summarize("mask", results)
    assert summary.n_pieces == 3
    assert summary.violating == {1, 2}
    assert summary.by_kind["thin"] == 2 and summary.by_kind["isolated"] == 1
    assert summary.rate == pytest.approx(1 - 2 / 3)


def test_validity_rate_and_compare():
    assert validity_rate(10, 0) == 1.0
    assert validity_rate(10, 3) == pytest.approx(0.7)
    with pytest.raises(ValueError):
        validity_rate(0, 0)
    with pytest.raises(ValueError):
        validity_rate(3, 4)
    a = summarize("mask", [])
    assert a.n_pieces == 0
    labels = dumbbell()
    sheet = {0: 1, 1: 0}
    m = summarize("mask", [mask_stage(labels, sheet, k) for k in (0, 1)])
    s = summarize("svg", [mask_stage(labels, sheet, k) for k in (0, 1)])
    assert compare(m, s) == {"added": [], "removed": [], "both": [1]}

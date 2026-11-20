from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cv2")
pytest.importorskip("skimage")

from paper_theater.metrics.support_visibility import (
    reroute_estimate,
    support_visibility,
)


def scene(piece_sheet: int, cover_sheet: int):
    """배경 0 (테두리에 닿음) 안에 큰 네모 1, 그 안에 작은 네모 2 (떠 있는 조각).

    조각 2 의 지지대는 네모 1 을 지나 프레임 쪽으로 간다.
    """
    labels = np.zeros((200, 260), np.int32)
    labels[40:160, 50:210] = 1
    labels[90:110, 120:140] = 2
    sheet = {0: 2, 1: cover_sheet, 2: piece_sheet}
    z = {0: 0.0, 1: 4.0, 2: 8.0}
    return labels, sheet, z


def test_support_behind_front_sheet_is_hidden():
    # 조각 2 는 맨 뒤 (시트 2), 둘러싼 네모 1 은 맨 앞 (시트 0) → 지지대가 네모 1 뒤에 숨는다
    labels, sheet, z = scene(piece_sheet=2, cover_sheet=0)
    sheet[0] = 1  # 배경은 가운데 시트
    vis = support_visibility(labels, sheet, z, theta_deg=0.0)
    back = next(s for s in vis.sheets if s.sheet == 2)
    assert back.n_segments >= 1
    assert back.strip_mm2 > 0
    # 네모 1 바깥 (배경, 시트 1) 도 시트 2 보다 앞이라 정면에서는 다 숨는다
    assert back.visible0_mm2 == 0.0
    assert back.n_hidden_segments == back.n_segments
    # 네모 1 은 맨 앞 시트에서 떠 있어 그 지지대는 가려 줄 시트가 없다
    front = next(s for s in vis.sheets if s.sheet == 0)
    assert front.visible0_mm2 == pytest.approx(front.strip_mm2)


def test_support_in_front_is_visible():
    # 조각 2 가 맨 앞 (시트 0), 네모 1 은 뒤 → 가려 줄 시트가 없다
    labels, sheet, z = scene(piece_sheet=0, cover_sheet=1)
    vis = support_visibility(labels, sheet, z, theta_deg=20.0)
    assert vis.strip_mm2 > 0
    assert vis.visible0_mm2 == pytest.approx(vis.strip_mm2)
    assert vis.visible_mm2 == pytest.approx(vis.strip_mm2)
    assert vis.n_hidden_segments == 0
    r = reroute_estimate(vis)
    assert r["routed_visible_mm"] == pytest.approx(r["straight_visible_mm"], rel=0.2)


def test_parallax_reveals_edges():
    labels, sheet, z = scene(piece_sheet=2, cover_sheet=0)
    sheet[0] = 1

    def back(v):
        return next(s for s in v.sheets if s.sheet == 2)

    head_on = support_visibility(labels, sheet, z, theta_deg=0.0)
    side = support_visibility(labels, sheet, {0: 0.0, 1: 4.0, 2: 60.0}, theta_deg=40.0)
    assert back(head_on).visible_mm2 == 0.0
    assert back(side).visible0_mm2 == 0.0  # 정면에서는 그대로 숨고
    assert (
        back(side).visible_mm2 >= back(head_on).visible_mm2
    )  # 비껴보면 같거나 더 보인다
    doc = side.to_doc()
    assert set(doc) >= {"visible0_frac", "visible_frac", "sheets", "band_mm2"}


def detour_scene():
    """배경 0 (맨 뒤) · 위 테두리에 닿은 세로 기둥 1 (맨 앞) · 기둥 오른쪽 옆의 작은 조각 2 (가운데 시트).

    조각 2 는 위 · 오른쪽 테두리 어느 쪽으로 곧장 가도 배경 위 (가려 줄 것 없음) 를 지난다. 기둥 1 뒤로
    돌아 올라가면 거의 다 숨는다.
    """
    labels = np.zeros((420, 560), np.int32)
    labels[:300, 160:300] = 1
    labels[230:260, 310:340] = 2
    sheet = {0: 2, 1: 0, 2: 1}
    z = {0: 0.0, 1: 7.0, 2: 14.0}
    return labels, sheet, z


def test_occluded_route_hides_support_and_keeps_piece_attached():
    from scipy import ndimage

    from paper_theater.geometry.drawing import frame_band
    from paper_theater.pixel.print_sheet import band_masks, support_masks

    labels, sheet, z = detour_scene()
    straight = support_visibility(labels, sheet, z, route="straight")
    routed = support_visibility(labels, sheet, z, route="occluded")
    assert straight.visible_mm2 > 0
    assert routed.visible_mm2 < 0.3 * straight.visible_mm2

    # 조각 2 (시트 1) 가 지지대로 프레임에 이어진다
    sup = support_masks(labels, sheet, z_mm=z, route="occluded")[1]
    paper = (labels == 2) | band_masks(labels, sheet, z)[1] | frame_band(labels.shape)
    comp, _ = ndimage.label(paper | sup)
    assert comp[245, 325] == comp[0, 0] != 0


def test_occluded_route_needs_z_and_known_route():
    from paper_theater.pixel.print_sheet import support_paths

    labels, sheet, z = detour_scene()
    with pytest.raises(ValueError):
        support_paths(labels, sheet, route="occluded")
    with pytest.raises(ValueError):
        support_paths(labels, sheet, z, route="zigzag")

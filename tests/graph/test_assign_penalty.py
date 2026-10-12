"""최소 폭 벌점 (Y5-2): 정의, 형상 불변, 시트별 기억.

담당: 이예은 · 작업 항목: Y5-2.
"""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.geometry.width import check_sheet_width
from paper_theater.graph.assign_penalty import WidthPenalty, width_violation_px
from paper_theater.io.fixtures import load_fixture_v1

S = 0.5  # mm/px — w_min 7 mm = 14 px
W = {"w_min_mm": 7.0, "mm_per_px": S}


def neck_map() -> np.ndarray:
    """굵은 덩어리 둘 (1, 3) 을 가는 목 (2) 이 잇고, 배경은 0."""
    labels = np.zeros((60, 120), np.int32)
    labels[10:50, 10:40] = 1
    labels[28:32, 40:80] = 2  # 폭 4 px, 길이 40 px
    labels[10:50, 80:110] = 3
    return labels


def test_violation_is_failing_area_over_w_min():
    labels = neck_map()
    sheet = {0: 1, 1: 0, 2: 0, 3: 0}  # 1 — 2 — 3 이 한 시트: 2 가 목이다
    rows = check_sheet_width(labels, sheet, **W)
    failing = sum(r.failing_px for r in rows)
    assert failing > 0
    got = width_violation_px(labels, sheet, **W)
    assert got == pytest.approx(failing / 14.0)
    # 목은 폭 4 px · 길이 40 px 라 넓이 / w_min 은 약 11 px (배경 쪽 위반이 더해진다)
    assert got >= 160 / 14.0 - 1e-9


def test_labels_and_sheet_are_not_changed():
    labels = neck_map()
    sheet = {0: 1, 1: 0, 2: 0, 3: 0}
    before_labels, before_sheet = labels.copy(), dict(sheet)
    penalty = WidthPenalty(labels, **W)
    penalty.total_px(sheet)
    penalty.sheet_px([1, 2])
    width_violation_px(labels, sheet, **W)
    assert np.array_equal(labels, before_labels) and labels.dtype == before_labels.dtype
    assert sheet == before_sheet


def test_no_violation_gives_zero():
    labels = np.zeros((60, 120), np.int32)
    labels[:, 60:] = 1  # 굵은 두 쪽. 사진 가장자리는 재료로 본다
    assert width_violation_px(labels, {0: 0, 1: 1}, **W) == 0.0
    assert width_violation_px(labels, {0: 0, 1: 0}, **W) == 0.0
    assert WidthPenalty(labels, **W).by_sheet({0: 0, 1: 1}) == {0: 0.0, 1: 0.0}


def test_penalty_depends_on_members_not_on_sheet_numbers():
    labels = neck_map()
    penalty = WidthPenalty(labels, **W)
    a = penalty.total_px({0: 0, 1: 1, 2: 1, 3: 1})
    b = penalty.total_px({0: 5, 1: 2, 2: 2, 3: 2})  # 번호만 다르다
    assert a == b
    assert penalty.n_evaluated == 2  # 두 번째는 기억한 값만 썼다
    # 목을 배경 시트로 옮기면 덩어리 쪽 시트의 목이 사라진다
    assert penalty.sheet_px([1, 3]) == 0.0
    assert penalty.sheet_px([1, 2, 3]) > 0.0


def test_moving_one_region_reevaluates_two_sheets_only():
    labels = np.zeros((60, 160), np.int32)
    for i in range(4):
        labels[:, 40 * i : 40 * (i + 1)] = i
    penalty = WidthPenalty(labels, **W)
    penalty.total_px({0: 0, 1: 0, 2: 1, 3: 2})
    assert penalty.n_evaluated == 3
    penalty.total_px({0: 0, 1: 1, 2: 1, 3: 2})  # 1 을 시트 0 → 1: 두 시트만 새로 잰다
    assert penalty.n_evaluated == 5
    penalty.total_px({0: 0, 1: 0, 2: 1, 3: 2})  # 되돌리면 전부 기억한 값
    assert penalty.n_evaluated == 5


def test_merge_groups_place_members_with_their_representative():
    labels = neck_map()
    grouped = WidthPenalty(labels, [(1, 2)], **W)
    assert grouped.vertices == {0, 1, 3}
    plain = WidthPenalty(labels, **W)
    assert grouped.total_px({0: 1, 1: 0, 3: 0}) == plain.total_px(
        {0: 1, 1: 0, 2: 0, 3: 0}
    )
    assert grouped.sheet_px([1]) == plain.sheet_px([1, 2])
    assert width_violation_px(
        labels, {0: 1, 1: 0, 3: 0}, [(1, 2)], **W
    ) == plain.total_px({0: 1, 1: 0, 2: 0, 3: 0})
    with pytest.raises(ValueError):
        grouped.total_px({0: 1, 1: 0, 2: 0, 3: 0})  # 2 는 대표가 아니다
    with pytest.raises(ValueError):
        WidthPenalty(labels, [(1, 9)], **W)
    with pytest.raises(ValueError):
        WidthPenalty(labels, [(1, 2), (2, 3)], **W)


def test_errors():
    labels = neck_map()
    penalty = WidthPenalty(labels, **W)
    with pytest.raises(ValueError):
        penalty.total_px({0: 0, 1: 0})  # 영역이 빠졌다
    with pytest.raises(ValueError):
        penalty.sheet_px([1, 99])
    with pytest.raises(ValueError):
        WidthPenalty(labels)  # 장변이 1024 가 아닌데 mm_per_px 를 안 줬다


def test_matches_the_width_checker_on_a_fixture():
    """기본값 (w_min = 1 mm, config 의 px 스케일) 으로 실제 그림에서 폭 검사와 같은 값이다."""
    fx = load_fixture_v1("p054_portrait_cc0", "all")
    rows = check_sheet_width(fx.labels, fx.sheet)
    want = sum(r.failing_px for r in rows) / CFG.w_min_px
    penalty = WidthPenalty(fx.labels)
    assert penalty.total_px(fx.sheet) == pytest.approx(want)
    assert want > 0
    assert penalty.n_evaluated == len(set(fx.sheet.values()))
    by_sheet = penalty.by_sheet(fx.sheet)
    for k in by_sheet:
        on_k = sum(r.failing_px for r in rows if r.sheet == k) / CFG.w_min_px
        assert by_sheet[k] == pytest.approx(on_k)

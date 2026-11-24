"""최종 시트 순서 정확도 (metrics/sheet_order.py) — 손으로 만든 라벨맵 · 주석."""

from __future__ import annotations

import random

import numpy as np
import pytest

from paper_theater.metrics.direction import Verdict, direction_accuracy
from paper_theater.metrics.sheet_order import (
    aggregate_sheet_order,
    ground_truth,
    region_correspondence,
    sheet_order_accuracy,
)

IID = "p021_indoor_cc0"


def test_ground_truth_follows_direction_rules():
    annotations = {
        "x": {(0, 1): 1, (1, 2): -1, (2, 3): 1, (3, 4): None, (4, 5): 0, (5, 6): 1},
        "y": {(0, 1): 1, (1, 2): 1, (2, 3): 1, (3, 4): 1, (4, 5): 0, (5, 6): 0},
        "z": {(0, 1): 1, (1, 2): -1, (2, 3): -1, (3, 4): 1, (4, 5): 0},
    }
    verdicts = {(2, 1): Verdict(1, "판정")}  # (1, 2) 의 −1 → 판정이 뒤집힌 쌍으로 정한다
    gt, n_rule = ground_truth(annotations, verdicts)
    # (0,1) 만장일치 · (1,2) 판정 (a>b 로 들어와 −1) · (2,3) 갈림 → 대기 · (3,4) 모름 · (4,5) 정답 0 ·
    # (5,6) 있음 대 없음 → 규칙 끔이면 대기
    assert gt == {(0, 1): 1, (1, 2): -1}
    assert n_rule == 0
    gt, n_rule = ground_truth(annotations, verdicts, occlusion_over_none=True)
    assert gt == {(0, 1): 1, (1, 2): -1, (5, 6): 1}
    assert n_rule == 1


def test_occlusion_rule_needs_one_direction():
    # 방향이 서로 다르면 0 이 섞여도 규칙을 쓰지 않는다
    annotations = {"x": {(0, 1): 1}, "y": {(0, 1): -1}, "z": {(0, 1): 0}}
    assert ground_truth(annotations, {}, occlusion_over_none=True) == ({}, 0)


def test_ground_truth_matches_direction_accuracy_denominator():
    """정답 ±1 쌍 수 = 예측을 정답과 똑같이 줬을 때 방향 정확도의 hit 수."""
    rng = random.Random(0)
    for _ in range(50):
        annotations = {
            w: {(i, i + 1): rng.choice([1, -1, 0, None]) for i in range(12) if rng.random() < 0.9}
            for w in ("x", "y", "z")
        }
        verdicts = {
            (i, i + 1): Verdict(rng.choice([1, -1, 0, None]))
            for i in range(12)
            if rng.random() < 0.2
        }
        gt, _ = ground_truth(annotations, verdicts)
        pred = {(i, i + 1): 0 for i in range(12)}
        pred.update(gt)
        res = direction_accuracy(annotations, verdicts, pred, IID)
        assert res.hit == len(gt) and res.miss == 0


def test_region_correspondence_takes_largest_overlap():
    annot = np.array([[0, 0, 0, 1], [0, 0, 1, 1], [2, 2, 2, -1]])
    pipe = np.array([[5, 5, 7, 7], [5, 5, 7, 7], [7, 7, -1, 9]])
    # 주석 0: 5 가 4 화소 · 7 이 1 화소 → 5. 주석 2: 7 이 2 화소 (−1 은 안 센다). 주석 −1 은 없다
    assert region_correspondence(annot, pipe) == {0: 5, 1: 7, 2: 7}


def test_region_correspondence_tie_and_shape():
    assert region_correspondence(np.array([[0, 0]]), np.array([[4, 3]])) == {0: 3}
    with pytest.raises(ValueError):
        region_correspondence(np.zeros((2, 2), int), np.zeros((2, 3), int))


def test_sheet_order_categories():
    gt = {(0, 1): 1, (1, 2): -1, (2, 3): 1, (3, 4): 1, (4, 5): 1, (5, 6): 1}
    corr = {0: 10, 1: 11, 2: 12, 3: 12, 4: 13, 5: 14, 6: 99}
    sheet = {10: 0, 11: 1, 12: 1, 13: 0, 14: 0}
    r = sheet_order_accuracy(gt, corr, sheet, IID)
    # (0,1) 0<1 맞음 · (1,2) 앞 2: 1 = 1 같은 시트 · (2,3) 합쳐짐 · (3,4) 1 > 0 뒤집힘 ·
    # (4,5) 0 = 0 같은 시트 · (5,6) 99 는 시트 맵에 없다
    assert (r.correct, r.same_sheet, r.merged, r.reversed, r.missing) == (1, 2, 1, 1, 1)
    assert r.n_scored == 5 and r.accuracy == pytest.approx(0.2)


def test_rejects_tuning_photo_and_bad_gt():
    with pytest.raises(ValueError):
        sheet_order_accuracy({}, {}, {}, "p041_object_cc0")
    with pytest.raises(ValueError):
        sheet_order_accuracy({(0, 1): 0}, {0: 0, 1: 1}, {0: 0, 1: 1}, IID)


def test_aggregate_sums_pairs():
    a = sheet_order_accuracy({(0, 1): 1}, {0: 0, 1: 1}, {0: 0, 1: 1}, IID)
    b = sheet_order_accuracy(
        {(0, 1): 1, (1, 2): 1}, {0: 0, 1: 0, 2: 1}, {0: 0, 1: 1}, IID, n_gt_rule=1
    )
    t = aggregate_sheet_order([a, b])
    assert (t.n_pairs, t.correct, t.merged, t.n_gt_rule) == (3, 2, 1, 1)
    assert t.accuracy == pytest.approx(2 / 3)
    assert aggregate_sheet_order([]).accuracy is None

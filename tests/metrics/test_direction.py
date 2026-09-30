"""방향 정확도 (docs/metrics.md 「방향 정확도」)."""

from __future__ import annotations

import subprocess
import sys

import pytest

from paper_theater.io.sources import DIRECTION_EVAL_SAMPLE, JUDGED_SAMPLE, TUNING_SAMPLE
from paper_theater.metrics.direction import (
    Verdict,
    aggregate_direction,
    direction_accuracy,
    fleiss_kappa,
    normalize_pair,
    pred_from_relation,
)

ID = "p021_indoor_cc0"
WHO = ("aram", "yeeun", "yungyo")


def annotations(table: dict) -> dict:
    """{쌍: (주석자 3명의 응답)} → {주석자: {쌍: 응답}}."""
    return {
        w: {pair: resp[i] for pair, resp in table.items()} for i, w in enumerate(WHO)
    }


# ---------------------------------------------------------------------------
# 팀에 공유한 예시 표 그대로
# ---------------------------------------------------------------------------

A, B, C, D, E = (0, 1), (0, 2), (0, 3), (0, 4), (0, 5)
SHARED_ANNOT = {
    A: (1, 1, -1),
    B: (1, 1, 1),
    C: (0, 0, 0),
    D: (1, -1, 0),
    E: (1, None, 1),
}
SHARED_VERDICT = {
    A: Verdict(1),
    B: Verdict(1),
    C: Verdict(0),
    D: Verdict(-1),
    E: Verdict(1),
}
SHARED_PRED = {A: 1, B: 0, C: 1, D: -1, E: 1}


@pytest.fixture
def shared():
    return direction_accuracy(
        annotations(SHARED_ANNOT), SHARED_VERDICT, SHARED_PRED, ID
    )


def test_shared_table_accuracy(shared):
    """A 정답 · B 오답(미정) · C 채점 제외 + 허위 가림 · D 정답 · E 모름 제외."""
    assert (shared.hit, shared.miss, shared.undecided) == (2, 1, 1)
    assert shared.judged_acc == pytest.approx(2 / 3)  # 66.7 %
    assert shared.ref_acc == pytest.approx(2 / 2)  # 100 %
    assert shared.coverage == pytest.approx(2 / 3)
    assert (shared.n_no_occlusion, shared.n_false_occlusion) == (1, 1)
    assert shared.false_occlusion_rate == pytest.approx(1 / 1)
    assert shared.n_unknown == 1


def test_shared_table_kappa_uses_a_to_d_only(shared):
    """κ 는 A~D 판정 전 주석으로. E (모름 섞임) 는 빠진다. 손 계산 7/22."""
    assert shared.kappa_rows == (
        SHARED_ANNOT[A],
        SHARED_ANNOT[B],
        SHARED_ANNOT[C],
        SHARED_ANNOT[D],
    )
    assert shared.kappa == pytest.approx(7 / 22)
    # D 는 셋이 모두 다르지만 판정이 −1 로 정했다 — 다수결이 아니다
    assert shared.hit == 2


# ---------------------------------------------------------------------------
# 1. 부호 정규화
# ---------------------------------------------------------------------------


def test_normalize_pair_flips_sign():
    assert normalize_pair(7, 3, 1) == ((3, 7), -1)
    assert normalize_pair(7, 3, -1) == ((3, 7), 1)
    assert normalize_pair(7, 3, 0) == ((3, 7), 0)
    assert normalize_pair(7, 3, None) == ((3, 7), None)
    assert normalize_pair(3, 7, 1) == ((3, 7), 1)
    with pytest.raises(ValueError):
        normalize_pair(3, 3, 1)


def test_annotation_and_verdict_reversed_pairs_are_normalized():
    """주석이 (7,3) 에 +1 이면 (3,7) 의 −1 이다. 에러가 아니다."""
    annot = {"aram": {(7, 3): 1}, "yeeun": {(3, 7): -1}, "yungyo": {(7, 3): 1}}
    r = direction_accuracy(annot, {(7, 3): Verdict(1)}, {(3, 7): -1}, ID)
    assert r.hit == 1 and r.miss == 0
    assert r.kappa_rows == ((-1, -1, -1),)


def test_conflicting_duplicate_after_normalization_raises():
    with pytest.raises(ValueError, match="서로 다른"):
        direction_accuracy({"aram": {(3, 7): 1, (7, 3): 1}}, {}, {}, ID)


def test_relation_pairs_must_be_ordered():
    """a ≥ b 는 relation 쪽에서만 ValueError."""
    with pytest.raises(ValueError, match="relation"):
        direction_accuracy({}, {}, {(7, 3): 1}, ID)
    with pytest.raises(ValueError, match="relation"):
        pred_from_relation({"edges": [{"a": 5, "b": 2, "direction": 1}]})


def test_value_error_survives_python_O():
    """assert 가 아니라 ValueError 라서 -O 에서도 멈춘다."""
    code = (
        "from paper_theater.metrics.direction import direction_accuracy\n"
        "try:\n"
        "    direction_accuracy({}, {}, {(7, 3): 1}, 'p021_indoor_cc0')\n"
        "except ValueError:\n"
        "    raise SystemExit(0)\n"
        "raise SystemExit(1)\n"
    )
    result = subprocess.run([sys.executable, "-O", "-c", code], check=False)
    assert result.returncode == 0


# ---------------------------------------------------------------------------
# 2. 모름 — 정확도와 κ 모두에서 제외
# ---------------------------------------------------------------------------


def test_unknown_excluded_from_accuracy_and_kappa_even_with_verdict():
    table = {(0, 1): (1, 1, 1), (0, 2): (-1, -1, None)}
    r = direction_accuracy(
        annotations(table),
        {(0, 1): Verdict(1), (0, 2): Verdict(-1)},
        {(0, 1): 1, (0, 2): 1},
        ID,
    )
    assert r.n_unknown == 1
    assert (r.hit, r.miss) == (1, 0)  # (0,2) 는 판정이 있어도 채점 안 한다
    assert r.kappa_rows == ((1, 1, 1),)


# ---------------------------------------------------------------------------
# 3. 판정 불가 → 가이드 보완 목록
# ---------------------------------------------------------------------------


def test_undecidable_goes_to_guide_backlog():
    table = {(0, 1): (1, -1, 0), (0, 2): (1, 1, 1)}
    verdicts = {
        (0, 1): Verdict(None, "반사면 — 가이드에 규칙 없음"),
        (0, 2): Verdict(1),
    }
    r = direction_accuracy(annotations(table), verdicts, {(0, 1): 1, (0, 2): 1}, ID)
    assert r.n_undecidable == 1
    assert r.guide_backlog == (((0, 1), "반사면 — 가이드에 규칙 없음"),)
    assert (r.hit, r.miss) == (1, 0)  # 정확도에서 빠진다
    assert len(r.kappa_rows) == 2  # κ 에는 남는다 (판정 전 주석이므로)


# ---------------------------------------------------------------------------
# 그 밖의 경계
# ---------------------------------------------------------------------------


def test_split_without_verdict_awaits_and_missing_prediction_counted():
    table = {(0, 1): (1, -1, 1), (0, 2): (1, 1, 1)}
    r = direction_accuracy(annotations(table), {}, {}, ID)
    assert r.n_awaiting_verdict == 1  # (0,1) 은 의견이 갈렸는데 판정이 없다
    assert (r.n_gt_unanimous, r.n_not_in_pred, r.hit + r.miss) == (1, 1, 0)


# ---------------------------------------------------------------------------
# 만장일치 · 단일 주석 — 의견이 갈린 쌍만 판정한다
# ---------------------------------------------------------------------------


def test_shared_table_same_without_verdicts_for_unanimous_pairs(shared):
    """B · C 는 만장일치라 판정 없이도 결과가 같다."""
    verdicts = {A: Verdict(1), D: Verdict(-1)}
    r = direction_accuracy(annotations(SHARED_ANNOT), verdicts, SHARED_PRED, ID)
    assert (r.hit, r.miss, r.undecided, r.n_false_occlusion) == (2, 1, 1, 1)
    assert r.judged_acc == shared.judged_acc
    assert (r.n_gt_verdict, r.n_gt_unanimous, r.n_gt_single) == (2, 2, 0)


def test_two_annotator_unanimous_is_gt():
    annot = {"aram": {(0, 1): -1}, "yeeun": {(0, 1): -1}}
    r = direction_accuracy(annot, {}, {(0, 1): -1}, ID)
    assert (r.n_gt_unanimous, r.n_gt_single, r.hit) == (1, 0, 1)


def test_single_annotator_is_gt_but_flagged():
    r = direction_accuracy(
        {"yungyo": {(0, 1): 1, (0, 2): -1}}, {}, {(0, 1): 1, (0, 2): 1}, ID
    )
    assert (r.n_gt_single, r.n_gt_unanimous) == (2, 0)
    assert (r.hit, r.miss) == (1, 1)
    assert r.kappa is None  # 1명이면 κ 는 정의되지 않는다


def test_single_response_among_three_is_single():
    annot = {"aram": {(0, 1): 1}, "yeeun": {}, "yungyo": {}}
    r = direction_accuracy(annot, {}, {(0, 1): 1}, ID)
    assert (r.n_gt_single, r.n_kappa_excluded_partial, r.hit) == (1, 1, 1)


def test_all_zero_goes_to_false_occlusion_denominator():
    table = {(0, 1): (0, 0, 0), (0, 2): (0, 0, 0)}
    r = direction_accuracy(annotations(table), {}, {(0, 1): 1, (0, 2): 0}, ID)
    assert r.hit + r.miss == 0  # 방향 채점 제외
    assert (r.n_no_occlusion, r.n_false_occlusion) == (2, 1)
    assert r.false_occlusion_rate == pytest.approx(1 / 2)


def test_unknown_beats_unanimity():
    """(+1, +1, 모름) 은 나머지가 같아도 제외다."""
    r = direction_accuracy(annotations({(0, 1): (1, 1, None)}), {}, {(0, 1): 1}, ID)
    assert (r.n_unknown, r.n_gt_unanimous, r.hit, r.kappa_rows) == (1, 0, 0, ())


def test_verdict_overrides_unanimity():
    """만장일치여도 판정자가 뒤집었으면 판정을 따른다."""
    r = direction_accuracy(
        annotations({(0, 1): (1, 1, 1)}),
        {(0, 1): Verdict(-1, "재검토")},
        {(0, 1): 1},
        ID,
    )
    assert (r.n_gt_verdict, r.n_gt_unanimous, r.hit, r.miss) == (1, 0, 0, 1)
    assert r.kappa_rows == ((1, 1, 1),)  # κ 는 판정 전 주석 그대로


def test_partial_unanimity_counted_separately_and_kept_out_of_kappa():
    """3명 중 2명만 응답해 같으면 만장일치 정답이지만 partial 로 따로 세고, κ 에서는 뺀다."""
    annot = {
        "aram": {(0, 1): 1, (0, 2): -1},
        "yeeun": {(0, 1): 1, (0, 2): -1},
        "yungyo": {(0, 2): -1},  # (0,1) 은 응답 안 함
    }
    r = direction_accuracy(annot, {}, {(0, 1): 1, (0, 2): -1}, ID)
    assert (r.n_gt_unanimous, r.n_gt_unanimous_partial) == (1, 1)  # 서로 겹치지 않는다
    assert r.hit == 2  # partial 도 정답으로 채점된다
    assert r.n_kappa_excluded_partial == 1
    assert r.kappa_rows == ((-1, -1, -1),)


def test_partial_split_awaits_verdict_and_is_out_of_kappa():
    """2명만 응답했는데 갈리면 판정 대기, κ 에서도 빠진다."""
    annot = {"aram": {(0, 1): 1}, "yeeun": {(0, 1): -1}, "yungyo": {}}
    r = direction_accuracy(annot, {}, {(0, 1): 1}, ID)
    assert (r.n_awaiting_verdict, r.n_kappa_excluded_partial, r.kappa_rows) == (
        1,
        1,
        (),
    )


def test_partial_row_excluded_from_kappa_even_with_verdict():
    annot = {"aram": {(0, 1): 1}, "yeeun": {(0, 1): 1}, "yungyo": {}}
    r = direction_accuracy(annot, {(0, 1): Verdict(-1)}, {(0, 1): -1}, ID)
    assert (r.n_gt_verdict, r.n_gt_unanimous_partial, r.hit) == (1, 0, 1)  # 판정 우선
    assert (r.n_kappa_excluded_partial, r.kappa_rows) == (1, ())


def test_unknown_not_counted_as_kappa_partial():
    """모름으로 뺀 쌍은 n_kappa_excluded_partial 에 들어가지 않는다."""
    annot = {"aram": {(0, 1): None}, "yeeun": {(0, 1): 1}, "yungyo": {}}
    r = direction_accuracy(annot, {}, {(0, 1): 1}, ID)
    assert (r.n_unknown, r.n_kappa_excluded_partial) == (1, 0)


def test_aggregate_sums_partial_counts():
    annot = {"aram": {(0, 1): 1}, "yeeun": {(0, 1): 1}, "yungyo": {}}
    a = direction_accuracy(annot, {}, {(0, 1): 1}, ID)
    b = direction_accuracy(annot, {}, {(0, 1): 1}, "p023_indoor_cc0")
    s = aggregate_direction([a, b]).total
    assert (s.n_gt_unanimous_partial, s.n_kappa_excluded_partial) == (2, 2)


def test_tuning_image_rejected():
    with pytest.raises(ValueError, match="튜닝"):
        direction_accuracy({}, {}, {}, "p041_object_cc0")


def test_eval_sample_is_nine():
    assert TUNING_SAMPLE == ("p041_object_cc0",)
    assert len(DIRECTION_EVAL_SAMPLE) == 9
    assert set(DIRECTION_EVAL_SAMPLE) == set(JUDGED_SAMPLE) - set(TUNING_SAMPLE)
    assert len(JUDGED_SAMPLE) == 10  # 다른 게이트는 10장 그대로


def test_bad_values_raise():
    with pytest.raises(ValueError, match="direction"):
        Verdict(2)
    with pytest.raises(ValueError, match="direction"):
        direction_accuracy({"aram": {(0, 1): 2}}, {}, {}, ID)
    with pytest.raises(ValueError, match="direction"):
        pred_from_relation({"edges": [{"a": 0, "b": 1, "direction": 2}]})


def test_pred_from_relation_skips_nonadjacent_and_checks():
    doc = {
        "edges": [
            {"a": 0, "b": 1, "direction": 1},
            {"a": 0, "b": 2, "direction": 0, "kind": "adjacent"},
            {"a": 1, "b": 2, "direction": -1, "kind": "nonadjacent"},
        ]
    }
    assert pred_from_relation(doc) == {(0, 1): 1, (0, 2): 0}
    with pytest.raises(ValueError, match="두 번"):
        pred_from_relation({"edges": [doc["edges"][0], doc["edges"][0]]})


def test_fleiss_kappa_edges():
    assert fleiss_kappa([]) is None
    assert fleiss_kappa([(1,), (-1,)]) is None  # 평가자 1명
    assert fleiss_kappa([(1, 1), (1, 1)]) is None  # 한 범주뿐
    assert fleiss_kappa([(1, 1), (-1, -1)]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        fleiss_kappa([(1, 1), (1,)])


def test_aggregate_pools_counts_kappa_and_backlog(shared):
    table = {(0, 1): (1, -1, 0)}
    other = direction_accuracy(
        annotations(table),
        {(0, 1): Verdict(None, "투명")},
        {(0, 1): 1},
        "p023_indoor_cc0",
    )
    s = aggregate_direction([shared, other])
    assert s.n_images == 2
    assert (s.total.hit, s.total.miss, s.total.undecided) == (2, 1, 1)
    assert s.total.judged_acc == pytest.approx(2 / 3)
    assert s.total.kappa_rows == shared.kappa_rows + ((1, -1, 0),)  # 한 표로 모은다
    assert s.guide_backlog == (("p023_indoor_cc0", (0, 1), "투명"),)


def test_aggregate_rejects_mixed_annotator_sets():
    a = direction_accuracy({"aram": {}, "yeeun": {}}, {}, {}, ID)
    b = direction_accuracy({"aram": {}}, {}, {}, "p023_indoor_cc0")
    with pytest.raises(ValueError, match="주석자"):
        aggregate_direction([a, b])

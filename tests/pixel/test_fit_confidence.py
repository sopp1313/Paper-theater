"""scripts/fit_confidence.py — 정답 규칙 · AUC · 사진 단위 분할은 늘, 실제 실행은 입력이 있는 컴퓨터에서만.

정답 규칙은 metrics/direction.py 의 것을 다시 적은 것이라, 쌍마다 두 곳의 정답이 같은지 맞춰 본다.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from paper_theater.io.sources import DIRECTION_EVAL_SAMPLE
from paper_theater.metrics.direction import Verdict, direction_accuracy

ROOT = Path(__file__).resolve().parents[2]


def load_script():
    spec = importlib.util.spec_from_file_location(
        "fit_confidence", ROOT / "scripts" / "fit_confidence.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


MOD = load_script()

ANNOTATIONS = {
    "a": {
        (0, 1): 1,
        (0, 2): 1,
        (0, 3): None,
        (0, 4): 1,
        (0, 5): 1,
        (7, 6): 1,
        (0, 8): 0,
        (0, 9): 1,
    },
    "b": {
        (0, 1): 1,
        (0, 2): -1,
        (0, 3): 1,
        (0, 4): 1,
        (0, 5): -1,
        (6, 7): -1,
        (0, 8): 0,
        (0, 9): -1,
    },
    "c": {
        (0, 1): 1,
        (0, 2): 0,
        (0, 3): 1,
        (0, 4): 1,
        (0, 5): 1,
        (6, 7): -1,
        (0, 8): 0,
        (1, 2): -1,
    },
}
VERDICTS = {
    (0, 3): Verdict(1),  # 모름이 있는 쌍 — 판정이 있어도 뺀다
    (0, 4): Verdict(-1),  # 만장일치를 판정이 뒤집었다
    (0, 5): Verdict(None),  # 판정 불가
    (2, 0): Verdict(1),  # a > b 로 들어온 판정
}


def test_ground_truth_follows_the_direction_priority():
    assert MOD.ground_truth(ANNOTATIONS, VERDICTS) == {
        (0, 1): 1,  # 만장일치
        (0, 2): -1,  # 판정 (2, 0) +1 을 뒤집어 맞춘 것
        (0, 4): -1,  # 판정이 만장일치보다 앞선다
        (6, 7): -1,  # (7, 6) +1 은 (6, 7) −1 — 만장일치
        (0, 8): 0,  # 전원 가림 없음
        (1, 2): -1,  # 단일 주석
    }  # (0, 3) 모름 · (0, 5) 판정 불가 · (0, 9) 판정 대기는 없다


def truth_by_direction_accuracy(annotations, verdicts) -> dict:
    """``direction_accuracy`` 가 쌍마다 쓰는 정답. 그 쌍만 +1 로 예측해 보고 어느 칸이 오르는지로 읽는다.

    맞음 → +1 · 틀림 → −1 · 가림 없음 → 0 · 아무 칸도 안 오름 → 정답 없음.
    """
    pairs = {MOD.normalize_pair(a, b, 0)[0] for a, b in verdicts}
    for responses in annotations.values():
        pairs |= {MOD.normalize_pair(a, b, 0)[0] for a, b in responses}
    truth = {}
    for pair in pairs:
        r = direction_accuracy(annotations, verdicts, {pair: 1}, "p021_indoor_cc0")
        if r.hit:
            truth[pair] = 1
        elif r.miss:
            truth[pair] = -1
        elif r.n_no_occlusion:
            truth[pair] = 0
    return truth


def test_ground_truth_matches_direction_accuracy_pair_by_pair():
    assert MOD.ground_truth(ANNOTATIONS, VERDICTS) == truth_by_direction_accuracy(
        ANNOTATIONS, VERDICTS
    )


def test_ground_truth_matches_direction_accuracy_on_random_inputs():
    """주석자 수 · 응답 · 판정을 무작위로 바꿔도 쌍마다 같은 정답이어야 한다."""
    rng = np.random.default_rng(0)
    values = [1, -1, 0, None]
    for _ in range(200):
        pairs = [(a, b) for a in range(5) for b in range(a + 1, 5)]
        annotations = {}
        for who in "abc"[: rng.integers(1, 4)]:
            annotations[who] = {}
            for a, b in pairs:
                if rng.random() < 0.8:
                    d = values[rng.integers(0, 4)]
                    if rng.random() < 0.3:  # a > b 로 적힌 응답
                        a2, b2, d = b, a, (-d if d else d)
                    else:
                        a2, b2 = a, b
                    annotations[who][(a2, b2)] = d
        verdicts = {
            p: Verdict(values[rng.integers(0, 4)]) for p in pairs if rng.random() < 0.3
        }
        assert MOD.ground_truth(annotations, verdicts) == truth_by_direction_accuracy(
            annotations, verdicts
        )


def test_ground_truth_rejects_what_direction_rejects():
    with pytest.raises(ValueError, match="direction"):
        MOD.ground_truth({"a": {(0, 1): 2}}, {})
    with pytest.raises(ValueError, match="서로 다른 응답"):
        MOD.ground_truth({"a": {(7, 6): 1, (6, 7): 1}}, {})  # 같은 쌍에 +1 과 −1
    MOD.ground_truth({"a": {(7, 6): 1, (6, 7): -1}}, {})  # 같은 답이면 받는다
    with pytest.raises(ValueError, match="두 번"):
        MOD.ground_truth({"a": {(0, 1): 1}}, {(0, 1): Verdict(1), (1, 0): Verdict(-1)})


def test_rows_keep_false_occlusions_as_wrong_edges():
    def edge(a, b, direction):
        f = {"depth_diff": 0.1, "boundary_len_px": 10, "depth_uncertainty": 0.01}
        return {
            "a": a,
            "b": b,
            "direction": direction,
            "confidence": 0.5,
            "features": f,
        }

    edges = [edge(0, 1, 1), edge(0, 2, 1), edge(0, 3, -1), edge(0, 4, 0), edge(0, 5, 1)]
    truth = {(0, 1): 1, (0, 2): -1, (0, 3): 0, (0, 4): 1}  # (0, 5) 는 정답이 없다
    rows = MOD.rows_from_edges("x", edges, truth)
    assert [(r["b"], r["kind"], r["correct"]) for r in rows] == [
        (1, "hit", 1),
        (2, "flipped", 0),
        (3, "false_occlusion", 0),  # 정답 0 인데 방향을 냈다 — 틀린 간선
    ]  # (0, 4) 예측 미정 · (0, 5) 정답 없음은 뺀다
    rows = MOD.rows_from_edges("x", edges, truth, false_occlusion=False)
    assert [r["kind"] for r in rows] == ["hit", "flipped"]


def test_load_verdicts_groups_by_image_and_rejects_duplicates(tmp_path):
    path = tmp_path / "verdicts.json"
    rows = [
        {"image_id": "x", "a": 3, "b": 1, "direction": 1, "basis": "실루엣"},
        {"image_id": "x", "a": 1, "b": 2, "direction": None},
        {"image_id": "y", "a": 1, "b": 3, "direction": 0},
    ]
    path.write_text(json.dumps({"verdicts": rows}), encoding="utf-8")
    got = MOD.load_verdicts(path)
    assert got == {
        "x": {(1, 3): Verdict(-1, "실루엣"), (1, 2): Verdict(None)},
        "y": {(1, 3): Verdict(0)},
    }
    assert MOD.load_verdicts(None) == {}

    rows.append({"image_id": "x", "a": 1, "b": 3, "direction": 1})
    path.write_text(json.dumps({"verdicts": rows}), encoding="utf-8")
    with pytest.raises(ValueError, match="두 번"):
        MOD.load_verdicts(path)


def test_auc_is_the_rank_statistic():
    y = np.array([1, 1, 0, 0])
    assert MOD.auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 1.0
    assert MOD.auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 0.0
    assert MOD.auc(y, np.ones(4)) == 0.5  # 동점은 반
    assert MOD.auc(y, np.array([0.9, 0.2, 0.5, 0.1])) == 0.75
    assert np.isnan(MOD.auc(np.ones(4), np.arange(4.0)))  # 틀린 간선이 없다


def test_auc_within_counts_only_pairs_inside_an_image():
    # 사진 p 의 점수는 모두 높고 q 는 모두 낮다. 사진 안에서는 둘 다 완벽하게 가른다.
    images = np.array(["p"] * 4 + ["q"] * 4 + ["r"] * 2)
    y = np.array([1, 1, 1, 0, 1, 0, 0, 0, 1, 1])
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1, 0.5, 0.5])
    assert (
        MOD.auc(y, score) < 1.0
    )  # 한데 모으면 p 의 틀린 간선이 q 의 맞힌 간선보다 높다
    got = MOD.auc_within(y, score, images)
    assert got == {"auc": 1.0, "image_mean": 1.0, "n_images_scored": 2, "n_pairs": 6}

    # 쌍 수가 다른 사진 — 모은 비율은 쌍 수로, 사진별 평균은 사진 수로 무게를 준다
    score = np.array([0.9, 0.8, 0.7, 0.6, 0.1, 0.3, 0.2, 0.4, 0.5, 0.5])
    got = MOD.auc_within(y, score, images)
    assert got["auc"] == pytest.approx(3 / 6)  # p 3 / 3, q 0 / 3
    assert got["image_mean"] == pytest.approx(0.5)

    none = MOD.auc_within(np.ones(4), np.arange(4.0), np.array(["p"] * 4))
    assert np.isnan(none["auc"]) and np.isnan(none["image_mean"])
    assert none["n_images_scored"] == 0 and none["n_pairs"] == 0


def test_wrong_edges_in_the_low_end_are_counted_per_image():
    y = np.array([1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
    score = np.array([0.5, 0.1, 0.9, 0.3, 0.2, 0.8, 0.7, 0.6, 0.95, 0.4])
    one = np.array(["p"] * 10)
    assert (
        MOD.n_wrong_in_low(y, score, one, 0.2) == 1
    )  # 하위 둘 = 0.1 (틀림), 0.2 (맞음)
    assert MOD.n_wrong_in_low(y, score, one, 0.3) == 2
    assert MOD.n_wrong_in_low(y, score, one, 0.05) == 1  # 올림 — 한 개는 본다
    two = np.array(["p"] * 5 + ["q"] * 5)
    # p 의 하위 하나는 0.1 (틀림), q 의 하위 하나는 0.4 (맞음). 한데 모으면 0.1 · 0.2 였다
    assert MOD.n_wrong_in_low(y, score, two, 0.2) == 1
    assert MOD.n_wrong_in_low(y, score, two, 0.4) == 1  # p: 0.1 · 0.2, q: 0.4 · 0.6


def test_bootstrap_reports_the_actual_difference_and_dropped_rounds():
    rng = np.random.default_rng(1)
    images = np.repeat(np.array(["p", "q", "r", "s"]), 30)
    y = (rng.random(120) < 0.8).astype(int)
    a = y + rng.normal(0, 0.8, 120)
    b = rng.normal(0, 1.0, 120)
    got = MOD.bootstrap_auc_diff(y, a, b, images, n_boot=300)
    actual = MOD.auc_within(y, a, images)["auc"] - MOD.auc_within(y, b, images)["auc"]
    assert got["diff"] == pytest.approx(actual)  # 부트스트랩 평균이 아니라 실제 차
    assert got["ci95"][0] <= got["ci95"][1]
    assert got["n_boot"] + got["n_dropped"] == 300 and got["n_dropped"] == 0

    # 틀린 간선이 사진 하나에만 있으면 그 사진이 안 뽑힌 회차는 버린다
    y2 = np.ones(120, int)
    y2[:3] = 0
    got = MOD.bootstrap_auc_diff(y2, a, b, images, n_boot=300)
    assert 0 < got["n_dropped"] < 300 and got["n_boot"] == 300 - got["n_dropped"]

    # 틀린 간선이 없으면 모두 버려지고 nan 이다 (예외를 내지 않는다)
    got = MOD.bootstrap_auc_diff(np.ones(120, int), a, b, images, n_boot=50)
    assert got["n_boot"] == 0 and got["n_dropped"] == 50
    assert np.isnan(got["diff"]) and all(np.isnan(v) for v in got["ci95"])


def test_evaluate_scores_uncertainty_with_its_sign_flipped():
    """틀린 간선의 불확실도가 더 크면 「−u 만」 의 AUC 가 0.5 보다 커야 한다."""
    rng = np.random.default_rng(2)
    rows = []
    for image in ("p", "q", "r", "s", "t"):
        for k in range(30):
            wrong = k < 6
            rows.append(
                {
                    "image": image,
                    "kind": "flipped" if wrong else "hit",
                    "correct": int(not wrong),
                    "conf": float(rng.random()),
                    "dd": float(rng.uniform(0.01, 0.2)),
                    "L": float(rng.integers(5, 200)),
                    "u": float(
                        rng.uniform(0.02, 0.03) if wrong else rng.uniform(0.0, 0.01)
                    ),
                }
            )
    result = MOD.evaluate(rows, n_folds=5, n_repeats=2, n_boot=20)
    assert result["auc"][MOD.UNC]["auc"] == 1.0
    assert result["n_wrong"] == result["n_flipped"] == 30
    assert result["n_images_scored"] == 5 and result["n_pairs"] == 5 * 6 * 24
    learned = result["auc"]["학습 log|Δd| + log L + u"]
    assert learned["auc"] > 0.9  # 학습식도 사진 안에서만 센다


def test_logistic_learns_the_direction_under_imbalance():
    rng = np.random.default_rng(0)
    x = np.r_[rng.normal(1.0, 0.5, 190), rng.normal(-1.0, 0.5, 10)][:, None]
    y = np.r_[np.ones(190), np.zeros(10)].astype(int)
    w = MOD.fit_logistic(x, y)
    assert w[0] > 0
    assert abs(w[1]) < 1.0  # 부류 가중치를 맞춰서 경계가 0 근처에 남는다


def test_folds_split_by_image_and_test_images_are_never_trained_on(monkeypatch):
    images = np.repeat(np.array(["p1", "p2", "p3", "p4", "p5", "p6", "p7"]), 6)
    folds = MOD.image_folds(images, 5, seed=0)
    assert len(folds) == 5
    assert sorted(np.concatenate(folds)) == sorted(set(images))
    assert (
        len(MOD.image_folds(images[:12], 5, seed=0)) == 2
    )  # 사진이 둘뿐이면 묶음도 둘

    # 특징 값에 사진 번호를 넣어 두고, 학습에 들어온 사진과 시험 사진이 겹치는지 본다
    x = np.repeat(np.arange(7.0), 6)[:, None]
    y = np.tile([1, 1, 1, 0, 1, 0], 7)
    trained: list[int] = []
    real = MOD.fit_logistic

    def spy(xs, ys, *args, **kwargs):
        trained.append(len(xs))
        return real(xs, ys, *args, **kwargs)

    monkeypatch.setattr(MOD, "fit_logistic", spy)
    score = MOD.cv_scores(x, y, images, 5, seed=0)
    assert score.shape == y.shape
    assert sorted(trained) == sorted(len(y) - 6 * len(f) for f in folds)


def has_inputs() -> bool:
    ablation = MOD.load_run_ablation()
    for image_id in DIRECTION_EVAL_SAMPLE:
        depth, labels, _source = ablation.input_paths(image_id)
        paths = [
            depth,
            labels,
            MOD.CFG.data_raw_dir / f"{image_id}.jpg",
            MOD.CFG.data_annot_dir / f"{image_id}.pairs.json",
        ]
        if not all(p.exists() for p in paths):
            return False
    return True


needs_inputs = pytest.mark.skipif(
    not has_inputs(), reason="사진 · 깊이 · 주석이 없는 컴퓨터"
)


@needs_inputs
def test_main_writes_the_comparison(tmp_path):
    assert MOD.main(["--repeats", "2", "--boot", "20", "--out", str(tmp_path)]) == 0
    doc = json.loads((tmp_path / "fit.json").read_text(encoding="utf-8"))
    assert doc["images"] == list(DIRECTION_EVAL_SAMPLE)
    assert doc["n_verdicts"] == 0
    assert 0 < doc["n_wrong"] < doc["n_edges"]
    assert doc["n_wrong"] == doc["n_flipped"] + doc["n_false_occlusion"]
    assert doc["n_images_scored"] + doc["n_images_without_pairs"] == doc["n_images"]
    assert set(doc["auc"]) == {MOD.TEMP, MOD.DD, MOD.LEN, MOD.UNC, *MOD.FEATURE_SETS}
    assert all(0.0 <= v["auc"] <= 1.0 for v in doc["auc"].values())
    d = doc["dd_minus_temp"]
    assert d["diff"] == pytest.approx(
        doc["auc"][MOD.DD]["auc"] - doc["auc"][MOD.TEMP]["auc"]
    )
    assert d["n_boot"] + d["n_dropped"] == 20


@needs_inputs
def test_verdicts_for_other_images_stop_the_run(tmp_path):
    path = tmp_path / "verdicts.json"
    row = {"image_id": "p041_object_cc0", "a": 0, "b": 1, "direction": 1}
    path.write_text(json.dumps({"verdicts": [row]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="묶음에 없는 사진"):
        MOD.main(["--verdicts", str(path), "--out", str(tmp_path)])

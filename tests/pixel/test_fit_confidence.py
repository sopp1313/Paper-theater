"""scripts/fit_confidence.py — 정답 규칙 · AUC · 사진 단위 분할은 늘, 실제 실행은 입력이 있는 컴퓨터에서만.

정답 규칙은 metrics/direction.py 의 것을 다시 적은 것이라, 두 곳이 같은 수를 내는지 맞춰 본다.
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


def test_ground_truth_counts_match_direction_accuracy():
    pred = {(0, 1): 1, (0, 2): 1, (0, 4): -1, (6, 7): 0, (0, 8): 1, (0, 9): 1}
    truth = MOD.ground_truth(ANNOTATIONS, VERDICTS)
    r = direction_accuracy(ANNOTATIONS, VERDICTS, pred, "p021_indoor_cc0")
    n_gt = (
        r.n_gt_verdict
        - r.n_undecidable
        + r.n_gt_unanimous
        + r.n_gt_unanimous_partial
        + r.n_gt_single
    )
    assert len(truth) == n_gt
    scored = {p: gt for p, gt in truth.items() if gt != 0 and p in pred}
    assert sum(pred[p] == gt for p, gt in scored.items()) == r.hit
    assert sum(pred[p] != gt for p, gt in scored.items()) == r.miss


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


def test_wrong_edges_in_the_low_end():
    y = np.array([1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
    score = np.array([0.5, 0.1, 0.9, 0.3, 0.2, 0.8, 0.7, 0.6, 0.95, 0.4])
    assert MOD.n_wrong_in_low(y, score, 0.2) == 1  # 하위 둘 = 0.1 (틀림), 0.2 (맞음)
    assert MOD.n_wrong_in_low(y, score, 0.3) == 2
    assert MOD.n_wrong_in_low(y, score, 0.05) == 0  # 한 개도 안 든다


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
    assert set(doc["auc"]) == {
        "임시식 |Δd|·L",
        "|Δd| 만",
        "L 만",
        "u 만",
        *MOD.FEATURE_SETS,
    }
    assert all(0.0 <= v["auc"] <= 1.0 for v in doc["auc"].values())


@needs_inputs
def test_verdicts_for_other_images_stop_the_run(tmp_path):
    path = tmp_path / "verdicts.json"
    row = {"image_id": "p041_object_cc0", "a": 0, "b": 1, "direction": 1}
    path.write_text(json.dumps({"verdicts": [row]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="묶음에 없는 사진"):
        MOD.main(["--verdicts", str(path), "--out", str(tmp_path)])

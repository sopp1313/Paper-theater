#!/usr/bin/env python
"""관계 신뢰도 식 비교 — 임시식 · 깊이 차 · 학습식 (제안서 2.3, docs/constants.md 「관계 신뢰도 가중치」).

    python scripts/fit_confidence.py                            방향 정확도 평가 표본 9장
    python scripts/fit_confidence.py --images judged            튜닝 사진까지 10장 (참고값)
    python scripts/fit_confidence.py --verdicts verdicts.json   판정을 정답에 넣는다

**config 를 바꾸지 않는다.** 숫자만 낸다. ``ConfidenceSpec`` 의 가중치와 ``learned`` 를 바꿀지는
이 결과를 보고 사람이 정한다.

무엇을 재나
    신뢰도는 순환 해소가 지울 간선을 고르는 순서다 (낮은 것부터). 그래서 「틀린 간선이 맞힌
    간선보다 낮게 나오는가」를 AUC 로 잰다 (1 이 완벽, 0.5 가 무작위). 대상은 예측이 방향을
    냈고 (±1) 정답도 ±1 인 인접 간선이다.

입력 — ``run_ablation.py`` 와 같다 (``load_inputs`` · ``run_image`` 의 기본 설정)
    깊이 · 불확실도 · 라벨맵은 tests/fixtures/full → fixtures/v1 → data/out 순으로 있는 것,
    주석은 data/annot. 그래서 간선과 예측 방향이 ablation 의 기준 변형과 같다.

정답 — ``metrics/direction.py`` 의 우선순위 그대로 (:func:`ground_truth`)
    한 명이라도 「모름」 → 제외 · 판정이 있다 → 판정 (판정 불가는 제외) · 응답이 모두 같다 →
    그 답 · 의견이 갈렸는데 판정이 없다 → 제외.
    판정 파일은 아직 정본 형식이 없다. 지금은 ``{"verdicts": [{"image_id", "a", "b",
    "direction", "basis"}]}`` 를 읽는다. 형식이 정해지면 :func:`load_verdicts` 만 바꾼다.

표본
    기본은 ``DIRECTION_EVAL_SAMPLE`` 9장이다. 튜닝 사진 (``TUNING_SAMPLE``) 은 방향 정확도와
    같은 이유로 뺀다. ``--images judged`` 는 참고값이다.

비교하는 것
    임시식      ``relation.confidence`` = x / (x + scale), x = |Δd| · L
    |Δd| 만     깊이 차 크기 순서 (학습 없음)
    L 만 · u 만  특징 하나씩 (참고)
    학습식      로지스틱 회귀, 특징 조합 둘 (``FEATURE_SETS``). **사진 단위 k-fold** 라 시험
                사진은 학습에 쓰지 않는다. 분할을 바꿔 가며 반복해 평균 ± 표준편차를 낸다
    「|Δd| 만 − 임시식」 AUC 차는 사진 단위 부트스트랩 95 % 구간으로 낸다.

산출: ``data/out/confidence/fit.json`` (커밋하지 않는다)
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
from scipy.stats import rankdata

from paper_theater.config import CFG
from paper_theater.metrics.direction import Verdict, normalize_pair

Pair = tuple[int, int]

OUT_DIR = CFG.data_out_dir / "confidence"
IMAGE_SETS = ("direction_eval", "judged")
FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "학습 log|Δd| + log L": ("log_dd", "log_L"),
    "학습 log|Δd| + log L + u": ("log_dd", "log_L", "u"),
}
LOW_FRACTIONS = (0.1, 0.2)
"""순환 해소가 먼저 지우는 쪽 — 신뢰도 하위 이 비율 안에 틀린 간선이 몇 개 드는지 본다."""


def load_run_ablation():
    """입력 읽기와 간선 계산을 ablation 과 한 곳에서 하려고 그 함수를 쓴다."""
    name = "run_ablation"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "scripts" / "run_ablation.py"
    )
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod  # dataclass 가 모듈을 sys.modules 에서 찾는다
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# 정답
# --------------------------------------------------------------------------


def ground_truth(
    annotations: Mapping[str, Mapping[Any, int | None]],
    verdicts: Mapping[Any, Verdict],
) -> dict[Pair, int]:
    """정답이 정해진 쌍만 {(a, b): 정답}. 우선순위는 ``direction.direction_accuracy`` 와 같다.

    그 함수는 쌍별 정답을 돌려주지 않아서 같은 규칙을 다시 적었다. 규칙이 바뀌면 여기도
    바꾼다 (tests/pixel/test_fit_confidence.py 가 두 곳의 수를 맞춰 본다).
    """
    who = tuple(sorted(annotations))
    annot: dict[str, dict[Pair, int | None]] = {}
    for w in who:
        annot[w] = {}
        for key, d in annotations[w].items():
            pair, d = normalize_pair(key[0], key[1], d)
            annot[w][pair] = d
    verd: dict[Pair, int | None] = {}
    for key, v in verdicts.items():
        pair, d = normalize_pair(key[0], key[1], v.direction)
        verd[pair] = d

    truth: dict[Pair, int] = {}
    for pair in sorted(set(verd).union(*(set(r) for r in annot.values()))):
        responses = [annot[w][pair] for w in who if pair in annot[w]]
        if any(r is None for r in responses):
            continue  # 모름 — 판정 · 만장일치보다 우선
        if pair in verd:
            if verd[pair] is not None:
                truth[pair] = verd[pair]
        elif responses and len(set(responses)) == 1:
            truth[pair] = responses[0]  # 만장일치 (2명 이상) 또는 단일 주석
    return truth


def load_verdicts(path: Path | None) -> dict[str, dict[Pair, Verdict]]:
    """판정 파일 → 사진별 {(a, b): Verdict}. 형식은 모듈 머리말 (정본이 정해지기 전의 임시 형식)."""
    if path is None:
        return {}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    out: dict[str, dict[Pair, Verdict]] = {}
    for v in doc["verdicts"]:
        per_image = out.setdefault(v["image_id"], {})
        pair, d = normalize_pair(v["a"], v["b"], v["direction"])
        if pair in per_image:
            raise ValueError(f"판정: {v['image_id']} 의 쌍 {pair} 이 두 번 있다")
        per_image[pair] = Verdict(d, v.get("basis", ""))
    return out


# --------------------------------------------------------------------------
# 간선
# --------------------------------------------------------------------------


def edge_rows(image_id: str, verdicts: Mapping[Any, Verdict]) -> list[dict]:
    """사진 한 장에서 평가에 쓰는 간선. 예측 ±1 이고 정답 ±1 인 인접 간선만."""
    ablation = load_run_ablation()
    inputs = ablation.load_inputs(image_id)
    if not inputs.annotations:
        raise SystemExit(f"{image_id}: 주석이 없다 (data/annot)")
    if inputs.uncertainty is None:
        raise SystemExit(f"{image_id}: depth.npz 에 불확실도가 없다 ({inputs.source})")
    state = ablation.run_image(inputs, ablation.settings_of({}, {}))
    truth = ground_truth(inputs.annotations, verdicts)
    rows = []
    for e in state.edges:
        gt = truth.get((e["a"], e["b"]))
        if gt not in (1, -1) or e["direction"] == 0:
            continue
        f = e["features"]
        rows.append(
            {
                "image": image_id,
                "a": e["a"],
                "b": e["b"],
                "correct": int(e["direction"] == gt),
                "conf": e["confidence"],
                "dd": f["depth_diff"],
                "L": f["boundary_len_px"],
                "u": f["depth_uncertainty"],
            }
        )
    return rows


# --------------------------------------------------------------------------
# 평가
# --------------------------------------------------------------------------


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """P(맞힌 간선의 점수 > 틀린 간선의 점수). 동점은 반으로 센다. 한쪽이 없으면 nan."""
    y = np.asarray(y).astype(bool)
    n_pos, n_neg = int(y.sum()), int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = rankdata(score)
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def n_wrong_in_low(y: np.ndarray, score: np.ndarray, fraction: float) -> int:
    """점수 하위 ``fraction`` 안에 든 틀린 간선 수 (동점은 입력 순서)."""
    k = int(len(y) * fraction)
    low = np.argsort(score, kind="stable")[:k]
    return int((1 - np.asarray(y)[low]).sum())


def design(rows: list[dict], cols: tuple[str, ...]) -> np.ndarray:
    get = {
        "log_dd": lambda r: np.log(r["dd"]),  # 예측이 ±1 이면 |Δd| > δ > 0 이다
        "log_L": lambda r: np.log(r["L"]),  # 인접 쌍이면 L ≥ 1 이다
        "u": lambda r: r["u"],
    }
    return np.array([[get[c](r) for c in cols] for r in rows], dtype=float)


def fit_logistic(
    x: np.ndarray, y: np.ndarray, l2: float = 1.0, iters: int = 50
) -> np.ndarray:
    """로지스틱 회귀 (뉴턴법). 반환 [w..., bias]. 입력은 호출하는 쪽이 표준화한다.

    맞음과 틀림의 수가 크게 달라 두 부류의 가중치 합을 같게 둔다. bias 는 규제하지 않는다.
    """
    xb = np.c_[x, np.ones(len(x))]
    n_pos, n_neg = max(int(y.sum()), 1), max(int((1 - y).sum()), 1)
    sample_w = np.where(y == 1, 0.5 / n_pos, 0.5 / n_neg) * len(y)
    reg = np.eye(xb.shape[1]) * l2
    reg[-1, -1] = 0.0
    w = np.zeros(xb.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(xb @ w)))
        grad = xb.T @ (sample_w * (p - y)) + reg @ w
        hess = (xb * (sample_w * p * (1 - p))[:, None]).T @ xb + reg
        step = np.linalg.solve(hess + 1e-9 * np.eye(len(w)), grad)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return w


def image_folds(images: np.ndarray, n_folds: int, seed: int) -> list[np.ndarray]:
    """사진 id 를 섞어 ``n_folds`` 묶음으로 나눈다. 사진 수가 모자라면 사진 수만큼."""
    ids = np.unique(images)
    return np.array_split(
        np.random.default_rng(seed).permutation(ids), min(n_folds, len(ids))
    )


def cv_scores(
    x: np.ndarray, y: np.ndarray, images: np.ndarray, n_folds: int, seed: int
):
    """사진 단위 k-fold. 사진마다 그 사진을 뺀 나머지로 학습한 모델의 점수."""
    score = np.zeros(len(y))
    for fold in image_folds(images, n_folds, seed):
        test = np.isin(images, fold)
        mu, sd = x[~test].mean(0), x[~test].std(0) + 1e-12
        w = fit_logistic((x[~test] - mu) / sd, y[~test])
        score[test] = np.c_[(x[test] - mu) / sd, np.ones(int(test.sum()))] @ w
    return score


def bootstrap_auc_diff(y, a, b, images, n_boot: int, seed: int = 0) -> dict:
    """AUC(a) − AUC(b). 사진을 복원 추출해 평균과 95 % 구간을 낸다."""
    rng = np.random.default_rng(seed)
    ids = np.unique(images)
    index = {i: np.flatnonzero(images == i) for i in ids}
    diffs = []
    for _ in range(n_boot):
        idx = np.concatenate([index[i] for i in rng.choice(ids, len(ids))])
        d = auc(y[idx], a[idx]) - auc(y[idx], b[idx])
        if not np.isnan(d):
            diffs.append(d)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "mean": float(np.mean(diffs)),
        "ci95": [float(lo), float(hi)],
        "n": len(diffs),
    }


def evaluate(rows: list[dict], *, n_folds: int, n_repeats: int, n_boot: int) -> dict:
    y = np.array([r["correct"] for r in rows])
    images = np.array([r["image"] for r in rows])
    single = {
        "임시식 |Δd|·L": np.array([r["conf"] for r in rows], dtype=float),
        "|Δd| 만": np.array([r["dd"] for r in rows], dtype=float),
        "L 만": np.array([r["L"] for r in rows], dtype=float),
        "u 만": np.array([r["u"] for r in rows], dtype=float),
    }
    table: dict[str, dict] = {name: {"auc": auc(y, s)} for name, s in single.items()}
    for name, cols in FEATURE_SETS.items():
        x = design(rows, cols)
        aucs = [
            auc(y, cv_scores(x, y, images, n_folds, seed)) for seed in range(n_repeats)
        ]
        table[name] = {"auc": float(np.mean(aucs)), "sd": float(np.std(aucs))}

    temp, dd = single["임시식 |Δd|·L"], single["|Δd| 만"]
    wrong, right = y == 0, y == 1
    cols = FEATURE_SETS["학습 log|Δd| + log L + u"]
    x = design(rows, cols)
    mu, sd = x.mean(0), x.std(0) + 1e-12
    w = fit_logistic((x - mu) / sd, y)
    weights = dict(zip(cols, (w[:-1] / sd).tolist(), strict=True))
    weights["bias"] = float(w[-1] - (w[:-1] * mu / sd).sum())
    return {
        "n_images": len(np.unique(images)),
        "n_edges": len(y),
        "n_wrong": int(wrong.sum()),
        "accuracy": float(y.mean()),
        "auc": table,
        "dd_minus_temp": bootstrap_auc_diff(y, dd, temp, images, n_boot),
        "wrong_in_low": {
            f"{frac:g}": {
                "임시식 |Δd|·L": n_wrong_in_low(y, temp, frac),
                "|Δd| 만": n_wrong_in_low(y, dd, frac),
            }
            for frac in LOW_FRACTIONS
        },
        "median": {
            "dd": {
                "wrong": float(np.median(dd[wrong])),
                "right": float(np.median(dd[right])),
            },
            "L": {
                "wrong": float(np.median(single["L 만"][wrong])),
                "right": float(np.median(single["L 만"][right])),
            },
        },
        "weights_all_data": weights,
    }


def report(result: dict) -> str:
    lines = [
        (
            f"간선 {result['n_edges']} (사진 {result['n_images']}장) · "
            f"맞음 {result['accuracy']:.1%} · 틀림 {result['n_wrong']}"
        ),
        "",
        f"{'방식':26s} AUC",
    ]
    for name, v in result["auc"].items():
        sd = f" ± {v['sd']:.3f}" if "sd" in v else ""
        lines.append(f"{name:26s} {v['auc']:.3f}{sd}")
    d = result["dd_minus_temp"]
    lines += [
        "",
        (
            f"|Δd| 만 − 임시식: {d['mean']:+.3f} "
            f"(사진 부트스트랩 95 % [{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}])"
        ),
    ]
    for frac, v in result["wrong_in_low"].items():
        lines.append(
            f"신뢰도 하위 {float(frac):.0%} 에 든 틀린 간선: "
            + " · ".join(f"{k} {n}" for k, n in v.items())
            + f" (전체 {result['n_wrong']})"
        )
    m = result["median"]
    lines.append(
        f"중앙값 (틀림 / 맞음): |Δd| {m['dd']['wrong']:.3f} / {m['dd']['right']:.3f} · "
        f"L {m['L']['wrong']:.0f} / {m['L']['right']:.0f} px"
    )
    return "\n".join(lines)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--images",
        choices=IMAGE_SETS,
        default="direction_eval",
        help="사진 묶음 (run_ablation.IMAGE_SETS). judged 는 튜닝 사진이 들어가 참고값이다",
    )
    parser.add_argument("--verdicts", type=Path, help="판정 파일 (JSON)")
    parser.add_argument("--folds", type=int, default=5, help="사진 단위 k-fold 의 k")
    parser.add_argument(
        "--repeats", type=int, default=30, help="분할을 바꿔 반복하는 횟수"
    )
    parser.add_argument("--boot", type=int, default=2000, help="부트스트랩 횟수")
    parser.add_argument("--out", type=Path, default=OUT_DIR)
    args = parser.parse_args(argv)

    ids = load_run_ablation().IMAGE_SETS[args.images]()
    verdicts = load_verdicts(args.verdicts)
    unknown = sorted(set(verdicts) - set(ids))
    if unknown:
        raise SystemExit(f"판정 파일에 이 묶음에 없는 사진이 있다: {unknown}")
    rows: list[dict] = []
    for image_id in ids:
        rows += edge_rows(image_id, verdicts.get(image_id, {}))
    if not rows or all(r["correct"] for r in rows):
        raise SystemExit("틀린 간선이 없어 비교할 수 없다")

    result = evaluate(
        rows, n_folds=args.folds, n_repeats=args.repeats, n_boot=args.boot
    )
    print(report(result))
    doc = {
        "images": list(ids),
        "image_set": args.images,
        "verdicts": str(args.verdicts) if args.verdicts else None,
        "n_verdicts": sum(len(v) for v in verdicts.values()),
        "folds": args.folds,
        "repeats": args.repeats,
        "boot": args.boot,
        **result,
    }
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "fit.json"
    path.write_text(
        json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n"
    )
    print(f"→ {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

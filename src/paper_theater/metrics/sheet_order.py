"""최종 시트 순서 정확도 — 사람이 앞뒤를 정한 쌍이 최종 시트 맵에서 맞는 순서로 놓였는가.

담당: 이윤교 (정의 · 구현) · 받는 쪽: 이예은 (방법 비교 · 파레토) · 정아람 (데모 결과)

방향 정확도 (:mod:`metrics.direction`, G2) 는 **주석 라벨맵 위의** 인접 간선 방향을 잰다. 이 지표는
파이프라인을 끝까지 돌린 **최종 시트 맵**을 잰다 — 분할 · 병합 · 순환 처리 · 배정 · 재검사를 모두 거친
결과라서 방법 (제안 · 구간 DP · 깊이 기준선) 을 같은 잣대로 견줄 수 있다.

정답 (사람)
    :func:`ground_truth` — 방향 정확도와 같은 규칙으로 정한 쌍 정답 중 ±1 인 것만 쓴다. 정답 0
    (가림 없음) 은 시트 순서가 정해지지 않으므로 뺀다. ``occlusion_over_none=True`` 면 「가림 있음
    대 없음」 쌍 (응답이 한 방향 d 와 0 으로만 갈린 쌍) 의 정답을 d 로 본다 (주석 가이드 0.2).
    이 규칙은 결과를 넣은 값 · 뺀 값으로 함께 보고한다.

대응
    :func:`region_correspondence` — 주석 라벨맵의 영역마다, 같은 화소에서 가장 많이 겹치는 파이프라인
    영역 하나를 고른다 (음수 라벨은 미배정이라 세지 않는다).

판정 (쌍마다, 앞 영역 f · 뒤 영역 k 의 대응 영역 pf · pk, 시트 0 이 맨 앞)
    - ``merged``     pf == pk — 두 영역이 파이프라인에서 한 영역
    - ``correct``    sheet[pf] < sheet[pk]
    - ``same_sheet`` sheet[pf] == sheet[pk] (다른 영역)
    - ``reversed``   sheet[pf] > sheet[pk]
    - ``missing``    대응 영역이 없거나 시트 맵에 없다 — 분모에서 빼고 수를 센다

정확도 = correct / (n_pairs − missing). 표본은 쌍 수를 더한다 (:mod:`metrics._pool` 「합산이 주 값」).
튜닝 사진 (``io.sources.TUNING_SAMPLE``) 은 방향 정확도와 같이 뺀다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np

from paper_theater.io.sources import TUNING_SAMPLE
from paper_theater.metrics._pool import ratio
from paper_theater.metrics.direction import Verdict, normalize_pair

__all__ = [
    "SheetOrderResult",
    "aggregate_sheet_order",
    "ground_truth",
    "region_correspondence",
    "sheet_order_accuracy",
]

Pair = tuple[int, int]
_ANNOT = (1, -1, 0, None)


def ground_truth(
    annotations: Mapping[str, Mapping[Any, int | None]],
    verdicts: Mapping[Any, Verdict],
    *,
    occlusion_over_none: bool = False,
) -> tuple[dict[Pair, int], int]:
    """쌍 정답 ``{(a, b): ±1}`` (a < b, +1 = a 가 앞) 과 「가림 있음 대 없음」 규칙으로 정한 쌍 수.

    순서는 :func:`metrics.direction.direction_accuracy` 와 같다 — 한 명이라도 모름이면 정답 없음,
    판정이 있으면 판정, 응답 2명 이상 만장일치면 그 답, 응답 1명이면 그 답, 그 밖에는 판정 대기.
    정답 0 · 판정 불가 · 판정 대기 쌍은 돌려주지 않는다.
    """
    annot: dict[str, dict[Pair, int | None]] = {}
    for who, responses in annotations.items():
        out: dict[Pair, int | None] = {}
        for key, d in responses.items():
            if d not in _ANNOT:
                raise ValueError(f"주석 {who}: direction 은 {_ANNOT} 중 하나 — {key}: {d!r}")
            pair, d = normalize_pair(key[0], key[1], d)
            if pair in out and out[pair] != d:
                raise ValueError(f"주석 {who}: 쌍 {pair} 에 서로 다른 응답이 있다")
            out[pair] = d
        annot[who] = out
    verd: dict[Pair, int | None] = {}
    for key, v in verdicts.items():
        pair, d = normalize_pair(key[0], key[1], v.direction)
        if pair in verd:
            raise ValueError(f"판정: 쌍 {pair} 이 두 번 있다")
        verd[pair] = d

    gt: dict[Pair, int] = {}
    n_rule = 0
    for pair in sorted(set(verd).union(*(set(r) for r in annot.values()))):
        responses = [r[pair] for r in annot.values() if pair in r]
        if any(r is None for r in responses):
            continue
        if pair in verd:
            d = verd[pair]
        elif len(set(responses)) == 1:
            d = responses[0]  # 응답 1명 (단일 주석) 도 여기
        elif occlusion_over_none and 0 in responses and len(set(responses) - {0}) == 1:
            d = next(r for r in responses if r != 0)
            n_rule += 1
        else:
            continue
        if d in (1, -1):
            gt[pair] = d
    return gt, n_rule


def region_correspondence(annot_labels: np.ndarray, pipe_labels: np.ndarray) -> dict[int, int]:
    """주석 영역 → 가장 많이 겹치는 파이프라인 영역. 겹치는 (음수 아닌) 화소가 없으면 빠진다."""
    a = np.asarray(annot_labels)
    p = np.asarray(pipe_labels)
    if a.shape != p.shape:
        raise ValueError(f"라벨맵 크기가 다르다: 주석 {a.shape} ≠ 파이프라인 {p.shape}")
    ok = (a >= 0) & (p >= 0)
    a, p = a[ok].astype(np.int64), p[ok].astype(np.int64)
    if a.size == 0:
        return {}
    # (주석, 파이프라인) 쌍의 화소 수 → 주석마다 최댓값. 동률이면 작은 파이프라인 id
    key = a * (int(p.max()) + 1) + p
    uniq, cnt = np.unique(key, return_counts=True)
    ua, up = uniq // (int(p.max()) + 1), uniq % (int(p.max()) + 1)
    order = np.lexsort((up, -cnt, ua))
    out: dict[int, int] = {}
    for i in order:
        out.setdefault(int(ua[i]), int(up[i]))
    return out


@dataclass(frozen=True)
class SheetOrderResult:
    image_id: str
    n_pairs: int
    """정답 ±1 인 쌍."""
    correct: int
    same_sheet: int
    merged: int
    reversed: int
    missing: int
    """대응 영역이 없거나 시트 맵에 없어 분모에서 뺀 쌍."""
    n_gt_rule: int = 0
    """정답을 「가림 있음 대 없음」 규칙으로 정한 쌍 (n_pairs 에 포함)."""

    @property
    def n_scored(self) -> int:
        return self.n_pairs - self.missing

    @property
    def accuracy(self) -> float | None:
        return ratio(self.correct, self.n_scored)


def sheet_order_accuracy(
    gt: Mapping[Pair, int],
    correspondence: Mapping[int, int],
    sheet: Mapping[int, int],
    image_id: str,
    *,
    n_gt_rule: int = 0,
) -> SheetOrderResult:
    """사진 한 장. ``gt`` 는 :func:`ground_truth`, ``sheet`` 는 파이프라인 영역 → 시트 (최종)."""
    if image_id in TUNING_SAMPLE:
        raise ValueError(
            f"{image_id} 는 파라미터 튜닝에 쓴 사진이라 평가에서 뺀다 (io/sources.py TUNING_SAMPLE)"
        )
    c = dict.fromkeys(("correct", "same_sheet", "merged", "reversed", "missing"), 0)
    for (a, b), d in gt.items():
        if d not in (1, -1):
            raise ValueError(f"정답은 ±1 만 — {(a, b)}: {d!r}")
        front, back = (a, b) if d == 1 else (b, a)
        pf, pk = correspondence.get(front), correspondence.get(back)
        if pf is None or pk is None:
            c["missing"] += 1
        elif pf == pk:
            c["merged"] += 1
        elif pf not in sheet or pk not in sheet:
            c["missing"] += 1
        elif sheet[pf] < sheet[pk]:
            c["correct"] += 1
        elif sheet[pf] == sheet[pk]:
            c["same_sheet"] += 1
        else:
            c["reversed"] += 1
    return SheetOrderResult(image_id, len(gt), n_gt_rule=n_gt_rule, **c)


def aggregate_sheet_order(results: Iterable[SheetOrderResult]) -> SheetOrderResult:
    """표본 합산 — 쌍 수를 더한다."""
    rs = list(results)
    fields = ("n_pairs", "correct", "same_sheet", "merged", "reversed", "missing", "n_gt_rule")
    return SheetOrderResult("(합산)", **{f: sum(getattr(r, f) for r in rs) for f in fields})

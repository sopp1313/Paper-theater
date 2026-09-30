"""방향 정확도 (G2, docs/metrics.md 「방향 정확도」).

담당: 이예은 (지표) · 주석 도구는 이윤교 (``tools/annotate/agreement.py`` 가 이 모듈을 부른다)

입력은 셋이다.

- **판정 전 주석** — 주석자별 {(a, b): +1 · −1 · 0 · None}. κ 와 「모름」 제외에 쓴다
- **판정** — 의견이 갈린 쌍의 확정 정답과 근거 (:class:`Verdict`). 판정은 다수결이
  아니다 — 셋이 모두 달라도 판정이 정할 수 있고, 판정으로도 가이드로도 정할 수 없으면
  ``direction=None`` 으로 둔다
- **예측** — relation.json 의 인접 간선 (:func:`pred_from_relation`)

정답(GT)은 위에서부터 처음 걸리는 것으로 정한다.

1. 주석자 중 한 명이라도 「모름」 → 정답 없음 (정확도와 κ 모두에서 제외. 판정 · 만장일치보다 우선)
2. 판정 파일에 있는 쌍 → **판정** (만장일치여도 판정자가 뒤집었으면 판정을 따른다)
3. 응답한 주석자가 2명 이상이고 모두 같다 → **만장일치** 답 (전원 0 이면 GT 0).
   응답한 사람 수로 센다 — 주석자 전원이 응답했으면 ``n_gt_unanimous``, 일부만 응답했으면
   (3명 중 2명 등) ``n_gt_unanimous_partial`` 로 따로 센다
4. 응답한 주석자가 1명 → 그 답. **단일 주석**으로 따로 센다
5. 의견이 갈렸는데 판정이 없다 → 정답 없음 (판정 대기로 센다)

**두 `0` 은 뜻이 다르다.** 주석의 `0` 은 「가림 없음」, 예측의 `0` 은 「방향 미정」이다.

- 주석자 중 한 명이라도 「모름」 — 정확도와 κ **모두**에서 뺀다
- 판정 불가 — 정확도에서 빼고 「가이드 보완 목록」으로 낸다 (κ 에는 남는다)
- 정답 `0` — 분모에서 뺀다. 예측이 ±1 이면 **허위 가림**으로 센다
- 예측 `0` — 판정값에서는 오답(miss), 참고값에서는 분모에서 뺀다
- 예측에 없는 쌍 — 분모에서 빼고 수를 센다

쌍 정규화 — **주석과 판정은 a > b 로 들어와도 뒤집어 맞춘다** ((7, 3) 의 +1 은 (3, 7) 의
−1). **relation.json 의 a ≥ b 는 ``ValueError``** 다 — 그쪽은 생성기가 a < b 를 보장하는
계약이라 어긋나면 파일이 잘못된 것이다. ``assert`` 는 ``python -O`` 에서 꺼지므로 쓰지 않는다.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from paper_theater.io.sources import TUNING_SAMPLE
from paper_theater.metrics._pool import ratio

__all__ = [
    "DirectionResult",
    "DirectionSummary",
    "Verdict",
    "aggregate_direction",
    "direction_accuracy",
    "fleiss_kappa",
    "normalize_pair",
    "pred_from_relation",
]

Pair = tuple[int, int]
_ANNOT = (1, -1, 0, None)
_PRED = (1, -1, 0)
_KAPPA_CATEGORIES = (1, -1, 0)


# ---------------------------------------------------------------------------
# 정규화
# ---------------------------------------------------------------------------


def normalize_pair(a: int, b: int, direction: int | None) -> tuple[Pair, int | None]:
    """주석 · 판정의 쌍을 a < b 로 맞춘다. 뒤집으면 부호도 뒤집는다 (0 · None 은 그대로)."""
    a, b = int(a), int(b)
    if a == b:
        raise ValueError(f"같은 영역끼리의 쌍이다: ({a}, {b})")
    if a < b:
        return (a, b), direction
    return (b, a), (-direction if direction else direction)


def _normalize_annotations(
    responses: Mapping[Any, int | None], who: str
) -> dict[Pair, int | None]:
    out: dict[Pair, int | None] = {}
    for key, d in responses.items():
        if d not in _ANNOT:
            raise ValueError(
                f"주석 {who}: direction 은 {_ANNOT} 중 하나 — {key}: {d!r}"
            )
        pair, d = normalize_pair(key[0], key[1], d)
        if pair in out and out[pair] != d:
            raise ValueError(f"주석 {who}: 쌍 {pair} 에 서로 다른 응답이 있다")
        out[pair] = d
    return out


@dataclass(frozen=True)
class Verdict:
    """판정 결과 하나. ``direction=None`` 은 판정으로도 가이드로도 정할 수 없었다는 뜻."""

    direction: int | None
    basis: str = ""
    """근거 (판정 메모, 적용한 가이드 규칙 등)."""

    def __post_init__(self) -> None:
        if self.direction not in _ANNOT:
            raise ValueError(
                f"판정: direction 은 {_ANNOT} 중 하나 — {self.direction!r}"
            )


def _normalize_verdicts(verdicts: Mapping[Any, Verdict]) -> dict[Pair, Verdict]:
    out: dict[Pair, Verdict] = {}
    for key, v in verdicts.items():
        pair, d = normalize_pair(key[0], key[1], v.direction)
        if pair in out:
            raise ValueError(f"판정: 쌍 {pair} 이 두 번 있다")
        out[pair] = Verdict(d, v.basis)
    return out


def pred_from_relation(doc: Mapping[str, Any]) -> dict[Pair, int]:
    """relation.json 의 인접 간선 → {(a, b): direction}. a<b 가 아니거나 중복이면 ValueError."""
    out: dict[Pair, int] = {}
    for e in doc["edges"]:
        if e.get("kind", "adjacent") != "adjacent":
            continue
        _check_relation_pair(e["a"], e["b"])
        key = (int(e["a"]), int(e["b"]))
        if key in out:
            raise ValueError(f"relation.json: 쌍 {key} 이 두 번 있다")
        d = e["direction"]
        if d not in _PRED:
            raise ValueError(
                f"relation.json: direction 은 {_PRED} 중 하나 — {key}: {d!r}"
            )
        out[key] = d
    return out


def _check_relation_pair(a: Any, b: Any) -> None:
    if int(a) >= int(b):
        raise ValueError(f"relation.json: 쌍은 a < b 여야 한다 — ({a}, {b})")


# ---------------------------------------------------------------------------
# κ
# ---------------------------------------------------------------------------


def fleiss_kappa(rows: Iterable[Iterable[int]]) -> float | None:
    """rows[i] = 그 쌍에 대한 평가자들의 응답 (+1 · −1 · 0). 평가자 수는 쌍마다 같아야 한다.

    쌍이 없거나 평가자가 1명이거나 전부 한 범주면 None (정의되지 않는다).
    """
    rows = [list(r) for r in rows]
    if not rows:
        return None
    n = len(rows[0])
    if any(len(r) != n for r in rows):
        raise ValueError("평가자 수가 쌍마다 같아야 한다")
    if n < 2:
        return None
    counts = [Counter(r) for r in rows]
    p_i = [
        (sum(c[k] ** 2 for k in _KAPPA_CATEGORIES) - n) / (n * (n - 1)) for c in counts
    ]
    p_bar = sum(p_i) / len(rows)
    p_j = [sum(c[k] for c in counts) / (len(rows) * n) for k in _KAPPA_CATEGORIES]
    pe = sum(p * p for p in p_j)
    if pe == 1.0:
        return None
    return (p_bar - pe) / (1 - pe)


# ---------------------------------------------------------------------------
# 사진 한 장
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectionResult:
    image_id: str
    annotators: tuple[str, ...]
    n_pairs: int
    """주석이나 판정에 나온 쌍 전부."""
    n_unknown: int
    """한 명이라도 모름 — 정확도와 κ 모두에서 뺀 쌍."""
    n_undecidable: int
    """판정 불가 — 정확도에서 뺀 쌍."""
    n_awaiting_verdict: int
    """의견이 갈렸는데 판정이 없는 쌍 — 정확도에서 뺀다."""
    n_gt_verdict: int
    """정답을 판정에서 가져온 쌍 (판정 불가 포함)."""
    n_gt_unanimous: int
    """정답을 **주석자 전원** 만장일치에서 가져온 쌍."""
    n_gt_unanimous_partial: int
    """정답을 **일부 주석자**(2명 이상, 전원 아님)의 만장일치에서 가져온 쌍. n_gt_unanimous 와 겹치지 않는다."""
    n_gt_single: int
    """정답을 **단일 주석**에서 가져온 쌍. 일치도 검증이 없는 정답이라 따로 보고한다."""
    n_kappa_excluded_partial: int
    """응답자가 주석자 전원이 아니라 κ 에서 뺀 쌍 (Fleiss κ 는 쌍마다 응답자 수가 같아야 한다).
    모름으로 이미 뺀 쌍은 들어가지 않는다. 정확도에는 영향이 없다."""
    n_no_occlusion: int
    """판정 0 이라 분모에서 뺀 쌍 (예측이 있는 것만)."""
    n_false_occlusion: int
    """판정 0 인데 예측이 ±1."""
    n_not_in_pred: int
    """예측에 없는 쌍. 라벨맵이 같으면 0 이어야 한다."""
    hit: int
    miss: int
    """예측 0 을 포함한 오답."""
    undecided: int
    """판정 ±1 인데 예측 0."""
    kappa_rows: tuple[tuple[int, ...], ...] = field(repr=False)
    """κ 에 들어간 쌍의 판정 전 응답 (annotators 순서)."""
    guide_backlog: tuple[tuple[Pair, str], ...] = ()
    """가이드 보완 목록 — 판정 불가 쌍과 근거."""

    @property
    def judged_acc(self) -> float | None:
        """판정값 — 예측 0 은 오답."""
        return ratio(self.hit, self.hit + self.miss)

    @property
    def ref_acc(self) -> float | None:
        """참고값 — 예측 0 을 분모에서 뺀다."""
        return ratio(self.hit, self.hit + self.miss - self.undecided)

    @property
    def coverage(self) -> float | None:
        """참고값의 적용률 — 예측이 방향을 낸 비율."""
        return ratio(self.hit + self.miss - self.undecided, self.hit + self.miss)

    @property
    def false_occlusion_rate(self) -> float | None:
        return ratio(self.n_false_occlusion, self.n_no_occlusion)

    @property
    def kappa(self) -> float | None:
        """Fleiss' κ — 판정 전 주석, 모름 쌍 제외."""
        return fleiss_kappa(self.kappa_rows)


def direction_accuracy(
    annotations: Mapping[str, Mapping[Any, int | None]],
    verdicts: Mapping[Any, Verdict],
    pred: Mapping[Pair, int],
    image_id: str,
) -> DirectionResult:
    """사진 한 장.

    ``annotations`` 는 **판정 전** 주석이어야 한다 (docs/metrics.md — κ 는 판정 전
    주석이 보존된 표본에서만). ``pred`` 는 :func:`pred_from_relation` 의 결과.
    """
    if image_id in TUNING_SAMPLE:
        raise ValueError(
            f"{image_id} 는 파라미터 튜닝에 쓴 사진이라 방향 정확도 평가에서 뺀다 "
            "(io/sources.py TUNING_SAMPLE)"
        )
    for a, b in pred:
        _check_relation_pair(a, b)

    who = tuple(sorted(annotations))
    annot = {w: _normalize_annotations(annotations[w], w) for w in who}
    verd = _normalize_verdicts(verdicts)
    pairs = sorted(set(verd).union(*(set(r) for r in annot.values())))

    unknown = undecidable = awaiting = kappa_partial = 0
    n_verdict = n_unanimous = n_unanimous_partial = n_single = 0
    no_occ = false_occ = missing = hit = miss = undecided = 0
    kappa_rows: list[tuple[int, ...]] = []
    backlog: list[tuple[Pair, str]] = []
    for pair in pairs:
        responses = [annot[w][pair] for w in who if pair in annot[w]]
        if any(r is None for r in responses):
            unknown += 1  # 정확도와 κ 모두에서 뺀다
            continue
        if len(responses) == len(who):
            kappa_rows.append(tuple(responses))
        else:
            kappa_partial += 1

        v = verd.get(pair)
        if v is not None:
            n_verdict += 1
            if v.direction is None:
                undecidable += 1
                backlog.append((pair, v.basis))
                continue
            gt = v.direction
        elif len(responses) >= 2 and len(set(responses)) == 1:
            if len(responses) == len(who):
                n_unanimous += 1
            else:
                n_unanimous_partial += 1
            gt = responses[0]
        elif len(responses) == 1:
            n_single += 1
            gt = responses[0]
        else:
            awaiting += 1
            continue
        if pair not in pred:
            missing += 1
            continue
        got = pred[pair]
        if gt == 0:
            no_occ += 1
            false_occ += got != 0
        elif got == gt:
            hit += 1
        else:
            miss += 1
            undecided += got == 0

    return DirectionResult(
        image_id=image_id,
        annotators=who,
        n_pairs=len(pairs),
        n_unknown=unknown,
        n_undecidable=undecidable,
        n_awaiting_verdict=awaiting,
        n_gt_verdict=n_verdict,
        n_gt_unanimous=n_unanimous,
        n_gt_unanimous_partial=n_unanimous_partial,
        n_gt_single=n_single,
        n_kappa_excluded_partial=kappa_partial,
        n_no_occlusion=no_occ,
        n_false_occlusion=false_occ,
        n_not_in_pred=missing,
        hit=hit,
        miss=miss,
        undecided=undecided,
        kappa_rows=tuple(kappa_rows),
        guide_backlog=tuple(backlog),
    )


# ---------------------------------------------------------------------------
# 표본
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DirectionSummary:
    """표본 합산 — 쌍 수를 더하고, κ 는 모든 사진의 쌍을 한 표로 모아 계산한다."""

    total: DirectionResult
    n_images: int
    guide_backlog: tuple[tuple[str, Pair, str], ...]
    """(image_id, 쌍, 근거)."""


_SUM_FIELDS = (
    "n_pairs", "n_unknown", "n_undecidable", "n_awaiting_verdict",
    "n_gt_verdict", "n_gt_unanimous", "n_gt_unanimous_partial", "n_gt_single",
    "n_kappa_excluded_partial",
    "n_no_occlusion", "n_false_occlusion", "n_not_in_pred", "hit", "miss", "undecided",
)  # fmt: skip


def aggregate_direction(results: Iterable[DirectionResult]) -> DirectionSummary:
    rs = list(results)
    who = {r.annotators for r in rs}
    if len(who) > 1:
        raise ValueError(f"사진마다 주석자가 다르다 — κ 를 한 표로 모을 수 없다: {who}")
    sums = {f: sum(getattr(r, f) for r in rs) for f in _SUM_FIELDS}
    total = DirectionResult(
        "(합산)",
        next(iter(who), ()),
        kappa_rows=tuple(row for r in rs for row in r.kappa_rows),
        guide_backlog=tuple(item for r in rs for item in r.guide_backlog),
        **sums,
    )
    backlog = tuple((r.image_id, p, basis) for r in rs for p, basis in r.guide_backlog)
    return DirectionSummary(total, len(rs), backlog)

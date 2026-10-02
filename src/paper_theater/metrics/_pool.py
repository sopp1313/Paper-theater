"""표본 집계 — 합산이 주 값, 이미지 평균은 참고 (docs/metrics.md 「공통」)."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass


def ratio(num: float, den: float) -> float | None:
    # 분모 0 은 「잴 수 없음」이다. 0 과 구분한다
    return num / den if den else None


@dataclass(frozen=True)
class Pooled:
    pooled: float | None
    """Σ분자 / Σ분모. 주 값."""
    image_mean: float | None
    """이미지별 비율의 평균. 분모 0 인 이미지는 빠진다. 참고값."""
    num: float
    den: float
    n_images: int
    n_undefined: int
    """분모 0 이라 이미지 평균에서 빠진 이미지 수."""


def pool(pairs: Iterable[tuple[float, float]]) -> Pooled:
    """(분자, 분모) 쌍들을 모은다."""
    pairs = list(pairs)
    per_image = [ratio(n, d) for n, d in pairs]
    defined = [r for r in per_image if r is not None]
    num = sum(n for n, _ in pairs)
    den = sum(d for _, d in pairs)
    return Pooled(
        pooled=ratio(num, den),
        image_mean=sum(defined) / len(defined) if defined else None,
        num=num,
        den=den,
        n_images=len(pairs),
        n_undefined=len(per_image) - len(defined),
    )


def sheet_of(sheet: Mapping[int, int], rid: int) -> int:
    """배정에 없는 영역은 조용히 넘기지 않는다."""
    try:
        return sheet[rid]
    except KeyError:
        raise ValueError(f"region {rid} 에 시트가 배정되지 않았다") from None

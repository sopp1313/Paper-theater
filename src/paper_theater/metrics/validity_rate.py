"""제조 유효성 통과율 (제안서 8절, J3-12 · J5-3).

    통과율 = 1 − 위반 조각 수 / 전체 조각 수

조각은 배정의 영역 하나다 (``geometry/validity.py`` 머리말). 한 영역이 여러 위반에 걸려도 한 번만
센다. 프레임 · 탭에만 걸친 위반 (``frame``) 은 영역이 아니라 분모 · 분자 어디에도 넣지 않는다.

마스크 단계와 SVG 단계는 분모가 같다 (같은 배정의 같은 영역). 그래서 두 단계의 위반 영역 집합을
빼 보면 벡터화 · 탭 삽입에서 **새로 생긴** 위반과 **사라진** 위반을 가를 수 있다 (:func:`compare`).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass

from paper_theater.geometry.validity import SheetResult, Violation

__all__ = ["ImageValidity", "compare", "summarize", "validity_rate"]


def validity_rate(n_pieces: int, n_violating: int) -> float:
    """1 − 위반 / 전체. 조각이 없으면 ValueError."""
    if n_pieces <= 0:
        raise ValueError(f"조각이 없다: {n_pieces}")
    if not 0 <= n_violating <= n_pieces:
        raise ValueError(f"위반 조각 수 {n_violating} 가 0..{n_pieces} 밖이다")
    return 1.0 - n_violating / n_pieces


@dataclass(frozen=True)
class ImageValidity:
    stage: str
    """'mask' 또는 'svg' (또는 비교용 이름)."""
    n_pieces: int
    violating: frozenset[int]
    """위반한 영역 id."""
    by_kind: dict[str, int]
    """위반 종류별 위반 영역 수 (thin · isolated · missing). 한 영역이 여러 종류에 들 수 있다."""
    n_frame: int
    """프레임 · 탭에만 걸친 가는 부분 수 (통과율에 안 넣음)."""
    violations: tuple[Violation, ...]

    @property
    def n_violating(self) -> int:
        return len(self.violating)

    @property
    def rate(self) -> float:
        return validity_rate(self.n_pieces, self.n_violating)


def summarize(stage: str, sheets: Iterable[SheetResult]) -> ImageValidity:
    """사진 한 장의 시트 결과를 모아 통과율을 낸다. 분모 = 모든 시트에 배정된 영역 수."""
    sheets = list(sheets)
    pieces = {r for s in sheets for r in s.regions}
    violations = tuple(v for s in sheets for v in s.violations)
    kinds: dict[str, set[int]] = {}
    for v in violations:
        if v.kind != "frame":
            kinds.setdefault(v.kind, set()).update(v.regions)
    violating = frozenset(r for s in sheets for r in s.violating)
    return ImageValidity(
        stage=stage,
        n_pieces=len(pieces),
        violating=violating,
        by_kind={k: len(kinds.get(k, ())) for k in ("thin", "isolated", "missing")},
        n_frame=Counter(v.kind for v in violations)["frame"],
        violations=violations,
    )


def compare(before: ImageValidity, after: ImageValidity) -> dict[str, list[int]]:
    """두 단계의 위반 영역 비교. ``added`` 는 after 에서 새로 생긴 것, ``removed`` 는 없어진 것."""
    if before.n_pieces != after.n_pieces:
        raise ValueError(f"조각 수가 다르다: {before.n_pieces} ≠ {after.n_pieces}")
    return {
        "added": sorted(after.violating - before.violating),
        "removed": sorted(before.violating - after.violating),
        "both": sorted(before.violating & after.violating),
    }

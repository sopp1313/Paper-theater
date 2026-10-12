"""Y3-8 최적성 갭 (docs/metrics.md).

담당: 이예은 · 작업 항목: Y3-8

    주 값 B   (C_g − LB) / C_g       LB = 정수계획의 최선 하한
    참고  A   (C_g − C*) / C*        C* = 증명된 최적값. 증명된 이미지만

C 는 두 방법이 최적화하는 목적함수와 같아야 한다. 지금은 ``violated_w`` (px) 이고,
그리디와 정수계획을 같은 scope · k_max 로 푼다. 정수계획 쪽(``graph/assign_ilp.py``)은
:class:`ExactSolveResult` 를 돌려준다. 이 모듈은 그 숫자만 받으므로 풀이 구현과 무관하다.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

__all__ = [
    "ExactSolveResult",
    "GapResult",
    "GapSummary",
    "aggregate_gap",
    "optimality_gap",
]

_TOL = 1e-9
"""부동소수 비교 여유 (상대). 비용이 px 단위 w 합이라 이 정도면 충분하다."""


@dataclass(frozen=True)
class ExactSolveResult:
    """정수계획 배정의 결과. ``graph/assign_ilp.py`` 가 이 형으로 돌려준다."""

    cost: float
    """찾은 해의 목적값 (C). 해를 못 찾았으면 inf."""
    lower_bound: float
    """최선 하한 (LB). 증명되면 cost 와 같다."""
    proven: bool
    """최적성 증명 여부. 정점 수 상한 초과나 시간 초과면 False."""
    sheet: dict[int, int] | None = None
    """찾은 배정. 해가 없으면 None."""
    n_cuts: int = 0
    """연결성 절단면을 건 성분 수 (1 · 2 단계 합). 연결성 없이 풀었으면 0."""
    n_rounds: int = 0
    """1 단계에서 정수계획을 푼 횟수 (절단면을 더할 때마다 다시 푼다). 풀지 않았으면 0."""
    n_vertices: int = 0
    """정수계획에 들어간 정점 수. 연결성이 있으면 같은 시트에 놓일 수밖에 없는 영역을 합친 뒤의 수다."""

    def __post_init__(self) -> None:
        if not self.lower_bound >= 0.0:  # nan 도 거부
            raise ValueError(f"lower_bound must be >= 0, got {self.lower_bound}")
        if self.lower_bound > self.cost * (1 + _TOL) + _TOL:
            raise ValueError(f"lower_bound {self.lower_bound} > cost {self.cost}")
        if self.proven and not math.isclose(
            self.cost, self.lower_bound, rel_tol=1e-6, abs_tol=1e-9
        ):
            raise ValueError(
                f"proven 인데 cost {self.cost} ≠ lower_bound {self.lower_bound}"
            )


RefStatus = Literal["ok", "unproven", "zero_optimum"]


@dataclass(frozen=True)
class GapResult:
    image_id: str | None
    c_greedy: float
    lower_bound: float
    c_star: float | None
    """증명된 최적값. 증명되지 않았으면 None."""
    main_b: float
    ref_a: float | None
    ref_status: RefStatus
    """ok · unproven (A 에서 제외) · zero_optimum (C* = 0 < C_g, A 정의 불가)."""
    greedy_zero: bool
    """C_g = 0 이라 B = 0 으로 둔 경우."""


def optimality_gap(
    c_greedy: float, exact: ExactSolveResult, image_id: str | None = None
) -> GapResult:
    if not c_greedy >= 0.0:
        raise ValueError(f"c_greedy must be >= 0, got {c_greedy}")
    lb = exact.lower_bound
    # LB 가 그리디보다 크면 두 풀이의 범위(scope · k_max)가 다르다. 값을 내면 거짓이 된다
    if lb > c_greedy * (1 + _TOL) + _TOL:
        raise ValueError(
            f"lower_bound {lb} > c_greedy {c_greedy}: 그리디와 정수계획의 scope · k_max 가 같은지 확인할 것"
        )
    greedy_zero = c_greedy == 0.0
    main_b = 0.0 if greedy_zero else max(0.0, (c_greedy - lb) / c_greedy)

    c_star = exact.cost if exact.proven else None
    if c_star is None:
        ref_a, status = None, "unproven"
    elif c_star == 0.0:
        ref_a, status = (0.0, "ok") if greedy_zero else (None, "zero_optimum")
    else:
        ref_a, status = max(0.0, (c_greedy - c_star) / c_star), "ok"
    return GapResult(image_id, c_greedy, lb, c_star, main_b, ref_a, status, greedy_zero)


@dataclass(frozen=True)
class GapSummary:
    main_b: float | None
    """(ΣC_g − ΣLB) / ΣC_g. 주 값. ΣC_g = 0 이면 0 (전부 최적)."""
    ref_a: float | None
    """증명된 이미지만 (ΣC_g − ΣC*) / ΣC*. C* = 0 < C_g 인 이미지는 빠진다."""
    b_median: float | None
    b_max: float | None
    a_median: float | None
    a_max: float | None
    n_images: int
    n_unproven: int
    n_zero_optimum: int
    """C* = 0 < C_g 라 A 가 정의되지 않은 이미지 수."""
    n_greedy_zero: int


def _median(xs: list[float]) -> float | None:
    return statistics.median(xs) if xs else None


def aggregate_gap(results: Iterable[GapResult]) -> GapSummary:
    """주 값은 표본 합산. 이미지별 중앙값 · 최댓값은 참고."""
    rs = list(results)
    sum_g = sum(r.c_greedy for r in rs)
    sum_lb = sum(r.lower_bound for r in rs)
    main_b = None if not rs else (0.0 if sum_g == 0 else (sum_g - sum_lb) / sum_g)

    ok = [r for r in rs if r.ref_status == "ok"]
    sum_g_ok = sum(r.c_greedy for r in ok)
    sum_star = sum(r.c_star for r in ok)
    if not ok:
        ref_a = None
    elif sum_star == 0:
        ref_a = 0.0  # ok 이면서 C* = 0 은 C_g = 0 뿐이다
    else:
        ref_a = (sum_g_ok - sum_star) / sum_star

    bs = [r.main_b for r in rs]
    as_ = [r.ref_a for r in ok]
    return GapSummary(
        main_b=main_b,
        ref_a=ref_a,
        b_median=_median(bs),
        b_max=max(bs, default=None),
        a_median=_median(as_),
        a_max=max(as_, default=None),
        n_images=len(rs),
        n_unproven=sum(r.ref_status == "unproven" for r in rs),
        n_zero_optimum=sum(r.ref_status == "zero_optimum" for r in rs),
        n_greedy_zero=sum(r.greedy_zero for r in rs),
    )

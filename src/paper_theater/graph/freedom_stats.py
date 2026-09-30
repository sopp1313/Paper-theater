"""Y3-1 — 시트 배치 자유도 (docs/gates.md 「Y3-1 자유도」).

정점의 자유도 freedom(v) = latest − earliest + 1 은 K 장 안에서 v 를 놓을 수 있는
시트 수다 (``bounds.freedom``). 순환이 있으면 위상 정렬이 없어 바로 계산할 수 없으므로
DAG 를 먼저 만든다.

- **판정값 (순환 처리 A)** — 인접 간선(adj)만으로 ``greedy_assign`` 을 돌려 얻은 DAG
  (``GreedyAssignment.dag``). K = 그 DAG 의 최소 시트 수에서 freedom ≥ 2 인 정점 비율.
  표본 전체를 합산해 나눈다 (Σ freedom≥2 정점 / Σ 정점). **20 % 이상이면 통과.**
- **그래프** — G3 와 같이 병합 전(raw) 과 τ = 0.05 둘 다 (``supports.tau_graphs``).
  **두 그래프 모두 20 % 이상이어야 통과.**
- **참고값 (순환 처리 B)** — 비인접까지(all) 넣은 그래프를 SCC 로 축약해 같은 값을 낸다.

곡선은 K = 최소 시트 수부터 ``CFG.max_sheets_by_thickness`` 까지 (``bounds.freedom_curve``).
최소 시트 수가 두께 상한보다 크면 곡선은 비지만 판정값(K = 최소 시트 수)은 낸다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from paper_theater.graph.assign_greedy import greedy_assign
from paper_theater.graph.bounds import (
    condensed_freedom,
    condensed_min_sheets,
    freedom,
    freedom_curve,
    min_sheets,
)
from paper_theater.graph.cycles import scope_graph
from paper_theater.graph.structures import RegionGraph
from paper_theater.graph.supports import G3_TAUS, g3_verdict

FREEDOM_TAUS = G3_TAUS
"""docs/gates.md Y3-1 — 병합 전(raw) 과 τ = 0.05 모두 기준을 넘어야 통과."""

FREEDOM_MIN_PCT = 20.0
"""Y3-1 기준 — K = 최소 시트 수에서 freedom ≥ 2 정점 비율 [%] (이상이면 통과)."""

JUDGED_METHOD = "A_adj"
"""판정값: 순환 처리 A (그리디 DAG), 인접 간선. 참고값은 ``B_all``."""

METHODS = ("A_adj", "B_all")

FREEDOM_COLUMNS = ("image_id", "tau", "method", "k_min", "n_vertices", "n_free", "pct_free")
CURVE_COLUMNS = ("image_id", "tau", "method", "k", "n_vertices", "mean_freedom", "n_fixed")


def _row(image_id, method, k_min, f: Mapping[int, int]) -> dict[str, Any]:
    n = len(f)
    n_free = sum(1 for x in f.values() if x >= 2)
    return {
        "image_id": image_id,
        "method": method,
        "k_min": k_min,
        "n_vertices": n,
        "n_free": n_free,
        "pct_free": 100 * n_free / n if n else None,
    }


def freedom_rows(
    g: RegionGraph, k_max: int | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """한 이미지의 (자유도 줄 2개 — A_adj · B_all, 곡선 줄들).

    ``k_max`` 가 None 이면 ``CFG.max_sheets_by_thickness``. 그리디 배정의 접기
    (k_max) 는 DAG 에 영향을 주지 않는다 — DAG 는 접기 전이다.
    """
    if k_max is None:
        from paper_theater.config import CFG

        k_max = CFG.max_sheets_by_thickness

    dag = greedy_assign(g, "adj", k_max).dag
    all_g = scope_graph(g, "all")
    k_a, k_b = min_sheets(dag), condensed_min_sheets(all_g)
    rows = [
        _row(g.image_id, "A_adj", k_a, freedom(dag, k_a) if len(g) else {}),
        _row(g.image_id, "B_all", k_b, condensed_freedom(all_g, k_b) if len(g) else {}),
    ]
    curves = [
        {"image_id": g.image_id, "method": method, "n_vertices": len(g), **point}
        for method, points in (
            ("A_adj", freedom_curve(dag, k_max)),
            ("B_all", freedom_curve(all_g, k_max, condensed=True)),
        )
        for point in points
    ]
    # tau 열은 freedom_rows_by_tau 가 붙인다
    return rows, [{col: c[col] for col in CURVE_COLUMNS if col != "tau"} for c in curves]


def freedom_summary(rows: Iterable[Mapping[str, Any]], method: str = JUDGED_METHOD) -> dict[str, Any]:
    """표본 합산 freedom ≥ 2 비율. ``passed`` 는 판정 방법(A_adj)일 때만 채운다."""
    picked = [r for r in rows if r["method"] == method]
    n = sum(r["n_vertices"] for r in picked)
    n_free = sum(r["n_free"] for r in picked)
    pct = 100 * n_free / n if n else None
    return {
        "method": method,
        "num_images": len(picked),
        "n_vertices": n,
        "n_free": n_free,
        "pct_free": pct,
        "passed": (pct >= FREEDOM_MIN_PCT) if method == JUDGED_METHOD and pct is not None else None,
    }


def freedom_rows_by_tau(
    graphs: Iterable[tuple[str, Any, RegionGraph]], k_max: int | None = None
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """``supports.tau_graphs`` 결과마다 :func:`freedom_rows` — 줄마다 ``tau`` 열을 붙인다."""
    rows, curves = [], []
    for tau, _labels, g in graphs:
        r, c = freedom_rows(g, k_max)
        rows += [{"tau": tau, **x} for x in r]
        curves += [{"tau": tau, **x} for x in c]
    return rows, curves


def freedom_verdict(summaries: Mapping[str, Mapping[str, Any]]) -> bool | None:
    """τ 마다의 A_adj 요약 → 판정. **모든 τ 가 통과해야 통과** (G3 와 같은 규칙)."""
    return g3_verdict(summaries)

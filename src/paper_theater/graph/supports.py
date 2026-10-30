"""G3 — 고립 성분과 직선 지지의 절단 가시성 (docs/gates.md G3 「판정 기준 확정」).

정의는 docs/gates.md 가 정본이다. 여기는 그 정의를 그대로 옮긴 것이다.

층 (시트 대용)
--------------
인접 간선(``scope_graph(g, "adj")``)만으로 SCC 축약 후 최장경로 레벨
(``bounds.condensed_levels``). 0 층이 맨 앞. 방향 미정·deleted 는 층을 가르지 않으므로
방향 간선이 하나도 없는 영역은 전부 0 층에 몰린다 — ``num_unanchored`` 로 따로 낸다.

조각과 프레임
-------------
층마다 그 층 영역의 합집합을 4-연결 조각으로 나눈다. 화소 p 의 테두리 거리
b(p) = min(r, c, H−1−r, W−1−c), 조각의 테두리 거리는 그 최솟값이다.

=====  =================================  ======================  =======================
규칙   고립 성분                           프레임 가상 노드         조각–프레임 거리
=====  =================================  ======================  =======================
F0     조각 수 − 1 (프레임 무시)            없음                     —
F1     테두리 거리 > 0 인 조각 수            있음                     b
F2     테두리 거리 > w_f_px 인 조각 수       있음                     max(0, b − w_f_px)
=====  =================================  ======================  =======================

**판정값은 F2** 다. F2 는 J1-12(프레임 연결) 확정 전 임시 정의다. F0 / F1 은 참고값.

J — 확정 연결 기준 (J1-12, 2026-10-12, ``graph/connectivity.py``)
------------------------------------------------------------------
화소 4-연결 대신 재료 최소 폭 w_min (1 mm ≈ 7 px) 으로 잇는다 (``frame_connectivity``).

- 조각: 층 안에서 경계 길이 합이 w_min 이상인 영역끼리 이은 성분. 1 px 만 닿은 두 영역은
  다른 조각이다 — 실제로 자르면 떨어지므로.
- 프레임 고정: 조각의 영역 하나라도 프레임 띠 안쪽 경계선에 w_min 이상 **연속으로** 닿으면
  고정 (``anchored_on_frame_ring``). 고립 성분 = 고정되지 않은 조각 수.
- 지지 길이: F2 와 같은 MST. 조각–조각은 화소 중심 사이 최단 직선거리 (닿아 있으면 1), 고정된
  조각–프레임은 0, 고정 안 된 조각–프레임은 max(0, b − w_f_px). 닿아 있지만 w_min 이 안 되는 곳을
  1 px 로 세므로 실제로 이어야 할 다리 길이보다 **작게** 잰다 — 가시성 쪽으로는 G3 를 통과하기
  어려운 쪽 (보수적) 이다. 고립 성분 수는 F2 보다 같거나 많다 (고정 조건이 더 엄격하다).

판정 규칙을 J 로 바꿀지는 아직 정하지 않았다 (``JUDGED_FRAME`` 은 F2 그대로). 참고값으로 함께 낸다.

직선 지지
---------
층마다 조각들 (+ 프레임 노드) 의 최소 신장 트리 길이 합 [px]. 조각–조각 길이는 두
조각 사이 최단 직선거리다.

절단 가시성
-----------
V = Σ S / Σ D_all (표본 합산). D_all 은 인접 쌍 전부(살아 있는 간선 + deleted + 방향
미정)의 경계 길이 합이다 — **판정 분모**. D_occ 는 살아 있는 인접 간선의 경계 길이 합,
참고값이다.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any, Literal

import numpy as np

from paper_theater.graph.bounds import condensed_levels
from paper_theater.graph.cycles import scope_graph
from paper_theater.graph.structures import RegionGraph

FrameRule = Literal["F0", "F1", "F2", "J"]
FRAME_RULES: tuple[FrameRule, ...] = ("F0", "F1", "F2", "J")
JUDGED_FRAME: FrameRule = "F2"
"""판정값의 프레임 규칙 (docs/gates.md G3). J1-12 확정 전 임시."""

MIN_ISOLATED = 3.0
"""docs/gates.md G3 — 이미지당 고립 성분 평균 기준 (이상). 제안서 24쪽 「2개」는 폐기."""

MAX_VISIBILITY = 0.05
"""docs/gates.md G3 — 절단 가시성 기준 (초과). 분모는 D_all."""

G3_TAUS = ("raw", "0.05")
"""docs/gates.md G3 — 병합 전(raw) 과 τ = 0.05 두 그래프 모두 기준을 넘어야 통과."""

G3_COLUMNS = (
    "image_id",
    "tau",
    "num_regions",
    "num_undecided",
    "num_unanchored",
    "num_layers",
    "num_pieces",
    "num_pieces_J",
    *(f"isolated_{rule}" for rule in FRAME_RULES),
    *(f"support_px_{rule}" for rule in FRAME_RULES),
    "d_all_px",
    "d_occ_px",
    "w_f_px",
)
"""g3_stats.csv 열. 층별 값(per_layer)은 이미지별 JSON 에만 남긴다."""

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)  # 4-연결


# ---------------------------------------------------------------------------
# 층
# ---------------------------------------------------------------------------


def layers(g: RegionGraph) -> dict[int, int]:
    """region_id → 층 번호. 인접 간선만, SCC 축약 후 최장경로 레벨."""
    return condensed_levels(scope_graph(g, "adj"))


# ---------------------------------------------------------------------------
# 조각
# ---------------------------------------------------------------------------


def find_piece_rims(mask: np.ndarray) -> list[np.ndarray]:
    """마스크의 4-연결 성분마다 **가장자리** 화소 (N,2) int64 (row, col).

    두 조각 사이 가장 가까운 화소 짝과, 조각에서 이미지 테두리에 가장 가까운 화소는
    반드시 가장자리에 있다. 그래서 속을 빼도 거리가 **정확**하다.
    """
    from scipy.ndimage import binary_erosion
    from scipy.ndimage import label as label_components

    component_map, num_components = label_components(mask, structure=_CROSS)
    rims = []
    for index in range(num_components):
        piece = component_map == index + 1
        rim = piece & ~binary_erosion(piece, structure=_CROSS, border_value=0)
        rims.append(np.argwhere(rim).astype(np.int64))
    return rims


def border_distance_px(rim: np.ndarray, height: int, width: int) -> int:
    """조각의 테두리 거리 min_p b(p), b(p) = min(r, c, H−1−r, W−1−c)."""
    r, c = rim[:, 0], rim[:, 1]
    return int(np.minimum.reduce([r, c, height - 1 - r, width - 1 - c]).min())


def _band_px(rule: FrameRule, w_f_px: float) -> float | None:
    """프레임에 고정되는 테두리 거리 상한. F0 은 프레임이 없어 None. J 는 따로 센다."""
    if rule == "J":
        raise ValueError("J 규칙은 테두리 거리가 아니라 연결 기준으로 센다 (_j_layer)")
    return {"F0": None, "F1": 0.0, "F2": float(w_f_px)}[rule]


def _j_pieces(members: list[int], conn) -> list[tuple[int, ...]]:
    """층 ``members`` 안에서 연결 기준 (``conn.pairs``) 으로 이은 성분. 번호 오름차순."""
    member_set = set(members)
    nbrs: dict[int, list[int]] = {m: [] for m in members}
    for a, b in conn.pairs:
        if a in member_set and b in member_set:
            nbrs[a].append(b)
            nbrs[b].append(a)
    seen: set[int] = set()
    out = []
    for m in sorted(members):
        if m in seen:
            continue
        stack, comp = [m], []
        seen.add(m)
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in nbrs[v]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        out.append(tuple(sorted(comp)))
    return out


def _j_layer(
    labels: np.ndarray, members: list[int], conn, w_f_px: float
) -> tuple[int, float, int]:
    """J 규칙 한 층의 (고립 성분 수, 지지 길이 [px], 조각 수)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    height, width = labels.shape
    pieces = _j_pieces(members, conn)
    rims, borders, anchored = [], [], []
    for piece in pieces:
        rim = np.concatenate(find_piece_rims(np.isin(labels, piece)))
        rims.append(rim)
        borders.append(border_distance_px(rim, height, width))
        anchored.append(any(r in conn.anchored for r in piece))
    isolated = sum(1 for a in anchored if not a)
    n = len(pieces)
    if n == 0:
        return 0, 0.0, 0
    gaps = np.zeros((n + 1, n + 1))
    for i in range(n):
        for j in range(i + 1, n):
            gaps[i, j] = gaps[j, i] = _min_gap_px(rims[i], rims[j])
        gaps[i, -1] = gaps[-1, i] = (
            0.0 if anchored[i] else max(0.0, borders[i] - w_f_px)
        )
    gaps[gaps == 0] = 1e-9
    np.fill_diagonal(gaps, 0.0)
    return isolated, round(float(minimum_spanning_tree(csr_matrix(gaps)).sum()), 6), n


def isolated_count(border_px: list[int], rule: FrameRule, w_f_px: float) -> int:
    """한 층의 고립 성분 수. ``border_px`` 는 조각마다 테두리 거리."""
    band = _band_px(rule, w_f_px)
    if band is None:
        return max(len(border_px) - 1, 0)
    return sum(1 for b in border_px if b > band)


def _min_gap_px(first_rim: np.ndarray, second_rim: np.ndarray) -> float:
    """두 화소 집합 사이 정확한 최단 직선거리 [px]."""
    from scipy.spatial import cKDTree

    return float(cKDTree(second_rim).query(first_rim, k=1)[0].min())


def support_len_px(
    rims: list[np.ndarray], border_px: list[int], rule: FrameRule, w_f_px: float
) -> float:
    """한 층의 직선 지지 길이 [px] — 조각 (+ 프레임 노드) 의 최소 신장 트리 합."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import minimum_spanning_tree

    band = _band_px(rule, w_f_px)
    num_pieces = len(rims)
    num_nodes = num_pieces + (band is not None)
    if num_nodes < 2:
        return 0.0
    gaps_px = np.zeros((num_nodes, num_nodes))
    for i in range(num_pieces):
        for j in range(i + 1, num_pieces):
            gaps_px[i, j] = gaps_px[j, i] = _min_gap_px(rims[i], rims[j])
    if band is not None:  # 마지막 노드가 프레임
        for i, b in enumerate(border_px):
            gaps_px[i, -1] = gaps_px[-1, i] = max(0.0, b - band)
    # 거리 0 은 csr 에서 "간선 없음" 이 되므로 아주 작은 값으로 올린다
    gaps_px[gaps_px == 0] = 1e-9
    np.fill_diagonal(gaps_px, 0.0)
    total = float(minimum_spanning_tree(csr_matrix(gaps_px)).sum())
    return round(total, 6)  # 1e-9 흔적을 지운다


# ---------------------------------------------------------------------------
# 한 장
# ---------------------------------------------------------------------------


def boundary_lengths_px(g: RegionGraph) -> tuple[int, int]:
    """(D_all, D_occ). 인접 쌍 전부 / 살아 있는 인접 간선의 경계 길이 합 [px]."""
    live = sum(d["edge"].boundary_len for _, _, d in g.nx.edges(data=True) if d["edge"].type == "adj")
    deleted = sum(e.boundary_len for e in g.edges if e.deleted and e.type == "adj")
    undecided = sum(p.boundary_len for p in g.undecided if p.kind == "adj")
    return live + deleted + undecided, live


def support_stats(labels: np.ndarray, g: RegionGraph, w_f_px: float | None = None) -> dict[str, Any]:
    """한 장의 G3 값. 모든 프레임 규칙의 고립 성분·지지 길이와 두 분모를 함께 낸다.

    ``w_f_px`` 가 None 이면 ``CFG.w_f_px``.
    """
    if w_f_px is None:
        from paper_theater.config import CFG

        w_f_px = CFG.w_f_px
    labels = np.asarray(labels)
    height, width = labels.shape
    level = layers(g)
    regions = sorted(level)
    if set(regions) != {int(x) for x in np.unique(labels)}:
        raise ValueError(f"{g.image_id}: 그래프 정점과 라벨맵 라벨이 다르다")

    adj = scope_graph(g, "adj")
    num_unanchored = sum(1 for rid in regions if adj.degree(rid) == 0)

    from paper_theater.graph.connectivity import (
        anchored_from_labels,
        connectivity_from_graph,
        frame_connectivity,
    )

    try:
        conn = frame_connectivity(g, labels, band_px=w_f_px)
    except ValueError:
        # 프레임 띠 안쪽 경계선이 없을 만큼 작은 그림 (합성 표본). 고정은 F2 로 대신하고
        # 조각 연결만 w_min 으로 센다. 작업 해상도 사진에서는 일어나지 않는다.
        from paper_theater.config import CFG

        conn = connectivity_from_graph(
            g, anchored_from_labels(labels, w_f_px), min_contact_px=CFG.w_min_px
        )
    isolated = dict.fromkeys(FRAME_RULES, 0)
    support = dict.fromkeys(FRAME_RULES, 0.0)
    num_pieces = 0
    num_pieces_j = 0
    per_layer = []
    for layer in sorted(set(level.values())):
        members = [rid for rid in regions if level[rid] == layer]
        rims = find_piece_rims(np.isin(labels, members))
        border_px = [border_distance_px(rim, height, width) for rim in rims]
        num_pieces += len(rims)
        row: dict[str, Any] = {"layer": layer, "num_regions": len(members), "num_pieces": len(rims)}
        for rule in FRAME_RULES:
            if rule == "J":
                n, s, n_pieces = _j_layer(labels, members, conn, w_f_px)
                num_pieces_j += n_pieces
                row["num_pieces_J"] = n_pieces
            else:
                n = isolated_count(border_px, rule, w_f_px)
                s = support_len_px(rims, border_px, rule, w_f_px)
            isolated[rule] += n
            support[rule] += s
            row[f"isolated_{rule}"] = n
            row[f"support_px_{rule}"] = s
        per_layer.append(row)

    d_all, d_occ = boundary_lengths_px(g)
    return {
        "image_id": g.image_id,
        "num_regions": len(regions),
        "num_undecided": sum(1 for p in g.undecided if p.kind == "adj"),
        "num_unanchored": num_unanchored,
        "num_layers": len(per_layer),
        "num_pieces": num_pieces,
        "num_pieces_J": num_pieces_j,
        **{f"isolated_{rule}": isolated[rule] for rule in FRAME_RULES},
        **{f"support_px_{rule}": support[rule] for rule in FRAME_RULES},
        "d_all_px": d_all,
        "d_occ_px": d_occ,
        "w_f_px": float(w_f_px),
        "per_layer": per_layer,
    }


def tau_graphs(
    labels: np.ndarray, depth: np.ndarray, *, image_id: str, raw_graph: RegionGraph | None = None
) -> list[tuple[str, np.ndarray, RegionGraph]]:
    """:data:`G3_TAUS` 마다 (τ, 라벨맵, 그래프). 병합은 여기서 한 번만 한다.

    G3 와 Y3-1 자유도가 같은 그래프를 쓴다. 그래프는 비인접 간선까지 넣는다 —
    G3 · 자유도 판정값은 인접 간선만 쓰고, 비인접은 자유도 참고값(B_all)에만 쓰인다.
    ``raw_graph`` 를 주면 병합 전 그래프를 다시 만들지 않는다.
    """
    from paper_theater.graph.from_relation import graph_from_labels
    from paper_theater.pixel.merge import merge_regions

    if raw_graph is None:
        raw_graph = graph_from_labels(labels, depth, image_id=image_id)
    out = [("raw", labels, raw_graph)]
    for tau in G3_TAUS[1:]:
        merged = merge_regions(labels, depth, float(tau)).labels
        out.append((tau, merged, graph_from_labels(merged, depth, image_id=image_id)))
    return out


def g3_rows(
    labels: np.ndarray,
    depth: np.ndarray,
    *,
    image_id: str,
    raw_graph: RegionGraph | None = None,
    graphs: list[tuple[str, np.ndarray, RegionGraph]] | None = None,
) -> list[dict[str, Any]]:
    """한 장의 G3 값을 :data:`G3_TAUS` 마다 (``tau`` 열 포함, per_layer 포함).

    ``graphs`` 는 :func:`tau_graphs` 결과. 없으면 여기서 만든다.
    """
    if graphs is None:
        graphs = tau_graphs(labels, depth, image_id=image_id, raw_graph=raw_graph)
    return [{"tau": tau, **support_stats(lab, g)} for tau, lab, g in graphs]


# ---------------------------------------------------------------------------
# 여러 장
# ---------------------------------------------------------------------------


def _ratio(num: float, den: float) -> float | None:
    # 분모 0 은 "잴 수 없음" 이다. 0 과 구분한다
    return num / den if den else None


def g3_summary(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """표본 하나(τ 하나)의 G3 요약. 판정값은 F2 · D_all, 나머지는 참고값.

    ``passed`` 는 고립 성분 평균(F2) ≥ 3 이고 가시성(F2 · D_all) > 5 % 일 때 True.
    가시성을 잴 수 없으면 (D_all = 0) 미달로 센다. 빈 표본이면 None.
    """
    rows = list(rows)
    n = len(rows)
    if not n:
        return {"num_images": 0, "passed": None}
    d_all = sum(r["d_all_px"] for r in rows)
    d_occ = sum(r["d_occ_px"] for r in rows)
    out: dict[str, Any] = {"num_images": n}
    for rule in FRAME_RULES:
        s = sum(r[f"support_px_{rule}"] for r in rows)
        out[f"mean_isolated_{rule}"] = sum(r[f"isolated_{rule}"] for r in rows) / n
        out[f"visibility_all_{rule}"] = _ratio(s, d_all)
        out[f"visibility_occ_{rule}"] = _ratio(s, d_occ)
    out["mean_isolated"] = out[f"mean_isolated_{JUDGED_FRAME}"]
    out["visibility"] = out[f"visibility_all_{JUDGED_FRAME}"]
    out["passed"] = out["mean_isolated"] >= MIN_ISOLATED and (
        out["visibility"] is not None and out["visibility"] > MAX_VISIBILITY
    )
    return out


def g3_verdict(summaries: Mapping[str, Mapping[str, Any]]) -> bool | None:
    """τ 마다의 요약 → 판정. **모든 τ 가 통과해야 통과**. 빈 요약이 있으면 None.

    Y3-1 자유도도 같은 규칙이라 이 함수를 쓴다 (``freedom_stats.freedom_verdict``).
    """
    passed = [s.get("passed") for s in summaries.values()]
    if not passed or any(p is None for p in passed):
        return None
    return all(passed)

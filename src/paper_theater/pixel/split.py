"""분할 절단선 — 영역 내부 화소 그래프의 최소 절단 (PyMaxflow).

담당: 이윤교 · 작업 항목: L3-9, L5-1

무엇을 고치는가
---------------
한 영역 안에서 깊이가 넓게 퍼지는 경우가 있다. 분할이 앞쪽 물체와 뒤쪽 배경을
한 라벨로 묶어버린 것이다. 그런 영역에는 **하나의 깊이가 없다.**

이것이 왜 문제인가 — ``relation.py`` 는 방향을 **공유 경계 근처 밴드의 깊이
중앙값**으로 정한다. 영역 전체의 대표 깊이가 아니다. 그래서 깊이가 퍼진 영역은
이웃마다 다른 깊이로 비교되고, 그래프에서는 노드 하나라서 모순이 생긴다.
p041 영역 5 가 그 예다 — 화면의 52 % 를 차지하면서
맨 앞 탁자부터 뒤쪽 벽까지 걸쳐 있었고, 크기 18 짜리 가짜 순환을 만들었다.

병합(``merge.py``)은 이것을 고치지 못한다. τ 는 **합치는 것만** 막는다. 이미
하나로 뭉친 영역은 쪼개야 한다. 이 모듈이 그 일을 한다.

L2-6(SLIC 세분)과 다르다. 저쪽은 정점 수가 모자랄 때 **아무 영역이나** 잘게
나누는 것이고, 여기는 **깊이가 한 값으로 정해지지 않는 영역만** 골라 **깊이가
바뀌는 자리에서** 자른다.

어떻게 자르는가
---------------
영역 안의 화소를 노드로 두고 최소 절단을 푼다 (Boykov–Jolly 꼴).

- **자료항** — 영역 깊이를 두 무리로 나눈 대표값 ``near_level`` / ``far_level`` 을 잡고, 화소가
  어느 쪽에 가까운지로 source/sink 용량을 준다. ``edge_band_px`` 를 주면 영역 가장자리
  그 폭의 화소는 양쪽 비용을 같게(0.5) 두고, 대표값도 안쪽 화소로만 잡는다 — 아래
  「가장자리 번짐」을 보라
- **평활항** — 4-이웃 사이 용량을 ``exp(-(Δdepth)² / 2σ²)`` 로 준다. 깊이가 급히
  바뀌는 자리는 용량이 작아 **거기서 잘린다**. σ 는 이웃 깊이 차의 표준편차다.
  가장자리 화소가 낀 쌍은 깊이 차를 보지 않고 용량을 최대로 둔다 (아래 「가장자리 번짐」)
- ``smooth_weight`` 로 두 항의 균형을 잡는다. 크면 절단선이 짧고 매끈해진다.
  ``split_mask`` · ``split_labels`` 에는 **기본값이 없다** — 부르는 쪽이 정해서 넘긴다.
  인터페이스 ``split_region`` 만 ``CFG.pixel.split_smooth_weight`` (3.0) 를 기본으로 쓴다.
  판정 표본 10장 318영역 스윕에서 고른 **임시값**이고, 주석(L2-16) 정답이 나오면
  다시 정한다

자른 뒤에 검사한다. 4-연결 조각이 ``min_region_area_px`` 보다 작거나
``min_region_width_px`` 보다 가늘면 그 조각(파편)은 **반대쪽에 흡수**한다. 흡수하고
나서 한쪽이 비면 자르지 않는다 — 제조 제약이라 사후 처리로 미루지 않는다
(제안서 3.2). 그 뒤의 받아들임 기준은 부르는 함수마다 다르다.

- ``split_labels`` — 자른 뒤 성분별 깊이 범위가 충분히 줄지 않으면 되돌린다 (``min_gain``)
- ``split_region`` — 두 쪽의 중앙값 깊이 차가 ``split_min_depth_gap`` 이하이면 자르지
  않는다. 실사진에서는 ``min_gain`` 0.5 를 넘는 영역이 거의 없어서다 (318개 중 16개).
  또 자른 조각 중 하나라도 **통째로** 재료 최소 폭 w_min 보다 가늘면 자르지 않는다

가장자리 번짐
-------------
깊이 추정은 물체 경계에서 흐려져, 영역 테두리 1~3 px 이 바깥(대개 뒤쪽) 깊이를 따라간다.
판정 표본 p046 팔 영역은 안쪽 0.30, 테두리 1 px 0.43, 바깥 0.425 였다. 테두리를 그대로
자료항에 넣으면 이 화소들이 먼 쪽으로 가서 **테두리를 따라 가는 띠**가 잘려 나온다. 판정
표본 10장에서 w_min 검사를 조각 전체에 걸면 132개 절단 중 1개만 남은 원인이 이것이었다.
그래서 ``split_region`` 은 ``boundary_band_px`` (방향 판정 밴드와 같은 3 px) 를 가장자리
폭으로 넘긴다. 그 폭 안의 화소는 **자료항이 중립(0.5)** 이고, 그 화소가 낀 이웃 쌍의 **평활항은
깊이 차를 보지 않는다** (용량 최대). 자료항만 중립으로 두면 평활항이 여전히 테두리 깊이로 이웃을
골라 테두리 띠가 통째로 먼 쪽에 붙었다 (PR #137 리뷰: ``_bled_rim_scene`` 에서 테두리 368 px 이
전부 먼 쪽, 절단선 132 px). 둘 다 깊이를 안 보게 하면 가장자리 화소는 맞닿은 안쪽 화소를 따라가고
절단선은 테두리를 곧장 가로지른다 (같은 장면에서 절단선 48 px, 테두리는 양쪽에 반씩).
판정 표본 10장에서는 자르면서 새로 가늘어진 화소가 중앙값 50 → 42 px, 합 18,148 → 15,214 px 로
줄고 절단선 중앙값도 93 → 83 px 로 짧아졌다. 깊이를 가장 가까운 안쪽 값으로 바꿔 넣는 방법도
견줘 봤는데, 안쪽 경계의 잡음을 테두리가 그대로 베껴 오히려 가늘어진 화소가 늘었다 (중앙값 62.5).
사진 테두리는 번짐이 아니므로 가장자리로 치지 않는다.

조각 전체에 w_min 검사(Y3-12 ``check_sheet_width``)를 거는 대신 **통째로 가는 조각**만
거부하는 이유 — 판정 표본 10장 영역 603개 중 433개(72 %)가 자르기 전부터 어딘가 w_min 보다 가는 부분을 갖고 있다.
그 부분은 자르기와 상관없고, 배정의 최소 폭 벌점이 따로 센다. 자르기가 책임질 것은
문틀 띠처럼 조각 자체가 종이로 오릴 수 없는 경우다.

입출력
------
``split_region`` 은 다른 도메인이 부르는 **인터페이스**다 (4~6주차 체크리스트 C-2, L5-1).
라벨맵과 영역 번호를 받아 새 라벨맵과 절단선 길이를 돌려준다. 실사진 깊이에는 잡음이
있어 최소 절단의 반쪽에 1 px 짜리 파편이 수십 개 붙는데, 판정 표본 10장에서는 그 때문에
318개 영역 중 5개만 잘렸다. 그래서 파편은 반대쪽에 흡수시킨다 (``_absorb_fragments``).
``split_mask`` 는 그 아래에서 영역 하나를 bool 마스크 두 장으로 나눈다 (L3-9 구현.
2026-10-04 에 ``split_region`` 에서 이름을 바꿨다 — 인터페이스와 이름이 겹쳐서다).
``split_labels`` 는 라벨맵 전체를 훑어 **계약을 지킨 새 라벨맵**을 만든다 —
0..N-1 연속, 한 라벨 = 4-연결 단일 성분, 빈틈 없음 (L1-6 출력 계약).
저장 형식은 ``paper_theater.io`` 가 확정한 ``labels`` / ``new_ids`` /
``orig_ids`` 세 배열이다 (0-8b).
"""

from __future__ import annotations

import numpy as np

from paper_theater.config import CFG
from paper_theater.pixel.segment import components4

__all__ = [
    "compute_depth_range",
    "is_gain_enough",
    "is_split_needed",
    "split_labels",
    "split_mask",
    "split_region",
]

# 4-이웃 쌍을 만드는 두 방향. (앞 화소 구간, 뒤 화소 구간)
_NEIGHBOR_VIEWS = (
    ((slice(None), slice(0, -1)), (slice(None), slice(1, None))),  # 가로
    ((slice(0, -1), slice(None)), (slice(1, None), slice(None))),  # 세로
)

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)  # 4-연결


def compute_depth_range(depth_map: np.ndarray, mask: np.ndarray) -> float:
    """마스크 안 깊이의 p90 − p10. 영역이 비면 0.0."""
    depths = depth_map[mask]
    if depths.size == 0:
        return 0.0
    low, high = np.percentile(depths, [10, 90])
    return float(high - low)


def is_split_needed(
    depth_map: np.ndarray, mask: np.ndarray, *, max_range: float | None = None
) -> bool:
    """이 영역에 하나의 깊이가 없는가.

    기준은 ``merge_depth_range_tau`` 다. 병합이 허용하지 않는 깊이 범위라면
    분할도 허용하지 않아야 앞뒤가 맞는다.
    """
    tau = CFG.pixel.merge_depth_range_tau if max_range is None else max_range
    return compute_depth_range(depth_map, mask) > tau


def _estimate_two_levels(depths: np.ndarray, num_rounds: int = 12) -> tuple[float, float]:
    """1차원 2-means. 깊이를 가까운 무리와 먼 무리로 나눈 대표값.

    시작값은 **최솟값과 최댓값**이다. 백분위(p10/p90)로 잡으면 한쪽 무리가 전체의
    10 % 미만일 때 두 시작값이 같아져 아무것도 못 나눈다. 앞에 작은 물체가 하나
    있고 나머지가 배경인 경우가 정확히 그렇다 — 쪼개야 할 대표적인 경우인데
    거기서 실패하면 안 된다. 극단값에 끌리는 단점은 반복이 흡수한다.
    """
    near_level, far_level = float(depths.min()), float(depths.max())
    if far_level - near_level <= 0:
        return near_level, far_level
    for _ in range(num_rounds):
        is_near = np.abs(depths - near_level) <= np.abs(depths - far_level)
        if is_near.all() or not is_near.any():
            break
        new_near, new_far = float(depths[is_near].mean()), float(depths[~is_near].mean())
        is_stable = abs(new_near - near_level) < 1e-6 and abs(new_far - far_level) < 1e-6
        near_level, far_level = new_near, new_far
        if is_stable:
            break
    return (near_level, far_level) if near_level <= far_level else (far_level, near_level)


def _find_pieces(mask: np.ndarray) -> list[tuple[tuple[slice, slice], np.ndarray]]:
    """마스크의 4-연결 성분. ``(자른 구간, 그 안의 bool 마스크)`` 목록.

    **이것이 최종 라벨이 될 단위다.** ``split_mask`` 이 돌려주는 반쪽은 여러
    조각으로 끊어져 있을 수 있고, ``split_labels`` 가 끝에서 :func:`components4`
    로 그것을 나눈다. 그러므로 면적·폭·이득 검사를 반쪽 통째로 하면 계약이
    출력에서 깨진다 — 반쪽은 400 px 를 넘는데 그 안의 한 조각은 20 px 일 수 있다.

    성분마다 화면 크기 배열을 새로 만들지 않고 **경계 상자만큼만** 잘라 준다.
    잘게 갈라진 반쪽에서는 그 비용이 성분 수 × 화면 넓이가 된다.
    ``scipy`` 의 라벨링은 배경(False)에 번호를 주지 않으므로 전경만 나온다.
    """
    from scipy.ndimage import find_objects
    from scipy.ndimage import label as label_components

    component_map, _num_components = label_components(mask, structure=_CROSS)
    pieces = []
    for index, box in enumerate(find_objects(component_map)):
        if box is None:
            continue
        pieces.append((box, component_map[box] == index + 1))
    return pieces


def _compute_inscribed_radius_px(mask: np.ndarray) -> float:
    """마스크의 최대 내접 반지름 [px]. 가는 띠를 걸러내는 데 쓴다."""
    import cv2

    padded = np.pad(mask.astype(np.uint8), 1)
    distance_px = cv2.distanceTransform(padded, cv2.DIST_L2, 3)
    return float(distance_px.max())


def _is_fragment(piece: np.ndarray, min_area_px: int, min_width_px: int) -> bool:
    """조각이 최소 면적·폭을 못 지키는 파편인가."""
    if int(piece.sum()) < min_area_px:
        return True
    return min_width_px > 1 and _compute_inscribed_radius_px(piece) < min_width_px / 2


def _absorb_fragments(
    near: np.ndarray, far: np.ndarray, min_area_px: int, min_width_px: int, max_rounds: int = 8
) -> tuple[np.ndarray, np.ndarray] | None:
    """최소 면적·폭을 못 지키는 조각을 반대쪽에 흡수시킨다. 못 하면 ``None``.

    실사진 깊이에는 잡음이 있어 최소 절단의 반쪽에 1 px 짜리 파편이 수십 개 붙는다.
    파편은 자기 쪽 다른 성분과는 떨어져 있으므로 (붙어 있으면 같은 성분이다) 영역
    안에서는 반대쪽과만 맞닿는다. 그래서 반대쪽에 넘기면 그쪽 성분에 붙는다. 넘긴 뒤 반대쪽
    조각이 다시 파편이 될 수 있어 양쪽이 모두 깨끗해질 때까지 되풀이한다.
    ``max_rounds`` 안에 끝나지 않거나 한쪽이 비면 자르지 못한 것이다.
    """
    near = near.copy()
    far = far.copy()
    for _ in range(max_rounds):
        is_changed = False
        for side, other in ((near, far), (far, near)):
            for box, piece in _find_pieces(side):
                if _is_fragment(piece, min_area_px, min_width_px):
                    side[box][piece] = False
                    other[box][piece] = True
                    is_changed = True
        if not near.any() or not far.any():
            return None
        if not is_changed:
            return near, far
    return None

def _collect_neighbor_pairs(
    depth_map: np.ndarray, mask: np.ndarray, node_index: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """마스크 안 4-이웃 쌍의 (앞 노드, 뒤 노드, 깊이 차) 를 가로·세로 순으로 모은다.

    두 화소가 모두 마스크 안일 때만 쌍이 된다. 노드 번호가 -1 (마스크 밖)이면
    ``nodes[-1]`` 곧 **마지막 노드**로 조용히 연결되므로, 여기서 막는다.
    """
    first_parts, second_parts, step_parts = [], [], []
    for first_view, second_view in _NEIGHBOR_VIEWS:
        is_pair = mask[first_view] & mask[second_view]
        if not is_pair.any():
            continue
        first_parts.append(node_index[first_view][is_pair])
        second_parts.append(node_index[second_view][is_pair])
        step_parts.append(depth_map[first_view][is_pair] - depth_map[second_view][is_pair])
    if not first_parts:
        empty = np.zeros(0, np.int64)
        return empty, empty, np.zeros(0, np.float64)
    first_nodes = np.concatenate(first_parts)
    second_nodes = np.concatenate(second_parts)
    if (first_nodes < 0).any() or (second_nodes < 0).any():
        raise AssertionError("마스크 밖 화소(-1)가 노드로 들어왔다")
    return first_nodes, second_nodes, np.concatenate(step_parts).astype(np.float64)


def _edge_band(mask: np.ndarray, width_px: int) -> np.ndarray:
    """영역 안에서 영역 밖 화소까지 거리가 ``width_px`` 이하인 화소 (bool, 같은 형상).

    거리는 유클리드다. 사진 테두리는 영역 밖으로 치지 않는다 — 깊이 번짐은 다른 물체와
    맞닿은 곳에서만 생기기 때문이다. ``width_px`` 가 0 이거나 영역이 화면 전체이면 없다.
    """
    from scipy.ndimage import distance_transform_edt

    if width_px <= 0 or mask.all():
        return np.zeros_like(mask)
    return mask & (distance_transform_edt(mask) <= width_px)


def split_mask(
    depth_map: np.ndarray,
    mask: np.ndarray,
    *,
    smooth_weight: float,
    min_area_px: int | None = None,
    min_width_px: int | None = None,
    edge_band_px: int = 0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """영역 하나를 최소 절단으로 둘로 나눈다. 나눌 수 없으면 ``None``.

    돌려주는 두 마스크는 **가까운 쪽, 먼 쪽** 순이고 서로소이며 합이 원래
    마스크다. 각 마스크는 4-연결 단일 성분이 아닐 수 있다 — 성분 분리는
    :func:`split_labels` · :func:`split_region` 이 한다. 다만 면적·폭 검사는
    **성분마다** 하고, 못 지키는 성분(파편)은 반대쪽에 흡수한다
    (:func:`_absorb_fragments`). 그래서 돌려준 마스크의 성분은 모두 계약을 지킨다.

    ``smooth_weight`` 는 기본값이 없다. 평활항과 자료항의 균형이라 사진마다
    적정값이 달라, 아직 근거 있는 한 값을 고를 수 없다. 부르는 쪽이 정한다.

    ``edge_band_px`` 는 영역 가장자리에서 깊이를 믿지 않을 폭이다 (모듈 설명 「가장자리
    번짐」). 0 이면 끈다 (기본값 — ``split_labels`` 는 예전 그대로). 그 폭 안의 화소는 자료항이
    양쪽 0.5 로 같고, 그 화소가 낀 이웃 쌍의 평활항은 깊이 차를 보지 않는다 (용량 최대). 그래서
    맞닿은 안쪽 화소를 그대로 따라간다. 대표값 두 개도 안쪽 화소로 잡는다. 안쪽 화소가
    ``min_area_px`` 보다 적으면 가장자리 처리를 끈다.

    ``None`` 을 주는 경우
      - 영역이 너무 작다
      - 깊이가 사실상 한 값이다 (두 무리가 갈리지 않는다)
      - 파편을 흡수하고 나니 한쪽이 비었다, 또는 흡수가 ``max_rounds`` 안에 끝나지 않았다
    """
    import maxflow

    pixel_cfg = CFG.pixel
    if smooth_weight <= 0:
        raise ValueError(f"평활항 무게는 양수여야 한다: {smooth_weight}")
    if edge_band_px < 0:
        raise ValueError(f"가장자리 폭은 0 이상이어야 한다: {edge_band_px}")
    min_area_px = pixel_cfg.min_region_area_px if min_area_px is None else min_area_px
    min_width_px = pixel_cfg.min_region_width_px if min_width_px is None else min_width_px

    mask = np.asarray(mask, dtype=bool)
    if mask.shape != depth_map.shape:
        raise ValueError(f"마스크 {mask.shape} 와 깊이맵 {depth_map.shape} 크기가 다르다")
    num_pixels = int(mask.sum())
    if num_pixels < 2 * min_area_px:
        return None  # 잘라도 한쪽이 최소 면적을 못 넘는다

    edge_mask = _edge_band(mask, edge_band_px)
    if int((mask & ~edge_mask).sum()) < min_area_px:
        edge_mask = np.zeros_like(mask)  # 안쪽이 너무 적으면 가장자리 처리를 끈다
    depths = depth_map[mask]
    is_edge = edge_mask[mask]
    level_depths = depths[~is_edge] if is_edge.any() else depths
    near_level, far_level = _estimate_two_levels(level_depths)
    if far_level - near_level <= 0:
        return None

    node_index = np.full(mask.shape, -1, np.int64)
    node_index[mask] = np.arange(num_pixels)
    graph = maxflow.Graph[float]()
    nodes = graph.add_nodes(num_pixels)

    # 자료항 — 대표값에서 먼 쪽에 비용을 준다. [0,1] 로 정규화한다
    span = max(far_level - near_level, 1e-6)
    near_costs = np.abs(depths - near_level) / span
    far_costs = np.abs(depths - far_level) / span
    near_costs[is_edge] = 0.5  # 가장자리는 어느 쪽에도 기울지 않는다
    far_costs[is_edge] = 0.5
    for index in range(len(nodes)):
        graph.add_tedge(nodes[index], float(far_costs[index]), float(near_costs[index]))

    # 평활항 — 깊이가 급히 바뀌는 자리는 용량이 작다 = 거기서 잘린다.
    # 4-이웃 쌍을 한 번만 모아 σ 계산과 간선 추가에 같이 쓴다.
    first_nodes, second_nodes, depth_steps = _collect_neighbor_pairs(depth_map, mask, node_index)
    if depth_steps.size == 0:
        return None
    sigma = float(np.abs(depth_steps).std()) or 1e-6
    capacities = smooth_weight * np.exp(-(depth_steps**2) / (2 * sigma**2))
    # 가장자리 화소가 낀 이웃 쌍은 깊이 차를 보지 않는다 (용량 최대). 테두리 깊이로 이웃을
    # 고르면 테두리 띠가 통째로 먼 쪽에 붙기 때문이다 (PR #137 리뷰). 가장자리 화소는
    # 자료항도 중립이라, 안쪽 화소가 정해지면 거기에 붙고 절단선은 테두리를 곧장 가로지른다
    touches_edge = is_edge[first_nodes] | is_edge[second_nodes]
    capacities[touches_edge] = smooth_weight
    for u, v, capacity in zip(
        first_nodes.tolist(), second_nodes.tolist(), capacities.tolist(), strict=True
    ):
        graph.add_edge(nodes[u], nodes[v], capacity, capacity)

    graph.maxflow()
    is_far = graph.get_grid_segments(nodes)  # False = source 쪽 = 가까운 쪽
    near = np.zeros_like(mask)
    far = np.zeros_like(mask)
    near[mask] = ~is_far
    far[mask] = is_far

    # 반쪽이 비면 자르지 못한 것이다. 평활항이 비싸면 최소 절단이 모든 화소를
    # 한쪽으로 몰 수 있다. 성분이 0 개라 아래 검사를 그냥 통과해버리므로 먼저 본다.
    for half in (near, far):
        if not half.any():
            return None

    # 반쪽 통째가 아니라 **4-연결 성분마다** 잰다. 끊어진 반쪽이 성분으로
    # 갈린 뒤에야 최소 면적·폭을 어기는 경우가 있다. 파편은 반대쪽에 흡수시키고,
    # 흡수로도 안 되면 자르지 않는다 (제조 제약은 사후 처리로 미루지 않는다).
    return _absorb_fragments(near, far, min_area_px, min_width_px)


def _count_cut_pairs(new_labels: np.ndarray, mask: np.ndarray) -> int:
    """영역 안에서 라벨이 다른 4-인접 화소 쌍의 수 = 절단선 길이 [px].

    ``relation.boundary_lengths`` 와 같은 단위다 (경계 길이 = 4-인접 화소 쌍 개수).
    """
    horizontal = mask[:, :-1] & mask[:, 1:] & (new_labels[:, :-1] != new_labels[:, 1:])
    vertical = mask[:-1, :] & mask[1:, :] & (new_labels[:-1, :] != new_labels[1:, :])
    return int(horizontal.sum()) + int(vertical.sum())


def _has_whole_thin_piece(new_labels: np.ndarray, mask: np.ndarray, piece_ids: list[int]) -> bool:
    """자른 조각 중 **통째로** 재료 최소 폭 w_min 보다 가는 것이 있는가.

    "통째로" = 지름 w_min 원판이 조각 안 어디에도 들어가지 못한다 (``thin_mask`` 가 조각
    전체). 일부만 가는 조각은 거부하지 않는다 — 모듈 설명 「가장자리 번짐」을 보라.
    w_min(``optimization.min_sheet_width_mm``)이 미정이면 검사하지 않고 False 다.

    영역의 경계 상자만 잘라 검사한다. 상자는 한 줄 여유를 두되 사진 가장자리에서는
    자르지 않는다. ``thin_mask`` 가 배열 바깥을 재료로 보므로, 사진 테두리는 재료로,
    다른 영역과의 경계는 빈 곳으로 다뤄진다.
    """
    from paper_theater.config import is_tbd
    from paper_theater.geometry.width import thin_mask

    if is_tbd(CFG.optimization.min_sheet_width_mm):
        return False
    rows, cols = np.nonzero(mask)
    box = (
        slice(max(int(rows.min()) - 1, 0), min(int(rows.max()) + 2, mask.shape[0])),
        slice(max(int(cols.min()) - 1, 0), min(int(cols.max()) + 2, mask.shape[1])),
    )
    region = mask[box]
    crop = new_labels[box]
    for piece_id in piece_ids:
        piece = region & (crop == piece_id)
        if not (piece & ~thin_mask(piece, CFG.w_min_px)).any():
            return True
    return False


def split_region(
    labelmap: np.ndarray,
    region_id: int,
    depth: np.ndarray,
    *,
    smooth_weight: float | None = None,
    min_depth_gap: float | None = None,
    edge_band_px: int | None = None,
) -> tuple[np.ndarray, int] | None:
    """영역 하나를 둘로 나눈 새 라벨맵과 절단선 길이. 나눌 수 없으면 ``None``.

    다른 도메인이 부르는 인터페이스다 (4~6주차 체크리스트 C-2, L5-1). 순환 처리
    쪽(Y6-5)이 "이 영역을 자르면 비용이 얼마인가" 를 물을 때 쓴다. 자르는 것은
    :func:`split_mask` (L3-9, 최소 절단) 이고 여기서는 라벨맵 계약과 거부 조건을 맡는다.

    입력
        labelmap: 영역 라벨맵 (정수 H×W). L1-6 출력 계약을 지킨 것 — 0..N-1 연속,
            한 라벨 = 4-연결 단일 성분, 빈틈 없음. 고치지 않는다.
        region_id: 나눌 영역의 라벨. ``labelmap`` 에 있어야 한다.
        depth: 깊이맵 (H×W, [0, 1], 클수록 멀다). ``labelmap`` 과 크기가 같아야 한다.
        smooth_weight: 평활항 무게. 안 주면 ``CFG.pixel.split_smooth_weight``.
        min_depth_gap: 자른 두 쪽의 중앙값 깊이 차 하한. 안 주면
            ``CFG.pixel.split_min_depth_gap`` (병합 τ 와 같은 값).
        edge_band_px: 깊이를 믿지 않을 영역 가장자리 폭 [px]. 안 주면
            ``CFG.pixel.boundary_band_px`` (3). 0 이면 끈다 (:func:`split_mask`).

    출력
        나눌 수 없으면 ``None``. 부르는 쪽은 병합으로 처리한다.

        나눌 수 있으면 ``(new_labelmap, cut_visible_len)``.

        - ``new_labelmap``: ``labelmap`` 과 같은 모양 · dtype 의 새 배열. ``region_id`` 의
          화소만 바뀐다. 가까운 쪽의 가장 큰 조각이 ``region_id`` 를 물려받고 나머지
          조각은 N, N+1, ... 을 새로 받는다 (N = 나누기 전 라벨 수. 가까운 쪽 조각부터,
          면적 큰 순). 계약(연속 · 4-연결 단일 성분 · 빈틈 없음)을 지킨다.
        - ``cut_visible_len``: 절단선 길이 [px] = 영역 안에서 라벨이 달라진 4-인접 화소
          쌍의 수 (C-2 인터페이스 이름 그대로). 절단선은 영역 **안쪽**에만 그어지므로
          기존 가림 경계와는 겹치지 않는다 — 전부가 새로 생기는 선이다. 어느 시트에 갈지는
          배정 뒤에 정해지므로 관람 방향에 따른 가시 여부는 Y3-6(``metrics.seam_length``)이
          같은 단위로 따로 센다.

    보장
        - 입력 배열은 바뀌지 않는다.
        - 돌려준 조각은 모두 ``min_region_area_px`` · ``min_region_width_px`` 를 지킨다.
          그보다 작은 파편은 반대쪽에 흡수된다 (:func:`_absorb_fragments`).
        - 통째로 재료 최소 폭 w_min 보다 가는 조각은 없다 (L5-2). 있으면 ``None`` 이다.
          일부만 가는 조각은 허용한다 — 그 부분은 배정의 최소 폭 벌점이 센다.
        - 자른 두 쪽의 중앙값 깊이 차가 ``min_depth_gap`` 을 넘는다. 넘지 못하면 ``None``
          이다 — 병합 규칙이 다시 합칠 두 영역을 만드는 셈이기 때문이다.

    오류
        ValueError: ``labelmap`` 이 2 차원 정수 배열이 아닐 때, ``depth`` 와 크기가 다를 때,
            ``region_id`` 가 ``labelmap`` 에 없을 때, ``smooth_weight`` 가 양수가 아닐 때,
            ``edge_band_px`` 가 음수일 때.
    """
    labelmap = np.asarray(labelmap)
    depth = np.asarray(depth)
    if labelmap.ndim != 2 or not np.issubdtype(labelmap.dtype, np.integer):
        raise ValueError(
            f"labelmap 은 2 차원 정수 배열이어야 한다: shape={labelmap.shape}, dtype={labelmap.dtype}"
        )
    if depth.shape != labelmap.shape:
        raise ValueError(f"라벨맵 {labelmap.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    mask = labelmap == region_id
    if not mask.any():
        raise ValueError(f"region_id {region_id} 가 라벨맵에 없다")
    if smooth_weight is None:
        smooth_weight = CFG.pixel.split_smooth_weight
    if min_depth_gap is None:
        min_depth_gap = CFG.pixel.split_min_depth_gap
    if edge_band_px is None:
        edge_band_px = CFG.pixel.boundary_band_px

    halves = split_mask(depth, mask, smooth_weight=smooth_weight, edge_band_px=edge_band_px)
    if halves is None:
        return None
    near, far = halves
    if float(np.median(depth[far]) - np.median(depth[near])) <= min_depth_gap:
        return None

    # 가까운 쪽 조각부터 면적 큰 순. 첫 조각이 region_id 를 물려받는다
    pieces = []
    for half in (near, far):
        found = _find_pieces(half)
        found.sort(key=lambda item: -int(item[1].sum()))
        pieces.extend(found)
    next_id = int(labelmap.max()) + 1
    new_labels = labelmap.copy()
    new_ids = [int(region_id)]
    for box, piece in pieces[1:]:
        new_labels[box][piece] = next_id
        new_ids.append(next_id)
        next_id += 1

    if _has_whole_thin_piece(new_labels, mask, new_ids):
        return None
    return new_labels, _count_cut_pairs(new_labels, mask)


def is_gain_enough(before: float, after: float, min_gain: float) -> bool:
    """깊이 범위가 충분히 줄었는가. ``split_labels`` 의 이득 판정 그 자체다.

    **엄격히 작아야** 한다. ``after == min_gain * before`` 는 라벨을 하나 더
    만들면서 아무것도 못 줄인 것이라 받지 않는다. 경계값이 조건문 안에
    묻혀 있으면 부등호가 뒤집혀도 테스트가 못 잡으므로 따로 뺐다.

    ``before`` 가 0 이면 줄일 것이 없으므로 항상 받는다 (쪼갤 이유는
    :func:`is_split_needed` 가 따로 본다).
    """
    return before <= 0 or after < min_gain * before


def split_labels(
    label_map: np.ndarray,
    depth_map: np.ndarray,
    *,
    smooth_weight: float,
    max_range: float | None = None,
    min_gain: float = 0.5,
    max_rounds: int = 3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """깊이가 한 값으로 정해지지 않는 영역을 쪼갠 새 라벨맵.

    ``(label_map, new_ids, orig_ids)`` 를 돌려준다 (0-8b 저장 규약). ``new_ids[i]``
    가 ``orig_ids[i]`` 에서 갈라져 나왔다는 뜻이다. 쪼개지지 않은 영역도 번호가
    바뀔 수 있으므로 표에 모두 들어간다.

    ``smooth_weight`` — 기본값이 없다. 위 :func:`split_mask` 설명을 보라.

    ``min_gain`` — 자른 뒤 **각 4-연결 성분의 깊이 범위 중 가장 큰 것**이 원래 범위의 이
    비율보다 **엄격히 작아야** 자른 것을 받아들인다. 딱 걸친 값은 받지 않는다 —
    라벨을 하나 더 만들면서 아무것도 못 줄인 것이기 때문이다. 기본 0.5 는 "범위가 절반 이하로
    줄어야 한다" 는 뜻이다. 줄지 않으면 되돌린다. 깊이가 고르게 변하는 영역
    (기울어진 벽 같은 것)을 헛되이 자르지 않기 위한 장치다.

    ``max_rounds`` — 자른 조각이 여전히 범위를 넘으면 다시 자른다. 세 번이면
    한 영역이 최대 8 조각이 된다.
    """
    label_map = np.asarray(label_map, dtype=np.int32)
    if label_map.shape != depth_map.shape:
        raise ValueError(f"라벨맵 {label_map.shape} 과 깊이맵 {depth_map.shape} 크기가 다르다")
    if smooth_weight <= 0:
        # split_mask 이 같은 검사를 하지만 거기까지 못 갈 수 있다. 쪼갤 영역이
        # 하나도 없는 사진이면 잘못된 값이 조용히 통과한다.
        raise ValueError(f"평활항 무게는 양수여야 한다: {smooth_weight}")

    current = label_map.copy()
    origin = {int(region_id): int(region_id) for region_id in np.unique(label_map)}

    for _ in range(max_rounds):
        is_changed = False
        next_id = int(current.max()) + 1
        for region_id in np.unique(current):
            mask = current == region_id
            if not is_split_needed(depth_map, mask, max_range=max_range):
                continue
            halves = split_mask(depth_map, mask, smooth_weight=smooth_weight)
            if halves is None:
                continue
            near, far = halves
            before = compute_depth_range(depth_map, mask)
            # 반쪽이 아니라 성분마다 잰다. 최종 라벨이 되는 것이 성분이기 때문이다.
            after = max(
                compute_depth_range(depth_map[box], piece)
                for half in (near, far)
                for box, piece in _find_pieces(half)
            )
            if not is_gain_enough(before, after, min_gain):
                continue  # 자를 이유가 없다 — 딱 걸친 것도 안 줄어든 것으로 본다
            current[far] = next_id
            origin[next_id] = origin[int(region_id)]
            next_id += 1
            is_changed = True
        if not is_changed:
            break

    # 한 라벨 = 4-연결 단일 성분 · 0..N-1 연속 (L1-6 출력 계약)
    num_components, component_map = components4(current)
    new_label_map = component_map.astype(np.int32)
    new_ids, orig_ids = [], []
    for component_id in range(num_components):
        old_id = int(current[new_label_map == component_id][0])
        new_ids.append(component_id)
        orig_ids.append(origin[old_id])
    return new_label_map, np.asarray(new_ids, np.int32), np.asarray(orig_ids, np.int32)

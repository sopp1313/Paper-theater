"""분할 절단선 — 영역 내부 화소 그래프의 최소 절단 (PyMaxflow).

담당: 이윤교 · 작업 항목: L3-9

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
  어느 쪽에 가까운지로 source/sink 용량을 준다
- **평활항** — 4-이웃 사이 용량을 ``exp(-(Δdepth)² / 2σ²)`` 로 준다. 깊이가 급히
  바뀌는 자리는 용량이 작아 **거기서 잘린다**. σ 는 이웃 깊이 차의 표준편차다
- ``smooth_weight`` 로 두 항의 균형을 잡는다. 크면 절단선이 짧고 매끈해진다.
  **기본값을 두지 않았다.** 사진마다 적정값이 크게 달라 어떤 수를 골라도
  그것은 근거 없는 정본이 된다. 주석(L2-16)이 정답을 주기 전까지는 부르는
  쪽이 매번 정해서 넘긴다

자른 뒤에 검사한다. 조각이 ``min_region_area_px`` 보다 작거나
``min_region_width_px`` 보다 가늘면 **자르지 않는다** — 제조 제약이라 사후
처리로 미루지 않는다 (제안서 3.2). 깊이 범위가 충분히 줄지 않아도 되돌린다.

입출력
------
``split_region`` 은 다른 도메인이 부르는 **인터페이스**다 (4~6주차 체크리스트 C-2).
라벨맵과 영역 번호를 받아 새 라벨맵과 절단선의 가시 길이를 돌려준다. 지금은 스텁이고
실물은 L5-1 이다.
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


def split_mask(
    depth_map: np.ndarray,
    mask: np.ndarray,
    *,
    smooth_weight: float,
    min_area_px: int | None = None,
    min_width_px: int | None = None,
) -> tuple[np.ndarray, np.ndarray] | None:
    """영역 하나를 최소 절단으로 둘로 나눈다. 나눌 수 없으면 ``None``.

    돌려주는 두 마스크는 **가까운 쪽, 먼 쪽** 순이고 서로소이며 합이 원래
    마스크다. 각 마스크는 4-연결 단일 성분이 아닐 수 있다 — 성분 분리는
    :func:`split_labels` 가 한다. 다만 면적·폭 검사는 **성분마다** 한다.
    그래야 성분으로 갈린 뒤에도 계약이 지켜진다.

    ``smooth_weight`` 는 기본값이 없다. 평활항과 자료항의 균형이라 사진마다
    적정값이 달라, 아직 근거 있는 한 값을 고를 수 없다. 부르는 쪽이 정한다.

    ``None`` 을 주는 경우
      - 영역이 너무 작다
      - 깊이가 사실상 한 값이다 (두 무리가 갈리지 않는다)
      - 조각 하나가 ``min_area_px`` 미만이거나 ``min_width_px`` 보다 가늘다
    """
    import maxflow

    pixel_cfg = CFG.pixel
    if smooth_weight <= 0:
        raise ValueError(f"평활항 무게는 양수여야 한다: {smooth_weight}")
    min_area_px = pixel_cfg.min_region_area_px if min_area_px is None else min_area_px
    min_width_px = pixel_cfg.min_region_width_px if min_width_px is None else min_width_px

    mask = np.asarray(mask, dtype=bool)
    if mask.shape != depth_map.shape:
        raise ValueError(f"마스크 {mask.shape} 와 깊이맵 {depth_map.shape} 크기가 다르다")
    num_pixels = int(mask.sum())
    if num_pixels < 2 * min_area_px:
        return None  # 잘라도 한쪽이 최소 면적을 못 넘는다

    depths = depth_map[mask]
    near_level, far_level = _estimate_two_levels(depths)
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
    for index in range(len(nodes)):
        graph.add_tedge(nodes[index], float(far_costs[index]), float(near_costs[index]))

    # 평활항 — 깊이가 급히 바뀌는 자리는 용량이 작다 = 거기서 잘린다.
    # 4-이웃 쌍을 한 번만 모아 σ 계산과 간선 추가에 같이 쓴다.
    first_nodes, second_nodes, depth_steps = _collect_neighbor_pairs(depth_map, mask, node_index)
    if depth_steps.size == 0:
        return None
    sigma = float(np.abs(depth_steps).std()) or 1e-6
    capacities = smooth_weight * np.exp(-(depth_steps**2) / (2 * sigma**2))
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
    # 갈린 뒤에야 최소 면적·폭을 어기는 경우가 있다.
    for half in (near, far):
        for _, piece in _find_pieces(half):
            if int(piece.sum()) < min_area_px:
                return None
            if min_width_px > 1 and _compute_inscribed_radius_px(piece) < min_width_px / 2:
                return None
    return near, far


def split_region(
    labelmap: np.ndarray, region_id: int, depth: np.ndarray
) -> tuple[np.ndarray, float] | None:
    """영역 하나를 둘로 나눈 새 라벨맵과 절단선의 가시 길이. 지금은 **스텁** — 항상 ``None``.

    실물(L5-1)이 오기 전에 순환 처리 쪽(Y6-5)이 호출할 수 있게 시그니처만 고정해 둔
    것이다. 실물이 와도 ``split_region(labelmap, region_id, depth)`` 시그니처와 아래
    보장 · 오류 조건은 유지한다.

    입력
        labelmap: 영역 라벨맵 (정수 H×W). L1-6 출력 계약을 지킨 것 — 0..N-1 연속,
            한 라벨 = 4-연결 단일 성분, 빈틈 없음. 고치지 않는다.
        region_id: 나눌 영역의 라벨. ``labelmap`` 에 있어야 한다.
        depth: 깊이맵 (H×W, [0, 1], 클수록 멀다). ``labelmap`` 과 크기가 같아야 한다.

    출력
        나눌 수 없으면 ``None``. 부르는 쪽은 병합으로 처리한다.

        나눌 수 있으면 ``(new_labelmap, cut_visible_len)``.

        - ``new_labelmap``: ``labelmap`` 과 같은 모양 · dtype 의 새 배열. ``region_id`` 의
          화소만 바뀐다. 가까운 쪽 조각이 ``region_id`` 를 물려받고 나머지 조각은
          N, N+1, ... 을 새로 받는다 (N = 나누기 전 라벨 수). 계약(연속 · 4-연결 단일
          성분 · 빈틈 없음)을 지킨다.
        - ``cut_visible_len``: 절단선 중 관람자에게 보이는 길이 [px]. 분할 비용이다
          (Y6-5 가 그대로 쓴다). 0 이상.

    보장
        - 입력 배열은 바뀌지 않는다.
        - 돌려준 조각은 모두 ``min_region_area_px`` · ``min_region_width_px`` 와 재료
          최소 폭(Y3-12 검사기)을 지킨다. 못 지키면 ``None`` 이다 (L5-2).

    오류
        ValueError: ``labelmap`` 이 2 차원 정수 배열이 아닐 때, ``depth`` 와 크기가 다를 때,
            ``region_id`` 가 ``labelmap`` 에 없을 때.

    더미 동작
        입력만 검사하고 항상 ``None`` 을 돌려준다 (C-2 표: "분할 불가 반환 → 호출 쪽은
        병합으로 처리").
    """
    if labelmap.ndim != 2 or not np.issubdtype(labelmap.dtype, np.integer):
        raise ValueError(
            f"labelmap 은 2 차원 정수 배열이어야 한다: shape={labelmap.shape}, dtype={labelmap.dtype}"
        )
    if depth.shape != labelmap.shape:
        raise ValueError(f"라벨맵 {labelmap.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    if not (labelmap == region_id).any():
        raise ValueError(f"region_id {region_id} 가 라벨맵에 없다")
    return None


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

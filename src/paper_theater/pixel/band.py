"""최대 노출 가능 띠 마스크 — 가림 경계에서 T_mm·tanθ/s px 범위.

담당: 이윤교 · 작업 항목: L3-7

무엇을 재는가
-------------
시트를 간격 g [mm] 로 띄워 쌓으면, 관람자가 정면에서 θ 만큼 벗어날 때 앞
시트가 뒤 시트에 대해 ``g·tanθ`` [mm] 만큼 밀려 보인다. 그만큼 **앞 시트
뒤에 숨어 있던 부분이 드러난다.** 뒤 시트는 그 범위까지 그림이 있어야
하는데 사진에는 앞 영역이 덮고 있어 데이터가 없다. 그 범위가 인페인팅
대상이고 (제안서 4절, L3-8), 이 모듈이 그 마스크를 만든다.

띠는 **가리는 쪽(앞) 영역 안쪽**에 생긴다. a 가 b 를 가릴 때 채워야 하는
것은 b 의 그림인데, 그 자리는 사진에서 a 의 화소가 차지하고 있기 때문이다.

폭은 등방 거리로 잰다. 실제 시차는 좌우 방향이라 방향을 고려하면 띠가 더
좁아지지만, 제안서 4절이 "가림 경계에서 최대 띠 폭 T_mm·tanθ/s 까지" 로
정의했고 이는 어떤 관람 방향에서도 드러날 수 있는 범위를 모두 포함하는
보수적 상위집합이다. ``nonadjacent_radius_px`` 도 같은 식의 단순 반경이다.

기본 폭은 ``CFG.max_exposure_band_px`` (= T_mm·tanθ/s, θ=20° T=50mm 에서
약 126 px) 다. 이는 간격 총합 상한 T_mm 을 쓴 **최대값**이라 어떤 배정에서도
줄어들 일만 있다. 3.3 이 z 를 확정하면 쌍마다 실제 간격 g 로 다시 부른다
(``compute_band_width_px(gap_mm)``).

입출력
------
경계 화소의 정의는 4-인접이고, ``relation.boundary_lengths`` 와 같다
(tests/fixtures/README.md). 마스크는 라벨맵과 같은 모양의 bool 배열이다.
파일 형식은 ``paper_theater.io`` 가 확정된 뒤에 붙인다 (0-8b).
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np

from paper_theater.config import CFG

__all__ = [
    "compute_band_area_mm2",
    "compute_band_width_px",
    "compute_exposure_band",
    "compute_exposure_bands",
    "compute_max_band_width_px",
    "find_boundary_side_pixels",
    "to_occlusion_pairs",
]


def compute_band_width_px(gap_mm: float) -> float:
    """간격 gap_mm 에서 드러나는 띠 폭 [px]. gap·tanθ/s.

    gap=3mm, θ=20° 에서 약 7.6 px (docs/constants.md).
    """
    if gap_mm < 0:
        raise ValueError(f"간격은 음수일 수 없다: {gap_mm}")
    return gap_mm * CFG.viewing.tan_theta / CFG.s_mm_per_px


def compute_max_band_width_px() -> float:
    """간격 총합 상한 T_mm 에서의 띠 폭 [px]. 채움 범위의 상한이다."""
    return CFG.max_exposure_band_px


def find_boundary_side_pixels(label_map: np.ndarray, side_id: int, other_id: int) -> np.ndarray:
    """side_id·other_id 공유 경계에 접한 **side_id 쪽** 화소. int32 [N,2] (row, col).

    4-인접 쌍 중 한쪽이 side_id, 다른 쪽이 other_id 인 것만 센다. 중복은 없다.
    양쪽을 합치면 ``toy_boundary.npz`` 가 담는 "그 쌍에 관여한 고유 화소" 와 같다.
    """
    label_map = np.asarray(label_map)
    if label_map.ndim != 2:
        raise ValueError(f"라벨맵은 2차원이어야 한다: {label_map.shape}")
    if side_id == other_id:
        raise ValueError(f"같은 영역끼리는 경계가 없다: {side_id}")

    left, right = label_map[:, :-1], label_map[:, 1:]
    top, bottom = label_map[:-1, :], label_map[1:, :]
    parts = [
        np.argwhere((left == side_id) & (right == other_id)),
        np.argwhere((left == other_id) & (right == side_id)) + (0, 1),
        np.argwhere((top == side_id) & (bottom == other_id)),
        np.argwhere((top == other_id) & (bottom == side_id)) + (1, 0),
    ]
    parts = [part for part in parts if part.size]
    if not parts:
        return np.zeros((0, 2), dtype=np.int32)
    return np.unique(np.concatenate(parts, axis=0), axis=0).astype(np.int32)


def compute_exposure_band(
    label_map: np.ndarray, front_id: int, back_id: int, *, band_px: float | None = None
) -> np.ndarray:
    """front_id 가 back_id 를 가릴 때 back_id 의 시트가 채워야 하는 띠. bool 마스크.

    front_id 영역 안에서 공유 경계로부터 ``band_px`` 이내인 화소다. 경계에 접한
    화소 자체(거리 0)도 포함한다. 두 영역이 맞닿아 있지 않으면 빈 마스크다.
    """
    import cv2

    label_map = np.asarray(label_map)
    band_px = compute_max_band_width_px() if band_px is None else float(band_px)
    if band_px < 0:
        raise ValueError(f"띠 폭은 음수일 수 없다: {band_px}")

    side_pixels = find_boundary_side_pixels(label_map, front_id, back_id)
    if side_pixels.shape[0] == 0:
        return np.zeros(label_map.shape, dtype=bool)

    # distanceTransform 은 '0 인 화소까지의 거리' 를 준다. 경계 화소만 0 으로 둔다.
    seed_image = np.ones(label_map.shape, dtype=np.uint8)
    seed_image[side_pixels[:, 0], side_pixels[:, 1]] = 0
    distance_px = cv2.distanceTransform(seed_image, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return (label_map == front_id) & (distance_px <= band_px)


def to_occlusion_pairs(relation_edges: Iterable[dict]) -> list[tuple[int, int]]:
    """relation.json 의 ``edges`` 를 (앞 영역, 뒤 영역) 쌍 목록으로 바꾼다.

    ``kind`` 가 ``adjacent`` 이고 방향이 정해진(±1) 간선만 남긴다. 방향 미정(0)은
    어느 쪽이 앞인지 모르므로 채울 방향도 정할 수 없고, 비인접 쌍은 공유 경계가
    없어 띠가 정의되지 않는다.

    **형식이 다른 간선은 건너뛰지 않고 멈춘다.** graph.json 의 Edge(u/v/type)처럼
    키가 다른 것이 들어오면 전부 건너뛰어 빈 결과가 조용히 나가기 때문이다.
    """
    required = ("a", "b", "kind", "direction")
    pairs: list[tuple[int, int]] = []
    for index, edge in enumerate(relation_edges):
        if not isinstance(edge, dict):
            raise TypeError(f"간선 {index} 가 dict 가 아니다: {type(edge).__name__}")
        missing = [key for key in required if key not in edge]
        if missing:
            raise KeyError(f"간선 {index} 에 {missing} 이 없다. relation.json 의 간선이어야 한다")
        if edge["direction"] not in (-1, 0, 1):
            raise ValueError(f"간선 {index} 의 direction 이 -1/0/1 이 아니다: {edge['direction']}")
        if edge["kind"] != "adjacent" or edge["direction"] == 0:
            continue
        a_id, b_id = int(edge["a"]), int(edge["b"])
        pairs.append((a_id, b_id) if edge["direction"] == 1 else (b_id, a_id))
    return pairs


def compute_exposure_bands(
    label_map: np.ndarray,
    occlusion_pairs: Iterable[tuple[int, int]],
    *,
    band_px: float | None = None,
) -> dict[str, np.ndarray]:
    """(앞 영역, 뒤 영역) 쌍마다 띠 마스크를 만든다.

    입력은 **정수 두 개짜리 쌍**으로 고정한다. relation.json 의 간선이면
    ``to_occlusion_pairs`` 로 바꿔서 넘긴다. 시트 간격 최적화(3.3)로 넘길 형태는
    아직 합의 전이라, 간선 스키마에 묶이지 않는 쪽을 택했다.

    키는 ``"{front_id}>{back_id}"`` 다. 무방향 키 ``"a-b"`` 와 헷갈리지 않게
    방향을 드러낸다.
    """
    bands: dict[str, np.ndarray] = {}
    for index, pair in enumerate(occlusion_pairs):
        if len(pair) != 2 or not all(isinstance(v, (int, np.integer)) for v in pair):
            raise TypeError(f"쌍 {index} 는 (앞 영역, 뒤 영역) 정수 두 개여야 한다: {pair!r}")
        front_id, back_id = int(pair[0]), int(pair[1])
        bands[f"{front_id}>{back_id}"] = compute_exposure_band(
            label_map, front_id, back_id, band_px=band_px
        )
    return bands


def compute_band_area_mm2(mask: np.ndarray) -> float:
    """띠 마스크의 면적 [mm²]. 화소 수 × s².

    허용 노출 E (``CFG.output`` 의 ``allowed_exposure_mm2``, 3주차 확정) 와
    같은 단위다.
    """
    scale_mm = CFG.s_mm_per_px
    return float(np.count_nonzero(mask)) * scale_mm * scale_mm

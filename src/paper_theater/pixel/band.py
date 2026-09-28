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
(``band_width_px(g_mm)``).

입출력
------
경계 화소의 정의는 4-인접이고, ``relation.boundary_lengths`` 와 같다
(tests/fixtures/README.md). 마스크는 라벨맵과 같은 모양의 bool 배열이다.
파일 형식은 ``paper_theater.io`` 가 확정된 뒤에 붙인다 (0-8b).
"""

from __future__ import annotations

import numpy as np

from paper_theater.config import CFG

__all__ = [
    "band_area_mm2",
    "band_width_px",
    "boundary_side_pixels",
    "exposure_band",
    "exposure_bands",
    "max_band_width_px",
]


def band_width_px(g_mm: float) -> float:
    """간격 g [mm] 에서 드러나는 띠 폭 [px]. g·tanθ/s.

    g=3mm, θ=20° 에서 약 7.6 px (docs/constants.md).
    """
    if g_mm < 0:
        raise ValueError(f"간격은 음수일 수 없다: {g_mm}")
    return g_mm * CFG.viewing.tan_theta / CFG.s_mm_per_px


def max_band_width_px() -> float:
    """간격 총합 상한 T_mm 에서의 띠 폭 [px]. 채움 범위의 상한이다."""
    return CFG.max_exposure_band_px


def boundary_side_pixels(labels: np.ndarray, a: int, b: int) -> np.ndarray:
    """a·b 공유 경계에 접한 **a 쪽** 화소. int32 [N,2] (row, col), 중복 없음.

    4-인접 쌍 중 한쪽이 a, 다른 쪽이 b 인 것만 센다. a 쪽과 b 쪽을 합치면
    ``toy_boundary.npz`` 가 담는 "그 쌍에 관여한 고유 화소" 와 같다.
    """
    lab = np.asarray(labels)
    if lab.ndim != 2:
        raise ValueError(f"라벨맵은 2차원이어야 한다: {lab.shape}")
    if a == b:
        raise ValueError(f"같은 영역끼리는 경계가 없다: {a}")

    parts = []
    left, right = lab[:, :-1], lab[:, 1:]
    parts.append(np.argwhere((left == a) & (right == b)))
    parts.append(np.argwhere((left == b) & (right == a)) + (0, 1))
    top, bottom = lab[:-1, :], lab[1:, :]
    parts.append(np.argwhere((top == a) & (bottom == b)))
    parts.append(np.argwhere((top == b) & (bottom == a)) + (1, 0))

    pts = (
        np.concatenate([p for p in parts if p.size], axis=0) if any(p.size for p in parts) else None
    )
    if pts is None:
        return np.zeros((0, 2), dtype=np.int32)
    return np.unique(pts, axis=0).astype(np.int32)


def exposure_band(
    labels: np.ndarray, front: int, back: int, *, band_px: float | None = None
) -> np.ndarray:
    """front 가 back 을 가릴 때 back 의 시트가 채워야 하는 띠. bool 마스크.

    front 영역 안에서 공유 경계로부터 ``band_px`` 이내인 화소다. 경계에 접한
    화소 자체(거리 0)도 포함한다. 두 영역이 맞닿아 있지 않으면 빈 마스크다.
    """
    import cv2

    lab = np.asarray(labels)
    band_px = max_band_width_px() if band_px is None else float(band_px)
    if band_px < 0:
        raise ValueError(f"띠 폭은 음수일 수 없다: {band_px}")

    pts = boundary_side_pixels(lab, front, back)
    inside = lab == front
    if pts.shape[0] == 0:
        return np.zeros(lab.shape, dtype=bool)

    # distanceTransform 은 '0 인 화소까지의 거리' 를 준다. 경계 화소만 0 으로 둔다.
    src = np.ones(lab.shape, dtype=np.uint8)
    src[pts[:, 0], pts[:, 1]] = 0
    dist = cv2.distanceTransform(src, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    return inside & (dist <= band_px)


def exposure_bands(
    labels: np.ndarray, edges: list[dict], *, band_px: float | None = None
) -> dict[str, np.ndarray]:
    """relation.json 의 ``edges`` 를 받아 쌍별 띠 마스크를 만든다.

    ``kind`` 가 ``adjacent`` 이고 방향이 정해진(±1) 간선만 쓴다. 방향 미정(0)은
    어느 쪽이 앞인지 모르므로 채울 방향도 정할 수 없다. 비인접 쌍은 공유
    경계가 없어 띠가 정의되지 않는다.

    키는 ``"{front}>{back}"`` 다. 무방향 키 ``"a-b"`` 와 헷갈리지 않게 방향을
    드러낸다.
    """
    out: dict[str, np.ndarray] = {}
    for e in edges:
        if e.get("kind") != "adjacent":
            continue
        d = e.get("direction", 0)
        if d == 0:
            continue
        front, back = (e["a"], e["b"]) if d == 1 else (e["b"], e["a"])
        out[f"{front}>{back}"] = exposure_band(labels, front, back, band_px=band_px)
    return out


def band_area_mm2(mask: np.ndarray) -> float:
    """띠 마스크의 면적 [mm²]. 화소 수 × s².

    허용 노출 E (``CFG.output`` 의 ``allowed_exposure_mm2``, 3주차 확정) 와
    같은 단위다.
    """
    s = CFG.s_mm_per_px
    return float(np.count_nonzero(mask)) * s * s

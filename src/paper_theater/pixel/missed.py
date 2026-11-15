"""SAM 이 놓친 화소 처리 — 재질문과 깊이 기준 채우기 (#172).

담당: 이윤교

문제
----
``masks_to_labels`` 는 어느 마스크에도 안 든 화소(미배정)를 한 값으로 보고 성분을 나눈다.
미배정 화소가 윤곽선 · 가는 틈으로 이어져 있으면 사진 전체에 걸친 영역 하나가 되고,
그 안에 앞쪽 물체(얼굴 · 목)와 먼 배경이 섞인다. 그 영역은 배경 깊이로 배정되어 앞쪽 조각이
뒤 시트로 간다. 그림체처럼 평평하게 칠한 면에서 SAM 이 자주 놓친다.

처리 (``segment_image(..., fill_missed=True)`` 에서만, 기본은 끔)
---------------------------------------------------------------
1. :func:`reprompt_missed` — 미배정 화소 위 격자 점마다 SAM 에 점 프롬프트로 다시 묻는다.
   대부분(``fill_missed_min_unassigned``)이 미배정 화소인 마스크만, 점수 높은 순으로 겹침을
   걸러 보탠다. 이미 잡힌 물체를 다시 덮는 큰 마스크는 버린다.
2. :func:`fill_by_depth` — 그래도 남은 미배정 화소를 맞닿은 영역 중 깊이(영역 중앙값)가 가장
   가까운 쪽으로 키워 채운다 (우선순위 큐 영역 확장). 어느 이웃과도 깊이 차가
   ``tau`` 를 넘으면 채우지 않고, 남은 덩어리는 각자 새 마스크가 된다.

결과 마스크는 그대로 ``masks_to_labels`` 에 넘긴다 — 계약(0..N-1, 4-연결 단일 성분, 작은
성분 흡수)은 그 함수가 지킨다.
"""

from __future__ import annotations

import heapq
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from paper_theater.config import CFG

__all__ = [
    "MissedStats",
    "fill_by_depth",
    "paint_masks",
    "refine_missed",
    "reprompt_missed",
]

# 점 (x, y) → (마스크들 [K×H×W bool], 점수들 [K])
Predict = Callable[[int, int], tuple[np.ndarray, np.ndarray]]


@dataclass
class MissedStats:
    unassigned_before: float = 0.0
    """SAM 마스크만으로 남은 미배정 비율."""
    n_seeds: int = 0
    """재질문한 점 수."""
    n_added: int = 0
    """보탠 마스크 수."""
    unassigned_after_reprompt: float = 0.0
    unassigned_after_fill: float = 0.0
    """깊이로 채우고도 남아 새 마스크가 된 화소 비율."""

    def to_doc(self) -> dict:
        return {
            k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in self.__dict__.items()
        }


def paint_masks(masks: Sequence[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    """``masks_to_labels`` 1 단계와 같은 규칙(큰 것부터 칠해 작은 것이 위)으로 칠한 맵. 미배정은 −1."""
    lab = np.full(shape, -1, np.int64)
    for i in sorted(range(len(masks)), key=lambda i: int(masks[i].sum()), reverse=True):
        lab[masks[i]] = i
    return lab


def _sam_predict(img_rgb: np.ndarray) -> Predict:
    from segment_anything import SamPredictor

    from paper_theater.pixel.segment import _load_sam

    pred = SamPredictor(_load_sam())
    pred.set_image(img_rgb)

    def predict(x: int, y: int):
        ms, sc, _ = pred.predict(
            point_coords=np.array([[x, y]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        return ms, sc

    return predict


def reprompt_missed(
    img_rgb: np.ndarray,
    masks: Sequence[np.ndarray],
    *,
    predict: Predict | None = None,
) -> tuple[list[np.ndarray], int]:
    """미배정 화소 위 격자 점으로 SAM 에 다시 물어 보탤 마스크를 고른다. (보탤 마스크, 점 수)

    ``predict`` 를 주면 SAM 대신 쓴다 (테스트용). 보탠 마스크는 미배정 화소만 남긴 것이라
    기존 마스크와 겹치지 않는다.
    """
    import cv2

    p = CFG.pixel
    h, w = img_rgb.shape[:2]
    un = paint_masks(masks, (h, w)) < 0
    if not un.any():
        return [], 0
    dist = cv2.distanceTransform(un.astype(np.uint8), cv2.DIST_L2, 5)
    step = p.fill_missed_grid_px
    ys, xs = np.mgrid[step // 2 : h : step, step // 2 : w : step]
    pts = [
        (int(x), int(y))
        for y, x in zip(ys.ravel(), xs.ravel(), strict=True)
        if dist[y, x] >= p.fill_missed_min_radius_px
    ]
    if not pts:
        return [], 0
    if predict is None:
        predict = _sam_predict(img_rgb)
    cand: list[tuple[float, int, np.ndarray]] = []
    for x, y in pts:
        ms, scores = predict(x, y)
        for m, s in zip(ms, scores, strict=True):
            m = np.asarray(m, bool)
            a = int(m.sum())
            if a < p.min_region_area_px or a > p.fill_missed_max_area_frac * h * w:
                continue
            if float(s) < p.fill_missed_min_score:
                continue
            if (m & un).sum() / a < p.fill_missed_min_unassigned:
                continue
            cand.append((float(s), a, m))
    cand.sort(key=lambda c: (-c[0], c[1]))  # 점수 높은 순, 같으면 작은 것 먼저 — 결정적
    taken = np.zeros((h, w), bool)
    out: list[np.ndarray] = []
    for _s, a, m in cand:
        if (m & taken).sum() / a > p.fill_missed_nms_overlap:
            continue
        add = m & un & ~taken
        if add.any():
            out.append(add)
        taken |= m
    return out, len(pts)


def fill_by_depth(
    masks: Sequence[np.ndarray], depth: np.ndarray, tau: float | None = None
) -> tuple[list[np.ndarray], float]:
    """남은 미배정 화소를 깊이가 가까운 이웃 마스크로 채운다. (새 마스크 목록, 남은 비율)

    비용은 |화소 깊이 − 이웃 마스크의 깊이 중앙값| 이고, 중앙값은 채우기 전 값으로 고정한다
    (채우는 순서가 결과를 흔들지 않게). 비용이 ``tau`` 를 넘는 화소는 남기고, 남은 4-연결
    덩어리는 각자 새 마스크가 된다. 반환 마스크는 서로 겹치지 않는다.
    """
    import cv2

    tau = CFG.pixel.fill_missed_depth_tau if tau is None else tau
    d = np.asarray(depth, np.float64)
    h, w = d.shape
    lab = paint_masks(masks, (h, w))
    ids = np.unique(lab[lab >= 0])
    if ids.size == 0:
        return [np.ones((h, w), bool)], 1.0
    med = {int(i): float(np.median(d[lab == i])) for i in ids}
    heap: list[tuple[float, int, int, int]] = []
    nb = ((-1, 0), (1, 0), (0, -1), (0, 1))

    def push(y: int, x: int) -> None:
        for dy, dx in nb:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and lab[yy, xx] >= 0:
                c = abs(d[y, x] - med[int(lab[yy, xx])])
                if c <= tau:
                    heapq.heappush(heap, (c, y, x, int(lab[yy, xx])))

    for y, x in zip(*np.nonzero(lab < 0), strict=True):
        push(int(y), int(x))
    while heap:
        _c, y, x, label = heapq.heappop(heap)
        if lab[y, x] >= 0:
            continue
        lab[y, x] = label
        for dy, dx in nb:
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and lab[yy, xx] < 0:
                c = abs(d[yy, xx] - med[label])
                if c <= tau:
                    heapq.heappush(heap, (c, yy, xx, label))
    left = lab < 0
    out = [lab == i for i in ids]
    k, cc = cv2.connectedComponents(left.astype(np.uint8), connectivity=4)
    out += [cc == j for j in range(1, k)]
    return out, float(left.mean())


def refine_missed(
    img_rgb: np.ndarray,
    masks: Sequence[np.ndarray],
    depth: np.ndarray,
    *,
    predict: Predict | None = None,
) -> tuple[list[np.ndarray], MissedStats]:
    """재질문 → 깊이로 채우기. 반환 마스크를 ``masks_to_labels`` 에 넘긴다."""
    if depth.shape != img_rgb.shape[:2]:
        raise ValueError(
            f"깊이맵 {depth.shape} 과 사진 {img_rgb.shape[:2]} 크기가 다르다"
        )
    st = MissedStats()
    shape = img_rgb.shape[:2]
    st.unassigned_before = float((paint_masks(masks, shape) < 0).mean())
    added, st.n_seeds = reprompt_missed(img_rgb, masks, predict=predict)
    st.n_added = len(added)
    both = list(masks) + added
    st.unassigned_after_reprompt = float((paint_masks(both, shape) < 0).mean())
    filled, st.unassigned_after_fill = fill_by_depth(both, depth)
    return filled, st

"""펴진 뒤 시트 사진에서 노출 띠 폭 재기 (E4).

담당: 정아람 · 입력은 :func:`.aruco.rectify` 결과, 치수는 :class:`.geom_specimen.GeomLayout`

방법
----
뒤 시트의 체커 · 빗금은 둘 다 잉크 비율이 50 % 이고, 앞 시트는 흰 종이다. 잉크 양 (1 − 밝기) 을
가로 ``window_mm`` × 세로 ``window_y_mm`` 상자로 평균하면 무늬 주기가 지워져 뒤 시트는 어디나 약 0.5,
앞 시트는 약 0 이 된다. 앞 시트 가장자리를 가로지르며 평균값은 상자 안 무늬 비율 f 에 **선형**으로
바뀌므로, 가운데 값을 지나는 곳이 가장자리다 (상자 크기에 따라 밀리지 않는다).

기울기 크기를 평균하는 방법은 쓰지 않는다. 빗금이 체커보다 무늬 경계가 촘촘해 값이 달라, 기준선 근처
(빗금) 와 문턱을 정한 오른쪽 (체커) 의 높이가 어긋나 가장자리가 0.8 mm 밀렸다 (합성 사진 시험).

행마다 그 지점 x_occ 을 선형 보간으로 찾고, 행 중앙값을 쓴다. 띠 폭은 ``ref_x − x_occ`` 다.
θ = 0 에서 정렬이 어긋나 앞 시트가 기준선 오른쪽까지 덮으면 음수가 된다 (그대로 기록한다).

낮은 값은 측정 구간 왼쪽 끝 3 mm (언제나 앞 시트), 높은 값은 오른쪽 끝 6 mm (언제나 뒤 체커) 의
행별 중앙값이다. 두 값의 차가 작으면 (대비 부족 · 마커 오인) 그 행은 버린다.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from paper_theater.measure.aruco import Rectified
from paper_theater.measure.geom_specimen import GeomLayout

__all__ = ["BandMeasure", "draw_check", "measure_band"]


@dataclass(frozen=True)
class BandMeasure:
    measured_mm: float
    """``ref_x − x_occ``. 실패면 NaN."""
    x_occ_mm: float
    row_iqr_mm: float
    """행별 x_occ 의 사분위 범위. 가장자리가 비뚤거나 측정이 흔들리면 커진다."""
    n_rows: int
    """쓴 행 수."""
    status: str
    """``ok`` 또는 실패 사유."""
    rows_mm: np.ndarray
    """쓴 행의 y [mm]."""
    x_occ_rows_mm: np.ndarray
    """행별 x_occ [mm]."""


def _ink(
    gray: np.ndarray, ppm: float, window_mm: float, window_y_mm: float
) -> np.ndarray:
    """상자 평균 잉크 양 (0 = 흰 종이, 1 = 검정)."""
    import cv2

    ink = 1.0 - gray.astype(np.float32) / 255.0
    kx = max(3, round(window_mm * ppm) | 1)
    ky = max(3, round(window_y_mm * ppm) | 1)
    return cv2.boxFilter(ink, -1, (kx, ky), borderType=cv2.BORDER_REFLECT)


def measure_band(
    rect: Rectified,
    layout: GeomLayout | None = None,
    *,
    window_mm: float | None = None,
    window_y_mm: float = 6.0,
    min_contrast: float = 0.15,
    min_rows_frac: float = 0.5,
) -> BandMeasure:
    """노출 띠 폭 [mm]. ``rect`` 는 뒤 시트 마커로 편 사진 (종이 전체 크기).

    ``window_mm`` 기본은 체커 주기 (2 칸). 상태: ``ok`` · ``low_contrast`` (쓸 수 있는 행이
    ``min_rows_frac`` 미만) · ``no_edge``.
    """
    layout = GeomLayout() if layout is None else layout
    window_mm = 2.0 * layout.checker_mm if window_mm is None else window_mm
    ppm = rect.px_per_mm
    gray = rect.image
    if gray.ndim == 3:
        import cv2

        gray = cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    tex = _ink(gray, ppm, window_mm, window_y_mm)

    xr = layout.ref_x_mm
    lo, hi = layout.measure_band_mm
    y0, y1 = layout.measure_rows_mm()
    c0, c1 = int(np.floor((xr + lo) * ppm)), int(np.ceil((xr + hi) * ppm))
    r0, r1 = int(np.floor(y0 * ppm)), int(np.ceil(y1 * ppm))
    sub = tex[r0:r1, c0:c1]
    x_mm = (np.arange(c0, c1) + 0.5) / ppm
    y_mm = (np.arange(r0, r1) + 0.5) / ppm

    left = x_mm <= xr + lo + 3.0
    right = x_mm >= xr + hi - 6.0
    low = np.median(sub[:, left], axis=1)
    high = np.median(sub[:, right], axis=1)
    usable = (high - low) >= min_contrast

    xs: list[float] = []
    ys: list[float] = []
    for k in np.flatnonzero(usable):
        thr = 0.5 * (low[k] + high[k])
        prof = sub[k]
        below = np.flatnonzero(prof < thr)
        # 오른쪽 (뒤 무늬) 에서 왼쪽으로 가며 처음 문턱 아래로 떨어지는 곳
        below = below[below < np.flatnonzero(right)[0]]
        if below.size == 0:
            continue
        j = int(below[-1])
        if j + 1 >= prof.size:
            continue
        a, b = prof[j], prof[j + 1]
        t = 0.0 if b == a else (thr - a) / (b - a)
        xs.append(float(x_mm[j] + t * (x_mm[j + 1] - x_mm[j])))
        ys.append(float(y_mm[k]))

    n_total = sub.shape[0]
    xs_a, ys_a = np.asarray(xs), np.asarray(ys)
    if usable.sum() < min_rows_frac * n_total:
        status = "low_contrast"
    elif xs_a.size < min_rows_frac * n_total:
        status = "no_edge"
    else:
        status = "ok"
    if status != "ok":
        return BandMeasure(
            float("nan"), float("nan"), float("nan"), int(xs_a.size), status, ys_a, xs_a
        )
    x_occ = float(np.median(xs_a))
    q1, q3 = np.percentile(xs_a, [25, 75])
    return BandMeasure(
        xr - x_occ, x_occ, float(q3 - q1), int(xs_a.size), status, ys_a, xs_a
    )


def draw_check(
    rect: Rectified, m: BandMeasure, layout: GeomLayout | None = None
) -> np.ndarray:
    """확인 이미지 (RGB): 기준선 파랑, 행별 가장자리 빨강 점, 중앙값 노랑 선. 측정 구간 둘레로 자른다."""
    import cv2

    layout = GeomLayout() if layout is None else layout
    ppm = rect.px_per_mm
    img = rect.image
    rgb = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB) if img.ndim == 2 else img.copy()
    xr = layout.ref_x_mm
    lo, hi = layout.measure_band_mm
    y0, y1 = layout.measure_rows_mm()
    cr = round(xr * ppm)
    cv2.line(rgb, (cr, int(y0 * ppm)), (cr, int(y1 * ppm)), (0, 90, 255), 1)
    for x, y in zip(m.x_occ_rows_mm, m.rows_mm):
        rgb[int(y * ppm), int(np.clip(x * ppm, 0, rgb.shape[1] - 1))] = (255, 0, 0)
    if m.status == "ok":
        cm = round(m.x_occ_mm * ppm)
        cv2.line(rgb, (cm, int(y0 * ppm)), (cm, int(y1 * ppm)), (255, 200, 0), 1)
    pad = 5.0
    r0, r1 = int((y0 - pad) * ppm), int((y1 + pad) * ppm)
    c0, c1 = int((xr + lo - pad) * ppm), int((xr + hi + pad) * ppm)
    return rgb[max(r0, 0) : r1, max(c0, 0) : c1]

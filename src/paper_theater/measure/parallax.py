"""예측 대 실물 — 배치 결과를 비껴본 모습 예측, 측정용 인쇄, 촬영 사진과 비교 (R4).

담당: 정아람 · 쓰는 곳: ``scripts/r4/pvr_prepare.py``, ``scripts/r4/pvr_compare.py`` · 장치 ``docs/r4-rig.md``

무엇을 비교하는가
-----------------
배정 · z 대로 시트를 잘라 상자에 꽂고 θ 만큼 비껴 찍으면, 앞 시트 가장자리 뒤에서 뒤 시트의 노출 띠가
드러난다. 그 띠를 **검정**으로 인쇄해 두고 (영역은 시트마다 다른 옅은 단색), 사진에서 검정이 보이는
자리와 예측한 자리를 겹쳐 본다. E4 처럼 빗금을 쓰지 않는 것은 띠가 0.2 mm 정도로 좁은 쌍이 있어서다 —
빗금은 주기 (1 mm) 보다 좁은 띠를 가르지 못한다.

좌표 · 시차
-----------
캔버스 = 그림 (``labels`` 와 같은 격자, 화소 s mm) + 둘레 여백 ``margin_px``. 모든 시트가 같은 캔버스
크기로 인쇄되고, 맨 앞 시트 여백 네 모서리에 마커가 있다. 사진은 그 마커로 **맨 앞 평면** 에 편다.

카메라는 캔버스 가운데 높이에서 거리 D, 오른쪽으로 θ 에 있다: C = (cx + D·sinθ, cy, −D·cosθ),
z 는 뒤쪽이 +. 깊이 z 의 점 (x_b, y_b) 가 맨 앞 평면에 보이는 자리는
``x_f = t·C_x + (1 − t)·x_b``, ``t = z / (z + D·cosθ)`` (y 도 같다). 맨 앞 평면의 화소마다 앞 시트부터
거꾸로 되짚어 (``x_b = (x_f − t·C_x)/(1 − t)``) 처음 종이가 있는 시트가 보인다. D → ∞ 면
``x_b = x_f − z·tanθ`` 로 노출 띠 폭 ``g·tanθ`` (``pixel.band``) 와 같아진다.

종이 모양 (재료) 은 시트마다 영역 ∪ 노출 띠 (``print_sheet.band_masks``) ∪ 지지대
(``print_sheet.support_masks``) ∪ 프레임 ∪ 여백이다 — 도면 · 인쇄 단계와 같은 모양이라 떠 있는 조각도
잘랐을 때 붙어 있다. 지지대는 측정용 인쇄에서 옅은 색이라 띠 검출 (:func:`detect_band`) 에 걸리지 않지만,
종이라서 뒤 시트를 가린다 (:func:`predict_view`). 라벨맵은 도면과 같은 (매팅한) 것을 넘긴다
(``run_pipeline.py`` 의 ``labels_drawing.npy``) — 매팅 전 라벨맵은 경계가 달라 좁은 띠가 어긋난다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from paper_theater.measure.aruco import Marker, draw_marker

__all__ = [
    "Canvas",
    "Compare",
    "Materials",
    "compare_bands",
    "detect_band",
    "measure_prints",
    "predict_view",
    "sheet_materials",
    "slot_z",
]


@dataclass(frozen=True)
class Canvas:
    """그림 + 여백. 그림 화소 (r, c) 는 캔버스 화소 (r + margin_px, c + margin_px)."""

    shape: tuple[int, int]
    """그림 (labels) 모양."""
    mm_per_px: float
    margin_px: int
    marker_size_mm: float = 12.0
    marker_ids: tuple[int, int, int, int] = (10, 11, 12, 13)
    """DICT_4X4_50 의 10~13. E4 시험편 (0~3) 과 섞이지 않게."""

    @property
    def size_px(self) -> tuple[int, int]:
        h, w = self.shape
        return h + 2 * self.margin_px, w + 2 * self.margin_px

    @property
    def size_mm(self) -> tuple[float, float]:
        """(가로, 세로) mm."""
        h, w = self.size_px
        return w * self.mm_per_px, h * self.mm_per_px

    @property
    def margin_mm(self) -> float:
        return self.margin_px * self.mm_per_px

    def markers(self) -> dict[int, Marker]:
        """맨 앞 시트 여백 네 모서리 (왼쪽 위부터 시계 방향). 여백 가운데에 놓는다."""
        W, H = self.size_mm
        s = self.marker_size_mm
        off = max(1.0, (self.margin_mm - s) / 2)
        pos = [
            (off, off),
            (W - off - s, off),
            (W - off - s, H - off - s),
            (off, H - off - s),
        ]
        return {i: Marker(i, x, y, s) for i, (x, y) in zip(self.marker_ids, pos)}

    @classmethod
    def for_labels(
        cls, shape: tuple[int, int], mm_per_px: float, margin_mm: float = 20.0
    ) -> Canvas:
        return cls(tuple(shape), float(mm_per_px), round(margin_mm / mm_per_px))


def slot_z(
    z_mm: Mapping[int, float], pitch_mm: float = 2.0
) -> dict[int, tuple[int, float]]:
    """시트 → (슬롯 번호, 슬롯 z mm). 슬롯 0 = 맨 앞 시트 자리.

    z 를 가장 가까운 슬롯으로 반올림하되, 앞 시트보다 적어도 한 슬롯 뒤에 오게 민다 (같은 슬롯에 두 장을
    꽂을 수 없다). 반올림 오차는 부르는 쪽이 ``슬롯 z − z`` 로 본다.
    """
    out: dict[int, tuple[int, float]] = {}
    z0 = min(z_mm.values())
    prev = -1
    for k in sorted(z_mm, key=lambda k: (z_mm[k], k)):
        n = max(round((z_mm[k] - z0) / pitch_mm), prev + 1)
        out[int(k)] = (n, n * pitch_mm)
        prev = n
    return out


@dataclass(frozen=True)
class Materials:
    canvas: Canvas
    region: dict[int, np.ndarray]
    """시트 → 캔버스 크기 bool. 그 시트에 배정된 영역."""
    band: dict[int, np.ndarray]
    """시트 → 노출 띠 (영역과 겹치지 않는 부분)."""
    support: dict[int, np.ndarray]
    """시트 → 지지대 (영역 · 띠와 겹치지 않는 부분)."""
    frame: np.ndarray
    """모든 시트 공통 — 그림 테두리 띠 ∪ 여백."""
    pair_band: dict[tuple[int, int], np.ndarray]
    """(앞 영역, 뒤 영역) → 그 쌍의 띠 (캔버스 크기). 뒤 영역의 시트에 인쇄된다."""
    pair_sheet: dict[tuple[int, int], int]
    """(앞, 뒤) → 띠가 인쇄된 시트."""
    pair_length_mm: dict[tuple[int, int], float]
    """(앞, 뒤) → 공유 경계 길이 [mm] (4-인접 경계 화소 쌍 수 × s)."""

    @property
    def sheets(self) -> list[int]:
        return sorted(self.region)

    def material(self, k: int) -> np.ndarray:
        return self.region[k] | self.band[k] | self.support[k] | self.frame


def _pad(mask: np.ndarray, m: int, value: bool = False) -> np.ndarray:
    return np.pad(mask, m, constant_values=value)


def sheet_materials(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    z_mm: Mapping[int, float],
    canvas: Canvas,
    *,
    support_px: float | None = None,
) -> Materials:
    """시트별 종이 모양. 띠 폭은 z 간격과 ``CFG.viewing`` θ 로 정한다 (``print_sheet.band_widths_from_z``).

    ``support_px``: 지지대 폭 [px]. 기본 ``CFG.w_min_px`` (인쇄 · 도면과 같다), 0 이면 지지대 없이.
    """
    from paper_theater.geometry.drawing import frame_band
    from paper_theater.graph.adjacency import build_adjacency
    from paper_theater.pixel.band import compute_exposure_band
    from paper_theater.pixel.print_sheet import band_widths_from_z, support_masks

    labels = np.asarray(labels)
    m = canvas.margin_px
    sheets = sorted({int(v) for v in sheet.values()})
    region = {k: np.zeros(labels.shape, bool) for k in sheets}
    for rid in np.unique(labels):
        region[int(sheet[int(rid)])] |= labels == rid
    widths = band_widths_from_z(labels, sheet, z_mm)
    adj = build_adjacency(labels).pairs
    pair_band: dict[tuple[int, int], np.ndarray] = {}
    pair_sheet: dict[tuple[int, int], int] = {}
    pair_len: dict[tuple[int, int], float] = {}
    band = {k: np.zeros(labels.shape, bool) for k in sheets}
    for (front, back), (_fs, bs, _gap, wpx) in widths.items():
        b = compute_exposure_band(labels, front, back, band_px=wpx)
        pair_band[(front, back)] = _pad(b, m)
        pair_sheet[(front, back)] = int(bs)
        n = adj.get((front, back), adj.get((back, front), 0))
        pair_len[(front, back)] = float(n) * canvas.mm_per_px
        band[int(bs)] |= b
    band = {k: band[k] & ~region[k] for k in sheets}
    sup = support_masks(labels, sheet, support_px=support_px)
    support = {
        k: sup.get(k, np.zeros(labels.shape, bool)) & ~region[k] & ~band[k]
        for k in sheets
    }
    frame = _pad(frame_band(labels.shape), m, True)
    return Materials(
        canvas,
        {k: _pad(v, m) for k, v in region.items()},
        {k: _pad(v, m) for k, v in band.items()},
        {k: _pad(v, m) for k, v in support.items()},
        frame,
        pair_band,
        pair_sheet,
        pair_len,
    )


def _upsample(mask: np.ndarray, up: int) -> np.ndarray:
    return np.repeat(np.repeat(mask, up, axis=0), up, axis=1)


def measure_prints(
    mat: Materials, *, up: int = 3, outline: bool = True
) -> dict[int, np.ndarray]:
    """시트 → 측정용 인쇄 그림 (uint8 회색, 캔버스 × ``up`` 해상도).

    - 영역: 시트마다 다른 옅은 단색 (앞일수록 밝다). 검정 띠와 헷갈리지 않게 어둡게 하지 않는다.
    - 노출 띠: 검정 단색.
    - 지지대 · 프레임 · 여백: 아주 옅은 회색 (띠 검출에 안 걸린다). 맨 앞 시트 여백에만 마커.
    - 종이 밖 (잘라낼 곳): 흰색, ``outline`` 이면 재료 경계에 회색 선 (자를 자리).
    """
    import cv2

    c = mat.canvas
    ppm = up / c.mm_per_px
    out: dict[int, np.ndarray] = {}
    n = len(mat.sheets)
    for k in mat.sheets:
        reg = _upsample(mat.region[k], up)
        bnd = _upsample(mat.band[k], up)
        frm = _upsample(mat.frame | mat.support[k], up)
        img = np.full(reg.shape, 255, np.uint8)
        img[frm] = 240
        img[reg] = int(230 - 45 * k / max(n - 1, 1))
        img[bnd] = 0
        if outline:
            mat_k = _upsample(mat.material(k), up).astype(np.uint8)
            edge = (
                cv2.morphologyEx(mat_k, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
                > 0
            )
            img[edge & ~_upsample(mat.material(k), up)] = 150
        if k == mat.sheets[0]:
            for mk in c.markers().values():
                q = 2.0
                r0, r1 = int((mk.y_mm - q) * ppm), int((mk.y_mm + mk.size_mm + q) * ppm)
                c0, c1 = int((mk.x_mm - q) * ppm), int((mk.x_mm + mk.size_mm + q) * ppm)
                img[max(r0, 0) : r1, max(c0, 0) : c1] = 255
                draw_marker(img, mk, ppm)
        out[k] = img
    return out


@dataclass(frozen=True)
class View:
    sheet: np.ndarray
    """캔버스 크기 int — 보이는 시트 번호, 아무 종이도 없으면 −1."""
    band: np.ndarray
    """보이는 자리가 노출 띠인가 (bool)."""
    pair: np.ndarray
    """보이는 띠의 쌍 번호 (``pairs`` 의 인덱스), 띠가 아니면 −1."""
    pairs: tuple[tuple[int, int], ...]


def predict_view(
    mat: Materials,
    z_mm: Mapping[int, float],
    theta_deg: float,
    distance_mm: float = 400.0,
    *,
    up: int = 1,
) -> View:
    """맨 앞 평면에서 본 모습 (캔버스 격자 × ``up``). 앞 시트부터 되짚어 처음 종이가 있는 시트를 고른다."""
    c = mat.canvas
    H, W = c.size_px
    s = c.mm_per_px / up
    h, w = H * up, W * up
    xf = (np.arange(w) + 0.5) * s
    yf = (np.arange(h) + 0.5) * s
    Xf, Yf = np.meshgrid(xf, yf)
    Wmm, Hmm = c.size_mm
    th = math.radians(theta_deg)
    cx = Wmm / 2 + distance_mm * math.sin(th)
    cy = Hmm / 2
    dcos = distance_mm * math.cos(th)
    z0 = min(z_mm[k] for k in mat.sheets)

    pairs = tuple(sorted(mat.pair_band))
    vis = np.full((h, w), -1, int)
    band = np.zeros((h, w), bool)
    pair = np.full((h, w), -1, int)
    todo = np.ones((h, w), bool)
    for k in sorted(mat.sheets, key=lambda k: z_mm[k]):
        z = float(z_mm[k]) - z0
        t = z / (z + dcos)
        xb = (Xf - t * cx) / (1 - t)
        yb = (Yf - t * cy) / (1 - t)
        ci = np.floor(xb / c.mm_per_px).astype(int)
        ri = np.floor(yb / c.mm_per_px).astype(int)
        inside = (ri >= 0) & (ri < H) & (ci >= 0) & (ci < W)
        rr, cc = np.clip(ri, 0, H - 1), np.clip(ci, 0, W - 1)
        hit = todo & inside & mat.material(k)[rr, cc]
        vis[hit] = k
        is_band = hit & mat.band[k][rr, cc]
        band |= is_band
        for j, p in enumerate(pairs):
            if mat.pair_sheet[p] == k:
                pair[is_band & mat.pair_band[p][rr, cc] & (pair < 0)] = j
        todo &= ~hit
    return View(vis, band, pair, pairs)


def detect_band(
    gray: np.ndarray, px_per_mm: float, *, frac: float = 0.45
) -> np.ndarray:
    """펴진 사진에서 노출 띠 (검정) 자리 (bool).

    측정용 인쇄는 띠만 검정이고 영역은 흰 종이의 70 % 이상 밝기라 (:func:`measure_prints`), 0.3 mm 상자로
    살짝 고른 밝기가 ``frac × 종이 흰색`` 보다 어두운 곳을 띠로 본다. 종이 흰색은 밝기 95 백분위다
    (조명 세기에 따라 문턱이 같이 움직인다). 띠 넓이가 작아 오츠 문턱은 옅은 회색끼리를 갈라 버린다.
    빗금 무늬로 찾으면 무늬 주기 (1 mm) 보다 좁은 띠를 못 가른다.
    """
    import cv2

    g = gray if gray.ndim == 2 else cv2.cvtColor(gray, cv2.COLOR_RGB2GRAY)
    k = max(1, round(0.3 * px_per_mm) | 1)
    g = cv2.blur(g, (k, k)) if k > 1 else g
    white = float(np.percentile(g, 95))
    return g < frac * white


@dataclass(frozen=True)
class Compare:
    iou: float
    precision: float
    """측정 띠 중 예측 안에 든 비율."""
    recall: float
    """예측 띠 중 측정된 비율."""
    predicted_mm2: float
    measured_mm2: float
    pairs: list[dict]
    """쌍마다 front · back · sheet · length_mm · n_rows · pred_mm2 · meas_mm2 · pred_width_mm ·
    meas_width_mm · error_mm (폭은 행별 가로 폭의 중앙값, 오차는 행별 차의 중앙값)."""

    def to_doc(self) -> dict:
        return {
            "iou": self.iou,
            "precision": self.precision,
            "recall": self.recall,
            "predicted_mm2": self.predicted_mm2,
            "measured_mm2": self.measured_mm2,
            "pairs": self.pairs,
        }


def compare_bands(
    view: View,
    measured: np.ndarray,
    mat: Materials,
    *,
    zone_mm: float = 2.0,
    min_rows: int = 5,
) -> Compare:
    """예측 띠 (``view.band``) 와 측정 띠 (``measured``, 같은 격자) 비교. 그림 안만 센다 (여백의 마커 제외).

    측정 띠 화소는 **가장 가까운 예측 띠 화소의 쌍** 하나에 준다 (거리 ``zone_mm`` 이내만). 쌍마다 예측 띠를
    부풀려 세면 이웃 쌍의 띠가 양쪽에 다 들어가 짧은 쌍의 폭이 부풀었다 (p035 합성 사진에서 +2.7 mm).
    시차가 가로라 띠 폭은 **행마다 가로 화소 수**로 재고, 예측 띠가 있는 행의 중앙값을 쓴다.
    넓이를 공유 경계 길이로 나누면 띠가 안 보이는 쪽 가장자리까지 길이에 들어가 폭이 작게 나온다.
    예측 띠가 있는 행이 ``min_rows`` 보다 적은 쌍은 폭을 내지 않는다.
    """
    from scipy import ndimage

    if measured.shape != view.band.shape:
        raise ValueError(
            f"측정 {measured.shape} 와 예측 {view.band.shape} 격자가 다르다"
        )
    up = view.band.shape[1] // mat.canvas.size_px[1]
    px_mm = mat.canvas.mm_per_px / up
    a = px_mm * px_mm
    m = mat.canvas.margin_px * up
    picture = np.zeros(view.band.shape, bool)
    picture[m:-m, m:-m] = True
    p, q = view.band & picture, measured.astype(bool) & picture
    inter, union = int((p & q).sum()), int((p | q).sum())
    owned = (view.pair >= 0) & picture
    if owned.any():
        dist, (ri, ci) = ndimage.distance_transform_edt(~owned, return_indices=True)
        owner = np.where(dist * px_mm <= zone_mm, view.pair[ri, ci], -1)
    else:
        owner = np.full(view.pair.shape, -1, int)
    rows = []
    for j, pr in enumerate(view.pairs):
        mine = (view.pair == j) & picture
        pred_row = mine.sum(axis=1)
        used = pred_row > 0
        if used.sum() < min_rows:
            continue
        got = q & (owner == j)
        meas_row = got.sum(axis=1)
        pw = pred_row[used] * px_mm
        mw = meas_row[used] * px_mm
        rows.append(
            {
                "front": int(pr[0]),
                "back": int(pr[1]),
                "sheet": int(mat.pair_sheet[pr]),
                "length_mm": round(mat.pair_length_mm.get(pr, 0.0), 2),
                "n_rows": int(used.sum()),
                "pred_mm2": round(float(mine.sum()) * a, 3),
                "meas_mm2": round(float(got.sum()) * a, 3),
                "pred_width_mm": round(float(np.median(pw)), 3),
                "meas_width_mm": round(float(np.median(mw)), 3),
                "error_mm": round(float(np.median(mw - pw)), 3),
            }
        )
    return Compare(
        iou=inter / union if union else float("nan"),
        precision=inter / int(q.sum()) if q.any() else float("nan"),
        recall=inter / int(p.sum()) if p.any() else float("nan"),
        predicted_mm2=float(p.sum()) * a,
        measured_mm2=float(q.sum()) * a,
        pairs=rows,
    )

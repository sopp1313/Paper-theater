"""E4 기하 검증 시험편 — 앞 시트 (직선 창) 와 뒤 시트 (체커 + 「미복원」 빗금 + 마커), 촬영 계획표.

담당: 정아람 · 사전등록 ``docs/preregistration.md`` E4 · 장치 ``docs/r4-rig.md``

무엇을 재는가
-------------
앞 시트에 창을 내고 그 뒤 g [mm] 에 뒤 시트를 둔다. 정면에서 θ 만큼 오른쪽으로 비껴보면 창의
**왼쪽 가장자리** 뒤에 숨어 있던 뒤 시트가 ``g·tanθ`` 만큼 드러난다. 뒤 시트에서 그 자리 (기준선
왼쪽) 에 「미복원」 빗금을 인쇄해 두었으므로, 드러난 빗금 폭이 노출 띠 폭이다.

측정은 뒤 시트 마커로 사진을 뒤 시트 평면 mm 좌표로 편 다음 (:mod:`.aruco`), 앞 시트 가장자리가
가리는 자리 x_occ 를 찾는다 (:mod:`.band_edge`). 띠 폭은 ``x_ref − x_occ`` 다. 앞 시트는 흰 종이라
무늬가 없고, 뒤 시트는 체커 · 빗금 모두 촘촘한 무늬라 국소 대비로 둘을 가른다.

배치
----
두 시트는 같은 크기 (기본 A4 세로) 로 자르고 상자 모서리에 붙여 맞춘다. 그러면 앞 창 왼쪽 가장자리
``window_x_mm`` 와 뒤 기준선 ``ref_x_mm`` 가 같은 x 에 온다 (둘 다 종이 왼쪽에서 잰 값이라 기본값이 같다).
마커는 뒤 시트에서 **창 안쪽으로 inset 만큼** 들어가 있어 θ = 30°, g = 12 mm 에서도 앞 시트에 가리지 않는다.

좌표는 종이 왼쪽 위가 원점, x 는 오른쪽, y 는 아래 [mm].
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from paper_theater.measure.aruco import Marker, draw_marker

__all__ = [
    "GAPS_MM",
    "REPS",
    "THETAS_DEG",
    "GeomLayout",
    "geom_plan",
    "plan_filename",
    "render_back",
    "render_front",
    "save_print",
]

GAPS_MM = (2, 4, 6, 8, 10, 12)
"""E4 표본의 간격 [mm]. 슬롯 2 mm 간격 상자로 낸다."""
THETAS_DEG = (0, 10, 20, 30)
"""E4 표본의 관찰각 [°]."""
REPS = (1, 2, 3)
"""E4 반복 회차."""


@dataclass(frozen=True)
class GeomLayout:
    """두 시트의 치수 [mm]. 인쇄와 측정이 같은 값을 써야 한다 (``layout.json`` 으로 함께 저장)."""

    paper_mm: tuple[float, float] = (210.0, 297.0)
    """(가로, 세로). A4 세로."""
    window_x_mm: float = 30.0
    """앞 창 왼쪽 가장자리 = 측정 가장자리."""
    window_y_mm: float = 50.0
    window_size_mm: tuple[float, float] = (150.0, 120.0)
    ref_x_mm: float = 30.0
    """뒤 시트 기준선. θ = 0 에서 앞 창 가장자리 바로 뒤."""
    hatch_width_mm: float = 15.0
    """기준선 왼쪽 빗금 폭. 최대 노출 12·tan30° ≈ 6.9 mm 보다 넉넉해야 한다."""
    hatch_period_mm: float = 1.0
    """45° 빗금 주기 (선 · 틈 반씩)."""
    checker_mm: float = 1.0
    """체커 한 칸. 측정 상자 가로가 체커 주기 (2 칸) 라 작을수록 가장자리 해상도가 좋다."""
    marker_size_mm: float = 12.0
    marker_inset_mm: float = 15.0
    """창 가장자리에서 마커까지. 노출 최대값보다 커야 앞 시트에 가리지 않는다."""
    marker_quiet_mm: float = 3.0
    """마커 둘레 흰 여백."""
    measure_band_mm: tuple[float, float] = (-15.0, 12.0)
    """측정 구간 x 범위, 기준선 기준 (왼쪽 −, 오른쪽 +)."""
    marker_ids: tuple[int, int, int, int] = (0, 1, 2, 3)
    """(왼쪽 위, 오른쪽 위, 오른쪽 아래, 왼쪽 아래)."""

    def back_markers(self) -> dict[int, Marker]:
        wx, wy = self.window_x_mm, self.window_y_mm
        ww, wh = self.window_size_mm
        s, i = self.marker_size_mm, self.marker_inset_mm
        x0, x1 = wx + i, wx + ww - i - s
        y0, y1 = wy + i, wy + wh - i - s
        pos = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
        return {m: Marker(m, x, y, s) for m, (x, y) in zip(self.marker_ids, pos)}

    def measure_rows_mm(self) -> tuple[float, float]:
        """측정에 쓰는 y 범위. 위 · 아래 마커 사이 (여백 5 mm)."""
        m = self.back_markers()
        top = m[self.marker_ids[0]].y_mm + self.marker_size_mm + 5.0
        bottom = m[self.marker_ids[3]].y_mm - 5.0
        return top, bottom

    def to_doc(self) -> dict:
        return asdict(self)

    @classmethod
    def from_doc(cls, doc: dict) -> GeomLayout:
        return cls(
            **{k: tuple(v) if isinstance(v, list) else v for k, v in doc.items()}
        )


def _canvas(layout: GeomLayout, ppm: float) -> np.ndarray:
    w, h = layout.paper_mm
    return np.full((round(h * ppm), round(w * ppm)), 255, np.uint8)


def _grid_mm(shape: tuple[int, int], ppm: float) -> tuple[np.ndarray, np.ndarray]:
    """화소 중심의 (x, y) mm."""
    h, w = shape
    x = (np.arange(w) + 0.5) / ppm
    y = (np.arange(h) + 0.5) / ppm
    return np.meshgrid(x, y)


def _scale_bar(
    img: np.ndarray, ppm: float, x_mm: float, y_mm: float, length_mm: float = 100.0
) -> None:
    """축척 확인용 막대. 10 mm 마다 눈금."""
    r = round(y_mm * ppm)
    c0, c1 = round(x_mm * ppm), round((x_mm + length_mm) * ppm)
    t = max(1, round(0.4 * ppm))
    img[r : r + t, c0:c1] = 0
    for k in range(int(length_mm // 10) + 1):
        c = round((x_mm + 10 * k) * ppm)
        tick = round((4.0 if k % 5 == 0 else 2.0) * ppm)
        img[r - tick : r, c : c + t] = 0


def _text(
    img: np.ndarray, ppm: float, x_mm: float, y_mm: float, lines: list[str]
) -> None:
    from PIL import Image, ImageDraw

    pil = Image.fromarray(img)
    d = ImageDraw.Draw(pil)
    for k, s in enumerate(lines):
        d.text(
            (x_mm * ppm, (y_mm + 5.0 * k) * ppm),
            s,
            fill=0,
            font_size=max(10, int(3.0 * ppm)),
        )
    img[:] = np.asarray(pil)


def render_front(layout: GeomLayout, px_per_mm: float) -> np.ndarray:
    """앞 시트 (H×W uint8). 흰 바탕에 창 모서리 표시 (창 바깥 2 mm, 자를 때 기준) 와 축척 막대만 있다.

    창 안 · 가장자리에는 아무것도 인쇄하지 않는다 — 가장자리에 선이 남으면 측정이 그것을 무늬로 본다.
    """
    ppm = px_per_mm
    img = _canvas(layout, ppm)
    wx, wy = layout.window_x_mm, layout.window_y_mm
    ww, wh = layout.window_size_mm
    t = max(1, round(0.3 * ppm))
    arm, off = 8.0, 2.0
    for cx, sx in ((wx, -1), (wx + ww, 1)):
        for cy, sy in ((wy, -1), (wy + wh, 1)):
            # 모서리 바깥쪽 L 자: 창 가장자리 연장선 위, off mm 떨어진 곳부터 arm mm
            r = round(cy * ppm)
            c = round(cx * ppm)
            a0, a1 = sorted((cx + sx * off, cx + sx * (off + arm)))
            img[r : r + t, round(a0 * ppm) : round(a1 * ppm)] = 0
            b0, b1 = sorted((cy + sy * off, cy + sy * (off + arm)))
            img[round(b0 * ppm) : round(b1 * ppm), c : c + t] = 0
    # 정렬 눈금: 종이 위 · 아래 끝에 측정 가장자리 x
    tick = round(6 * ppm)
    c = round(wx * ppm)
    img[:tick, c : c + t] = 0
    img[-tick:, c : c + t] = 0
    _scale_bar(img, ppm, 20.0, layout.paper_mm[1] - 45.0)
    _text(
        img,
        ppm,
        20.0,
        layout.paper_mm[1] - 38.0,
        [
            "paper-theater E4 FRONT sheet - cut the window along the corner marks",
            f"window x {wx:g}..{wx + ww:g} mm, y {wy:g}..{wy + wh:g} mm; measuring edge = LEFT edge",
            "print at 100% (actual size); the bar above must be 100 mm",
        ],
    )
    return img


def render_back(layout: GeomLayout, px_per_mm: float) -> np.ndarray:
    """뒤 시트 (H×W uint8). 기준선 왼쪽 빗금, 오른쪽 체커, 창 안쪽 네 모서리 마커."""
    ppm = px_per_mm
    img = _canvas(layout, ppm)
    X, Y = _grid_mm(img.shape, ppm)
    wx, wy = layout.window_x_mm, layout.window_y_mm
    ww, wh = layout.window_size_mm
    xr = layout.ref_x_mm
    pad = 10.0  # 창보다 넉넉히 칠한다 (비껴보면 창 밖이 보인다)
    rows = (Y >= wy - pad) & (Y <= wy + wh + pad)

    hatch = rows & (X >= xr - layout.hatch_width_mm) & (X < xr)
    p = layout.hatch_period_mm
    stripe = np.mod((X + Y) / math.sqrt(2.0), p / math.sqrt(2.0)) < p / (
        2 * math.sqrt(2.0)
    )
    img[hatch & stripe] = 0

    checker = rows & (X >= xr) & (X <= wx + ww + pad)
    q = layout.checker_mm
    cells = (np.floor((X - xr) / q).astype(int) + np.floor(Y / q).astype(int)) % 2 == 0
    img[checker & cells] = 0

    quiet = layout.marker_quiet_mm
    for m in layout.back_markers().values():
        clear = (
            (X >= m.x_mm - quiet)
            & (X <= m.x_mm + m.size_mm + quiet)
            & (Y >= m.y_mm - quiet)
            & (Y <= m.y_mm + m.size_mm + quiet)
        )
        img[clear] = 255
        draw_marker(img, m, ppm)

    t = max(1, round(0.3 * ppm))
    tick = round(6 * ppm)
    c = round(xr * ppm)
    img[:tick, c : c + t] = 0
    img[-tick:, c : c + t] = 0
    _scale_bar(img, ppm, 20.0, layout.paper_mm[1] - 45.0)
    _text(
        img,
        ppm,
        20.0,
        layout.paper_mm[1] - 38.0,
        [
            "paper-theater E4 BACK sheet - do not cut",
            f"reference line x = {xr:g} mm (left: hatch {layout.hatch_width_mm:g} mm, right: checker {q:g} mm)",
            "print at 100% (actual size); the bar above must be 100 mm",
        ],
    )
    return img


def save_print(img: np.ndarray, path: str | Path, px_per_mm: float) -> list[Path]:
    """같은 그림을 PNG (dpi 기록) 와 PDF (쪽 크기 = 실제 크기) 로 쓴다. 쓴 파일 목록."""
    from PIL import Image

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    dpi = px_per_mm * 25.4
    pil = Image.fromarray(img)
    png, pdf = path.with_suffix(".png"), path.with_suffix(".pdf")
    pil.save(png, dpi=(dpi, dpi))
    pil.save(pdf, "PDF", resolution=dpi)
    return [png, pdf]


def plan_filename(g_mm: float, theta_deg: float, rep: int) -> str:
    """``geom_g06_t20_r2.jpg`` 형식."""
    return f"geom_g{round(g_mm):02d}_t{round(theta_deg):02d}_r{int(rep)}.jpg"


@dataclass(frozen=True)
class PlanRow:
    order: int
    g_mm: float
    theta_deg: float
    rep: int
    filename: str
    predicted_band_mm: float
    placement: int
    """카메라 배치 번호 (1부터). 바뀌면 카메라를 치웠다가 θ 표시에 다시 놓는다 — 같은 θ 가 이어져도.
    E4 회귀의 독립 단위 (군집) 다 (``measure.geom_fit.fit_geom``)."""
    done: str = field(default="")


def geom_plan(
    seed: int = 20261115,
    *,
    gaps_mm=GAPS_MM,
    thetas_deg=THETAS_DEG,
    reps=REPS,
    block_theta: bool = True,
) -> list[PlanRow]:
    """E4 촬영 순서 (사전등록 E4 「표본」, 변경 기록 2026-11-19).

    기본은 (회차, θ) 블록: 회차마다 θ 블록 순서를 따로 섞고, 블록 안에서 g 순서를 섞는다. 블록마다
    카메라를 다시 놓으므로 (4 × 3 = 12번) 회차가 카메라 배치까지 포함한 진짜 반복이 된다. θ 블록만 두고
    회차를 그 안에 섞으면 카메라를 4번만 놓아, 배치 각도 오차를 같은 θ 의 18점이 모두 나눠 갖는다.

    ``block_theta=False`` 면 72 조합 전체를 섞는다 (θ 가 바뀔 때마다 배치). 같은 시드면 같은 순서다.
    """
    rng = random.Random(seed)
    if block_theta:
        combos = []
        for r in reps:
            thetas = list(thetas_deg)
            rng.shuffle(thetas)
            for t in thetas:
                block = [(g, t, r) for g in gaps_mm]
                rng.shuffle(block)
                combos += block
    else:
        combos = [(g, t, r) for t in thetas_deg for g in gaps_mm for r in reps]
        rng.shuffle(combos)
    rows = []
    placement = 0
    for k, (g, t, r) in enumerate(combos):
        prev = combos[k - 1] if k else None
        if block_theta:
            new = prev is None or (prev[1], prev[2]) != (t, r)
        else:
            new = prev is None or prev[1] != t
        placement += new
        rows.append(
            PlanRow(
                order=k + 1,
                g_mm=float(g),
                theta_deg=float(t),
                rep=int(r),
                filename=plan_filename(g, t, r),
                predicted_band_mm=round(g * math.tan(math.radians(t)), 4),
                placement=placement,
            )
        )
    return rows

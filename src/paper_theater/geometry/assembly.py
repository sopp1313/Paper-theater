"""시트 하단 탭 · 바닥판 슬롯 · 조립 정합 검사 (J5-2).

담당: 정아람 · 작업 항목: J5-2. 입력은 J5-1 (``geometry/drawing.py``) 의 시트 도형과 3.3 배치
(``geometry/place.py``) 의 시트별 z 다.

조립 모양
---------
시트는 바닥판에 수직으로 선다. 시트 아래 가장자리 (프레임 띠) 에 탭을 달고, 바닥판에는 시트마다
그 z 위치에 슬롯을 뚫어 탭을 끼운다. 시트 0 이 맨 앞 (관람자 쪽, z = 0) 이다.

    슬롯 폭 (z 방향) = 종이 두께 + 슬롯 여유     (CFG.assembly.sheet_thickness_mm + CFG.placement.slot_clearance_mm)
    슬롯 길이 (x 방향) = 탭 폭 + 슬롯 여유

좌표
----
- **시트** (x-y 정면): J5-1 과 같다. 원점 = 사진 왼쪽 위, y 아래, mm. 탭은 사진 아래 (y > H) 로 나온다.
  측면 지지 탭은 좌우 (x < 0, x > W) 로 나온다. 사진 영역의 좌표가 그대로라 인쇄용 PNG 정렬이 유지된다.
- **바닥판** (x-z 평면도): 판 위 좌표 (X, Y) = (x + 여백, z + 앞 여백). x 는 시트와 같은 축이라 탭
  위치가 그대로 슬롯 위치다. Y 가 클수록 뒤쪽이다. 앞 여백 = 여백 + 슬롯 폭 / 2 (맨 앞 슬롯 앞에
  여백만큼 재료가 남는다).
- **옆벽** (z-y 측면, 측면 지지 탭을 달 때만): 판 위 좌표 (X, Y) = (z + 앞 여백, y). y 는 시트와
  같은 축이다. 왼쪽 · 오른쪽 벽은 같은 도면을 한 장씩 쓴다.

표식
----
시트 번호를 절단선이 아닌 별도 층 (``<g id="mark">``, 파란 글자) 에 적는다. 시트에는 첫 탭 위,
바닥판에는 슬롯 줄 왼쪽 여백에 같은 번호를 적어 조립 순서를 맞춘다. 번호는 파일 이름
(``sheet_NN``) 과 같고 0 이 맨 앞이다.

커프 오프셋
-----------
합친 뒤 도형 전체에 ``buffer(kerf)`` 를 한 번 건다. 바깥 윤곽은 커지고 슬롯 구멍은 작아진다 —
칼이 깎아 내는 만큼 미리 보정하는 것이다. 정합 검사는 오프셋 **전** 도형으로 한다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise

from paper_theater.config import CFG
from paper_theater.geometry.drawing import SheetDrawings
from paper_theater.geometry.vectorize import svg_path_data

__all__ = [
    "Assembly",
    "AssemblyCheck",
    "AssemblyParams",
    "Plate",
    "TabbedSheet",
    "base_plate",
    "bottom_tabs",
    "build_assembly",
    "check_assembly",
    "needs_side_tabs",
    "side_tabs",
    "side_wall",
    "tab_centers",
]

MARK_FONT_MM = 2.5
"""표식 글자 크기 [mm]. 표시용이고 절단 형상과는 무관하다."""


@dataclass(frozen=True)
class AssemblyParams:
    """조립 치수 [mm]. :meth:`from_config` 가 config 값을 채운다."""

    thickness_mm: float
    clearance_mm: float
    tab_width_mm: float
    tab_height_mm: float
    tab_count: int
    margin_mm: float
    side_tab_ratio: float | None
    frame_mm: float
    """프레임 띠 폭. 탭을 이만큼의 절반 깊이로 프레임에 겹쳐 붙인다."""
    w_min_mm: float
    z_tol_mm: float
    kerf_mm: float

    @classmethod
    def from_config(cls, **override) -> AssemblyParams:
        a = CFG.assembly
        values = {
            "thickness_mm": a.sheet_thickness_mm,
            "clearance_mm": CFG.placement.slot_clearance_mm,
            "tab_width_mm": a.tab_width_mm,
            "tab_height_mm": a.tab_height_mm,
            "tab_count": a.tab_count,
            "margin_mm": a.base_margin_mm,
            "side_tab_ratio": a.side_tab_ratio,
            "frame_mm": CFG.output.w_f_mm,
            "w_min_mm": CFG.optimization.min_sheet_width_mm,
            "z_tol_mm": a.z_tol_mm,
            "kerf_mm": CFG.placement.kerf_offset_mm,
        }
        unknown = set(override) - set(values)
        if unknown:
            raise TypeError(f"모르는 인자: {sorted(unknown)}")
        values.update({k: v for k, v in override.items() if v is not None})
        p = cls(**values)
        if p.tab_count < 1:
            raise ValueError(f"tab_count 는 1 이상이어야 한다: {p.tab_count}")
        for name in ("thickness_mm", "tab_width_mm", "tab_height_mm", "margin_mm"):
            if not getattr(p, name) > 0:
                raise ValueError(f"{name} 는 0 보다 커야 한다: {getattr(p, name)}")
        if p.clearance_mm < 0:
            raise ValueError(f"clearance_mm 는 0 이상이어야 한다: {p.clearance_mm}")
        return p

    @property
    def slot_width_mm(self) -> float:
        """z 방향. 종이 두께 + 여유."""
        return self.thickness_mm + self.clearance_mm

    @property
    def slot_length_mm(self) -> float:
        """x 방향 (옆벽은 y 방향). 탭 폭 + 여유."""
        return self.tab_width_mm + self.clearance_mm

    @property
    def front_mm(self) -> float:
        """바닥판 · 옆벽에서 z = 0 이 놓이는 자리. 여백 + 슬롯 폭 / 2."""
        return self.margin_mm + self.slot_width_mm / 2


# ---------------------------------------------------------------------------
# 탭
# ---------------------------------------------------------------------------


def _rect(x0: float, y0: float, x1: float, y1: float):
    import shapely

    return shapely.box(x0, y0, x1, y1)


def tab_centers(width_mm: float, count: int) -> tuple[float, ...]:
    """폭 ``width_mm`` 를 ``count`` 등분한 칸의 가운데 x."""
    return tuple(width_mm * (2 * i + 1) / (2 * count) for i in range(count))


def bottom_tabs(width_mm: float, height_mm: float, p: AssemblyParams) -> list:
    """시트 아래 가장자리 탭 (shapely Polygon, mm). 프레임에 ``frame_mm / 2`` 만큼 겹쳐 붙는다."""
    half = p.tab_width_mm / 2
    top = height_mm - p.frame_mm / 2
    return [
        _rect(cx - half, top, cx + half, height_mm + p.tab_height_mm)
        for cx in tab_centers(width_mm, p.tab_count)
    ]


def needs_side_tabs(height_mm: float, p: AssemblyParams) -> bool:
    """시트 높이 / 하단 탭 폭 합 이 ``side_tab_ratio`` 를 넘으면 True. 임계가 None 이면 False."""
    if p.side_tab_ratio is None:
        return False
    return height_mm / (p.tab_count * p.tab_width_mm) > p.side_tab_ratio


def side_tabs(width_mm: float, height_mm: float, p: AssemblyParams) -> list:
    """좌우 측면 지지 탭 두 개 (높이 가운데). 프레임에 ``frame_mm / 2`` 만큼 겹쳐 붙는다."""
    y0, y1 = height_mm / 2 - p.tab_width_mm / 2, height_mm / 2 + p.tab_width_mm / 2
    inset = p.frame_mm / 2
    return [
        _rect(-p.tab_height_mm, y0, inset, y1),
        _rect(width_mm - inset, y0, width_mm + p.tab_height_mm, y1),
    ]


# ---------------------------------------------------------------------------
# 판 (바닥판 · 옆벽)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Plate:
    """슬롯을 뚫은 판. 좌표는 판 위 (X, Y) [mm], 왼쪽 위가 (0, 0)."""

    name: str
    geometry: object
    """슬롯을 뚫은 판 (커프 오프셋 전, shapely)."""
    width_mm: float
    height_mm: float
    slots: dict[int, tuple[object, ...]]
    """시트 번호 → 그 시트의 슬롯들 (shapely Polygon)."""
    slot_axis: str
    """판 위에서 z 방향인 축. 바닥판은 'Y', 옆벽은 'X'."""


def base_plate(z_mm: Mapping[int, float], width_mm: float, p: AssemblyParams) -> Plate:
    """바닥판. 시트 k 의 슬롯은 Y = z_k + front, X = 탭 중심 + 여백."""
    import shapely

    depth = max(z_mm.values()) + p.slot_width_mm + 2 * p.margin_mm
    width = width_mm + 2 * p.margin_mm
    hw, hl = p.slot_width_mm / 2, p.slot_length_mm / 2
    slots = {
        k: tuple(
            _rect(
                cx + p.margin_mm - hl,
                z + p.front_mm - hw,
                cx + p.margin_mm + hl,
                z + p.front_mm + hw,
            )
            for cx in tab_centers(width_mm, p.tab_count)
        )
        for k, z in sorted(z_mm.items())
    }
    holes = shapely.union_all([s for ss in slots.values() for s in ss])
    geom = _rect(0, 0, width, depth).difference(holes)
    return Plate("base", geom, width, depth, slots, "Y")


def side_wall(z_mm: Mapping[int, float], height_mm: float, p: AssemblyParams) -> Plate:
    """옆벽 (측면 지지 탭용). 시트 k 의 슬롯은 X = z_k + front, Y = 높이 가운데."""
    import shapely

    depth = max(z_mm.values()) + p.slot_width_mm + 2 * p.margin_mm
    hw, hl = p.slot_width_mm / 2, p.slot_length_mm / 2
    cy = height_mm / 2
    slots = {
        k: (_rect(z + p.front_mm - hw, cy - hl, z + p.front_mm + hw, cy + hl),)
        for k, z in sorted(z_mm.items())
    }
    holes = shapely.union_all([s for ss in slots.values() for s in ss])
    geom = _rect(0, 0, depth, height_mm).difference(holes)
    return Plate("side_wall", geom, depth, height_mm, slots, "X")


# ---------------------------------------------------------------------------
# 정합 검사
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssemblyCheck:
    """정합 검사 결과. 값은 모두 도형에서 다시 잰 것이다 (설정값을 그대로 옮긴 것이 아니다)."""

    n_slots: int
    expected_slots: int
    slot_width_err_mm: float
    """잰 슬롯 폭 − (종이 두께 + 여유) 의 절댓값 최대."""
    slot_length_err_mm: float
    """잰 슬롯 길이 − (잰 탭 폭 + 여유) 의 절댓값 최대."""
    slot_x_err_mm: float
    """슬롯 중심 x − 탭 중심 x 의 절댓값 최대."""
    z_err_mm: float
    """슬롯 중심 z − 배치 z 의 절댓값 최대."""
    min_web_mm: float
    """슬롯 사이 · 슬롯과 판 가장자리 사이에 남는 재료 폭의 최솟값 (z 방향)."""
    parts_before: dict[int, int]
    parts_after: dict[int, int]
    """시트별 도형 조각 수 (탭 합치기 전 · 후)."""
    tabs_attached: bool
    """모든 탭이 시트 재료와 넓이를 가지고 겹친다."""
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


def _measure_slots(plate: Plate):
    """판의 슬롯마다 (시트, z 방향 폭, 길이, z 축 중심, 다른 축 중심). 판 좌표."""
    out = []
    for k, ss in plate.slots.items():
        for s in ss:
            x0, y0, x1, y1 = s.bounds
            if plate.slot_axis == "Y":  # 바닥판: z 는 Y, 길이는 X
                out.append((k, y1 - y0, x1 - x0, (y0 + y1) / 2, (x0 + x1) / 2))
            else:  # 옆벽: z 는 X, 길이는 Y
                out.append((k, x1 - x0, y1 - y0, (x0 + x1) / 2, (y0 + y1) / 2))
    return out


def check_assembly(
    sheets: Sequence[TabbedSheet],
    base: Plate,
    z_mm: Mapping[int, float],
    p: AssemblyParams,
    side: Plate | None = None,
) -> AssemblyCheck:
    """탭 · 슬롯 정합과 바닥판 재료 폭을 도형에서 다시 재서 확인한다."""
    import shapely

    problems: list[str] = []
    if set(z_mm) != {s.sheet for s in sheets}:
        problems.append(
            f"z 의 시트 {sorted(z_mm)} ≠ 도면의 시트 {sorted(s.sheet for s in sheets)}"
        )

    measured = _measure_slots(base)
    expected = len(z_mm) * p.tab_count
    if len(measured) != expected:
        problems.append(
            f"바닥판 슬롯 {len(measured)} 개 ≠ 시트 {len(z_mm)} × 탭 {p.tab_count}"
        )

    tab_w = [t.bounds[2] - t.bounds[0] for s in sheets for t in s.bottom_tabs]
    tab_cx = sorted(
        {
            round((t.bounds[0] + t.bounds[2]) / 2, 9)
            for s in sheets
            for t in s.bottom_tabs
        }
    )
    width_err = max(
        (abs(w - p.slot_width_mm) for _, w, _, _, _ in measured), default=0.0
    )
    length_err = max(
        (
            abs(length - (tw + p.clearance_mm))
            for _, _, length, _, _ in measured
            for tw in tab_w
        ),
        default=0.0,
    )
    x_err = max(
        (
            min(abs(cx - p.margin_mm - t) for t in tab_cx)
            for _, _, _, _, cx in measured
            if tab_cx
        ),
        default=0.0,
    )
    z_err = max(
        (abs(cz - p.front_mm - z_mm[k]) for k, _, _, cz, _ in measured), default=0.0
    )

    tol = p.z_tol_mm
    if width_err > tol:
        problems.append(f"슬롯 폭 오차 {width_err:.4f} mm > {tol} mm")
    if length_err > tol:
        problems.append(f"슬롯 길이 ≠ 탭 폭 + 여유 (오차 {length_err:.4f} mm)")
    if x_err > tol:
        problems.append(f"슬롯 x 와 탭 x 가 어긋난다 ({x_err:.4f} mm)")
    if z_err > tol:
        problems.append(f"슬롯 z 오차 {z_err:.4f} mm > {tol} mm")

    # z 방향 재료 폭: 판 앞 끝 · 슬롯들 · 판 뒤 끝 사이
    zs = sorted(z_mm.values())
    edges = [0.0] + [z + p.front_mm for z in zs] + [base.height_mm]
    webs = [
        edges[1] - p.slot_width_mm / 2 - edges[0],
        edges[-1] - edges[-2] - p.slot_width_mm / 2,
    ]
    webs += [b - a - p.slot_width_mm for a, b in pairwise(edges[1:-1])]
    min_web = min(webs)
    if min_web < p.w_min_mm:
        problems.append(f"슬롯 사이 재료 {min_web:.3f} mm < w_min {p.w_min_mm} mm")

    before = {s.sheet: len(shapely.get_parts(s.base_geometry)) for s in sheets}
    after = {s.sheet: len(shapely.get_parts(s.geometry)) for s in sheets}
    for k, n in before.items():
        if after[k] > n:
            problems.append(f"시트 {k}: 탭을 붙인 뒤 조각이 {n} → {after[k]} 로 늘었다")
    attached = all(
        t.intersection(s.base_geometry).area > 0
        for s in sheets
        for t in (*s.bottom_tabs, *s.side_tabs)
    )
    if not attached:
        problems.append("시트 재료와 겹치지 않는 탭이 있다")

    if side is not None:
        side_z = max(
            abs(cz - p.front_mm - z_mm[k]) for k, _, _, cz, _ in _measure_slots(side)
        )
        z_err = max(z_err, side_z)
        if side_z > tol:
            problems.append(f"옆벽 슬롯 z 오차 {side_z:.4f} mm > {tol} mm")

    return AssemblyCheck(
        n_slots=len(measured),
        expected_slots=expected,
        slot_width_err_mm=width_err,
        slot_length_err_mm=length_err,
        slot_x_err_mm=x_err,
        z_err_mm=z_err,
        min_web_mm=min_web,
        parts_before=before,
        parts_after=after,
        tabs_attached=attached,
        problems=tuple(problems),
    )


# ---------------------------------------------------------------------------
# SVG
# ---------------------------------------------------------------------------


def _svg(geom, bounds, title: str, marks: Sequence[tuple[float, float, str]]) -> str:
    """절단선 (``id="cut"``) 과 표식 층 (``id="mark"``). ``bounds`` = (x0, y0, x1, y1) mm."""
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    text = "".join(
        f'<text x="{x:.3f}" y="{y:.3f}" font-size="{MARK_FONT_MM:g}" '
        f'text-anchor="middle" dominant-baseline="central">{s}</text>'
        for x, y, s in marks
    )
    title_el = f"<title>{title}</title>" if title else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w:.3f}mm" height="{h:.3f}mm" '
        f'viewBox="{x0:.3f} {y0:.3f} {w:.3f} {h:.3f}">'
        f"{title_el}"
        f'<path id="cut" d="{svg_path_data(geom)}" fill="none" stroke="#000000" '
        f'stroke-width="0.1" fill-rule="evenodd"/>'
        f'<g id="mark" fill="#0000ff" font-family="sans-serif">{text}</g>'
        "</svg>\n"
    )


def _kerf(geom, p: AssemblyParams):
    return geom.buffer(p.kerf_mm, join_style="mitre") if p.kerf_mm else geom


# ---------------------------------------------------------------------------
# 묶음
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class TabbedSheet:
    sheet: int
    base_geometry: object
    """J5-1 시트 도형 [mm], 커프 오프셋 전."""
    bottom_tabs: tuple[object, ...]
    side_tabs: tuple[object, ...]
    geometry: object
    """탭을 합친 도형 [mm], 커프 오프셋 전."""
    svg: str


@dataclass(frozen=True)
class Assembly:
    params: AssemblyParams
    z_mm: dict[int, float]
    sheets: tuple[TabbedSheet, ...]
    base: Plate
    base_svg: str
    side_wall: Plate | None
    side_wall_svg: str | None
    check: AssemblyCheck


def build_assembly(
    drawings: SheetDrawings,
    z_mm: Mapping[int, float],
    *,
    title: str = "",
    **params,
) -> Assembly:
    """J5-1 시트 도면에 탭을 달고 바닥판 (필요하면 옆벽) 을 만든 뒤 정합을 검사한다.

    입력
        drawings: ``build_sheet_drawings`` 의 결과.
        z_mm: 시트 번호 → z [mm] (``place.place`` 의 결과). 도면의 시트와 키가 같아야 한다.
        params: :class:`AssemblyParams` 필드를 덮어쓴다 (안 주면 config 값).

    검사에 실패해도 도면은 만든다. 판정은 ``Assembly.check`` 를 본다.
    """
    from shapely import affinity, union_all

    p = AssemblyParams.from_config(**params)
    z_mm = {int(k): float(v) for k, v in z_mm.items()}
    W, H = drawings.width_mm, drawings.height_mm
    s = drawings.mm_per_px
    use_side = needs_side_tabs(H, p)

    first_tab = tab_centers(W, p.tab_count)[0]
    sheets = []
    for d in drawings.sheets:
        base_geom = affinity.scale(d.geometry_px, s, s, origin=(0, 0))
        bt = tuple(bottom_tabs(W, H, p))
        st = tuple(side_tabs(W, H, p)) if use_side else ()
        geom = union_all([base_geom, *bt, *st])
        x0 = -p.tab_height_mm if use_side else 0.0
        x1 = W + p.tab_height_mm if use_side else W
        svg = _svg(
            _kerf(geom, p),
            (x0, 0.0, x1, H + p.tab_height_mm),
            f"{title} sheet {d.sheet}".strip(),
            [(first_tab, H + p.tab_height_mm / 2, str(d.sheet))],
        )
        sheets.append(TabbedSheet(d.sheet, base_geom, bt, st, geom, svg))

    base = base_plate(z_mm, W, p)
    base_marks = [(p.margin_mm / 2, z + p.front_mm, str(k)) for k, z in z_mm.items()]
    base_svg = _svg(
        _kerf(base.geometry, p),
        (0, 0, base.width_mm, base.height_mm),
        f"{title} base".strip(),
        base_marks,
    )
    side = side_svg = None
    if use_side:
        side = side_wall(z_mm, H, p)
        side_marks = [(z + p.front_mm, p.margin_mm, str(k)) for k, z in z_mm.items()]
        side_svg = _svg(
            _kerf(side.geometry, p),
            (0, 0, side.width_mm, side.height_mm),
            f"{title} side wall".strip(),
            side_marks,
        )
    check = check_assembly(sheets, base, z_mm, p, side)
    return Assembly(p, z_mm, tuple(sheets), base, base_svg, side, side_svg, check)

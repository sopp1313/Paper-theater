"""시트 하단 · 상단 탭 · 바닥판 · 위판 슬롯 · 조립 정합 검사 (J5-2).

담당: 정아람 · 작업 항목: J5-2. 입력은 J5-1 (``geometry/drawing.py``) 의 시트 도형과 3.3 배치
(``geometry/place.py``) 의 시트별 z 다.

조립 모양
---------
시트는 바닥판에 수직으로 선다. 시트 아래 가장자리 (프레임 띠) 에 탭을 달고, 바닥판에는 시트마다
그 z 위치에 슬롯을 뚫어 탭을 끼운다. 시트 0 이 맨 앞 (관람자 쪽, z = 0) 이다.

    슬롯 폭 (z 방향) = 종이 두께 + 슬롯 여유     (CFG.assembly.sheet_thickness_mm + CFG.placement.slot_clearance_mm)
    슬롯 길이 (x 방향) = 탭 폭 + 슬롯 여유

위판 (``CFG.assembly.top_tabs``, 기본 켬)
------------------------------------------
페이퍼 시어터처럼 시트를 위아래 두 판 사이에 끼운다. 시트 위 가장자리에 하단 탭과 **같은 x** 로
상단 탭 (y < 0 으로 나온다) 을 달고, 위판에 그 탭이 들어갈 슬롯을 뚫는다. 탭 x 와 시트 z 가 바닥판과
같으므로 위판은 바닥판과 같은 도형이다 (위에서 내려다본 좌표 그대로). 옆벽이 있으면 옆벽 위
가장자리에도 하단 탭과 같은 자리에 탭을 달아 위판의 옆벽 슬롯에 끼운다.

좌표
----
- **시트** (x-y 정면): J5-1 과 같다. 원점 = 사진 왼쪽 위, y 아래, mm. 탭은 사진 아래 (y > H) 로,
  상단 탭은 사진 위 (y < 0) 로 나온다.
  측면 지지 탭은 좌우 (x < 0, x > W) 로 나온다. 사진 영역의 좌표가 그대로라 인쇄용 PNG 정렬이 유지된다.
- **바닥판** (x-z 평면도): 판 위 좌표 (X, Y) = (x + 여백, z + 앞 여백). x 는 시트와 같은 축이라 탭
  위치가 그대로 슬롯 위치다. Y 가 클수록 뒤쪽이다. 앞 여백 = 여백 + 슬롯 폭 / 2 (맨 앞 슬롯 앞에
  여백만큼 재료가 남는다).
- **옆벽** (z-y 측면, 측면 지지 탭을 달 때만): 판 위 좌표 (X, Y) = (z + 앞 여백, y). y 는 시트와
  같은 축이다. 왼쪽 · 오른쪽 벽은 같은 도면을 한 장씩 쓴다 (한 장은 뒤집어 쓴다).

옆벽 고정 (끼움)
----------------
옆벽도 풀 없이 끼운다. 옆벽 아래 가장자리 (Y > H) 에 하단 탭을 달고, 바닥판에 그 탭이 들어갈
슬롯을 z 방향으로 길게 뚫는다. 옆벽 면은 시트 측면 탭이 시트 밖으로 나온 길이의 가운데,
x = −탭 높이 / 2 와 x = W + 탭 높이 / 2 에 선다. 옆벽 X 축과 바닥판 Y 축은 둘 다 z + 앞 여백이라
옆벽 탭 X 위치가 그대로 바닥판 슬롯 Y 위치다. 옆벽이 있으면 바닥판 좌우 여백을
탭 높이 / 2 + 슬롯 폭 / 2 만큼 늘려 옆벽 슬롯 바깥에도 여백만큼 재료를 남긴다.

표식
----
시트 번호를 절단선이 아닌 별도 층 (``<g id="mark">``, 파란 글자) 에 적는다. 시트에는 첫 탭 위,
바닥판에는 슬롯 줄 왼쪽 여백에 같은 번호를 적어 조립 순서를 맞춘다. 번호는 파일 이름
(``sheet_NN``) 과 같고 0 이 맨 앞이다.

커프 오프셋
-----------
합친 뒤 도형 전체에 ``buffer(kerf)`` 를 한 번 건다. 바깥 윤곽은 커지고 슬롯 구멍은 작아진다 —
칼이 깎아 내는 만큼 미리 보정하는 것이다. 정합 검사는 오프셋 **전** 도형으로 한다.

정합 검사
---------
``check_assembly`` 는 판을 만들 때 쓴 슬롯 목록 (``Plate.slots``) 을 보지 않는다. 판 도형
(``Plate.geometry``) 의 구멍을 직접 꺼내 재고, 기대 슬롯은 시트 · 옆벽의 **탭 도형** 과 배치 z
에서 따로 구해 둘을 맞춘다. 그래서 ``difference`` 가 구멍을 못 뚫거나, 슬롯이 판 밖으로 나가
홈이 되거나, 슬롯끼리 겹쳐 합쳐지면 개수 · 위치 · 크기 검사에 걸린다.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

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
    "top_plate",
    "top_tabs",
    "wall_tabs",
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
    top_tabs: bool
    """시트 (옆벽) 위 가장자리에도 탭을 달고 위판을 만든다."""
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
            "top_tabs": a.top_tabs,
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

    @property
    def wall_offset_mm(self) -> float:
        """시트 옆 가장자리에서 옆벽 면까지 [mm]. 측면 탭이 밖으로 나온 길이의 가운데."""
        return self.tab_height_mm / 2

    def base_origin_mm(self, walls: bool) -> float:
        """바닥판 X 에서 x = 0 이 놓이는 자리. 옆벽이 있으면 옆벽 슬롯 바깥에도 여백을 남긴다."""
        if not walls:
            return self.margin_mm
        return self.margin_mm + self.wall_offset_mm + self.slot_width_mm / 2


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


def top_tabs(width_mm: float, p: AssemblyParams) -> list:
    """시트 위 가장자리 탭. :func:`bottom_tabs` 와 같은 x 에서 y < 0 으로 나온다."""
    half = p.tab_width_mm / 2
    return [
        _rect(cx - half, -p.tab_height_mm, cx + half, p.frame_mm / 2)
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
    """슬롯을 뚫은 판 (커프 오프셋 전, shapely). 옆벽은 하단 탭까지 합친 것."""
    width_mm: float
    height_mm: float
    slots: dict[int, tuple[object, ...]]
    """시트 번호 → 그 시트의 슬롯들 (shapely Polygon). 만들 때 쓴 설계값이다 — 정합 검사는
    이것을 보지 않고 ``geometry`` 의 구멍을 잰다."""
    slot_axis: str
    """판 위에서 z 방향인 축. 바닥판은 'Y', 옆벽은 'X'."""
    origin_mm: float = 0.0
    """z 가 아닌 축에서 시트 좌표 0 이 놓이는 자리. 바닥판은 X = x + origin, 옆벽은 0 (Y = y)."""
    wall_slots: tuple[object, ...] = ()
    """바닥판: 옆벽 하단 탭이 들어갈 슬롯 (설계값). 옆벽 · 옆벽 없는 바닥판은 비어 있다."""
    tabs: tuple[object, ...] = ()
    """옆벽: 바닥판에 끼우는 하단 탭 (판 좌표). 바닥판은 비어 있다."""
    top_tabs: tuple[object, ...] = ()
    """옆벽: 위판에 끼우는 상단 탭 (판 좌표, Y < 0). 하단 탭과 같은 X 다. 위판이 없으면 비어 있다."""


def _plate_depth(z_mm: Mapping[int, float], p: AssemblyParams) -> float:
    return max(z_mm.values()) + p.slot_width_mm + 2 * p.margin_mm


def wall_tabs(
    depth_mm: float, height_mm: float, p: AssemblyParams, top: bool = False
) -> list:
    """옆벽 하단 탭 (판 좌표). 판 깊이가 짧으면 수와 폭을 줄여 탭끼리 · 판 끝과 겹치지 않게 한다.

    수 = min(tab_count, ⌊깊이 / (2 · 탭 폭)⌋) (최소 1), 폭 = min(탭 폭, 깊이 / (2 · 수)).
    ``top`` 이면 같은 X 의 상단 탭 (Y < 0) 을 돌려준다.
    """
    n = max(1, min(p.tab_count, int(depth_mm // (2 * p.tab_width_mm))))
    half = min(p.tab_width_mm, depth_mm / (2 * n)) / 2
    y0, y1 = (
        (-p.tab_height_mm, 0.0) if top else (height_mm, height_mm + p.tab_height_mm)
    )
    return [_rect(cx - half, y0, cx + half, y1) for cx in tab_centers(depth_mm, n)]


def base_plate(
    z_mm: Mapping[int, float],
    width_mm: float,
    p: AssemblyParams,
    wall: Plate | None = None,
) -> Plate:
    """바닥판. 시트 k 의 슬롯은 Y = z_k + front, X = 탭 중심 + origin.

    ``wall`` (옆벽) 을 주면 그 하단 탭이 들어갈 슬롯을 x = −벽 거리, W + 벽 거리 에 z 방향으로 뚫는다.
    """
    import shapely

    origin = p.base_origin_mm(wall is not None)
    depth = _plate_depth(z_mm, p)
    width = width_mm + 2 * origin
    hw, hl = p.slot_width_mm / 2, p.slot_length_mm / 2
    slots = {
        k: tuple(
            _rect(
                cx + origin - hl,
                z + p.front_mm - hw,
                cx + origin + hl,
                z + p.front_mm + hw,
            )
            for cx in tab_centers(width_mm, p.tab_count)
        )
        for k, z in sorted(z_mm.items())
    }
    wall_slots: tuple = ()
    if wall is not None:
        xs = (origin - p.wall_offset_mm, origin + width_mm + p.wall_offset_mm)
        wall_slots = tuple(
            _rect(
                x - hw,
                t.bounds[0] - p.clearance_mm / 2,
                x + hw,
                t.bounds[2] + p.clearance_mm / 2,
            )
            for x in xs
            for t in wall.tabs
        )
    holes = shapely.union_all(
        [s for ss in slots.values() for s in ss] + list(wall_slots)
    )
    geom = _rect(0, 0, width, depth).difference(holes)
    return Plate("base", geom, width, depth, slots, "Y", origin, wall_slots)


def top_plate(base: Plate) -> Plate:
    """위판. 상단 탭은 하단 탭과 x 가 같고 시트 z 도 같아 바닥판과 같은 도형이다 (이름만 다르다).

    위에서 내려다본 좌표 (X = x + origin, Y = z + front) 그대로라 뒤집지 않고 얹으면 맞는다.
    """
    return replace(base, name="top")


def side_wall(z_mm: Mapping[int, float], height_mm: float, p: AssemblyParams) -> Plate:
    """옆벽 (측면 지지 탭용). 시트 k 의 슬롯은 X = z_k + front, Y = 높이 가운데.

    아래 가장자리 (Y > H) 에 바닥판에 끼우는 하단 탭을 단다 (:func:`wall_tabs`). ``p.top_tabs`` 면
    위 가장자리 (Y < 0) 에도 같은 X 로 위판에 끼우는 상단 탭을 단다.
    """
    import shapely

    depth = _plate_depth(z_mm, p)
    hw, hl = p.slot_width_mm / 2, p.slot_length_mm / 2
    cy = height_mm / 2
    slots = {
        k: (_rect(z + p.front_mm - hw, cy - hl, z + p.front_mm + hw, cy + hl),)
        for k, z in sorted(z_mm.items())
    }
    tabs = tuple(wall_tabs(depth, height_mm, p))
    tops = tuple(wall_tabs(depth, height_mm, p, top=True)) if p.top_tabs else ()
    holes = shapely.union_all([s for ss in slots.values() for s in ss])
    body = shapely.union_all([_rect(0, 0, depth, height_mm), *tabs, *tops])
    geom = body.difference(holes)
    return Plate("side_wall", geom, depth, height_mm, slots, "X", 0.0, (), tabs, tops)


# ---------------------------------------------------------------------------
# 정합 검사
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class AssemblyCheck:
    """정합 검사 결과. 값은 모두 판 도형의 구멍을 다시 잰 것이다 (``Plate.slots`` 를 보지 않는다).

    기대 슬롯은 시트 · 옆벽 탭 도형의 위치 · 폭과 배치 z 에서 구한다. 슬롯마다 두께 방향 (종이가
    들어가는 방향) 과 길이 방향 (탭 폭 방향) 이 있다. 시트 슬롯은 두께 방향이 z 다.
    """

    n_slots: int
    """판 도형에서 찾은 구멍 수 (바닥판 + 위판 + 옆벽 한 장)."""
    expected_slots: int
    slot_width_err_mm: float
    """잰 구멍의 두께 방향 크기 − (종이 두께 + 여유) 의 절댓값 최대."""
    slot_length_err_mm: float
    """잰 구멍의 길이 방향 크기 − (잰 탭 폭 + 여유) 의 절댓값 최대."""
    slot_x_err_mm: float
    """구멍 중심의 길이 방향 오차 최대 — 바닥판 시트 슬롯은 x, 옆벽 슬롯은 y, 바닥판 옆벽
    슬롯은 z. 바닥판 옆벽 슬롯의 두께 방향 (x, 옆벽 면 위치) 오차도 여기 넣는다."""
    z_err_mm: float
    """시트 슬롯 구멍 중심 z − 배치 z 의 절댓값 최대 (바닥판 · 옆벽)."""
    min_web_mm: float
    """구멍끼리 · 구멍과 판 바깥 윤곽 사이에 남은 재료 폭의 최솟값 (판 도형에서 잰 거리)."""
    parts_before: dict[int, int]
    parts_after: dict[int, int]
    """시트별 도형 조각 수 (탭 합치기 전 · 후)."""
    tabs_attached: bool
    """모든 탭이 시트 (옆벽 탭은 옆벽 판) 재료와 넓이를 가지고 겹친다."""
    problems: tuple[str, ...]

    @property
    def ok(self) -> bool:
        return not self.problems


@dataclass(frozen=True)
class _Slot:
    """판 좌표의 축 정렬 사각형 구멍. 중심 (cx, cy) · 크기 (sx, sy)."""

    cx: float
    cy: float
    sx: float
    sy: float
    across: str
    """두께 방향 축 ('X' 또는 'Y')."""
    label: str
    is_sheet: bool = True


def _holes(plate: Plate, problems: list[str]) -> list:
    """판 도형의 구멍 (shapely Polygon). 판이 한 조각이 아니거나 바깥 윤곽이 어긋나면 적는다."""
    import shapely

    g = plate.geometry
    parts = list(shapely.get_parts(g))
    if len(parts) != 1:
        problems.append(f"{plate.name}: 판이 한 조각이 아니다 ({len(parts)} 조각)")
    y0 = min([0.0, *(t.bounds[1] for t in plate.top_tabs)])
    y1 = max([plate.height_mm, *(t.bounds[3] for t in plate.tabs)])
    want = (0.0, y0, plate.width_mm, y1)
    if not all(abs(a - b) <= 1e-6 for a, b in zip(g.bounds, want, strict=True)):
        problems.append(f"{plate.name}: 바깥 윤곽 {g.bounds} ≠ {want}")
    return [shapely.Polygon(r) for part in parts for r in part.interiors]


def _measure(plate: Plate, expected: list[_Slot], problems: list[str]) -> dict:
    """판의 구멍을 기대 슬롯과 하나씩 (가장 가까운 구멍) 맞춰 오차와 재료 폭을 잰다."""
    import shapely

    holes = _holes(plate, problems)
    centers = [
        ((h.bounds[0] + h.bounds[2]) / 2, (h.bounds[1] + h.bounds[3]) / 2)
        for h in holes
    ]
    errs = {"width": 0.0, "length": 0.0, "offset": 0.0, "z": 0.0}
    claimed: set[int] = set()
    for e in expected:
        i = min(
            range(len(holes)),
            key=lambda j: (centers[j][0] - e.cx) ** 2 + (centers[j][1] - e.cy) ** 2,
            default=None,
        )
        if i is None or i in claimed:
            problems.append(f"{plate.name}: {e.label} 슬롯이 판에 없다")
            continue
        claimed.add(i)
        x0, y0, x1, y1 = holes[i].bounds
        if abs(holes[i].area - (x1 - x0) * (y1 - y0)) > 1e-9 * max(holes[i].area, 1.0):
            problems.append(f"{plate.name}: {e.label} 슬롯이 사각형이 아니다")
        dx, dy = centers[i][0] - e.cx, centers[i][1] - e.cy
        sx, sy = x1 - x0 - e.sx, y1 - y0 - e.sy
        d_across, d_along = (dx, dy) if e.across == "X" else (dy, dx)
        s_across, s_along = (sx, sy) if e.across == "X" else (sy, sx)
        errs["width"] = max(errs["width"], abs(s_across))
        errs["length"] = max(errs["length"], abs(s_along))
        errs["offset"] = max(errs["offset"], abs(d_along))
        key = "z" if e.is_sheet else "offset"
        errs[key] = max(errs[key], abs(d_across))
    if len(holes) > len(claimed):
        problems.append(
            f"{plate.name}: 탭과 맞지 않는 구멍 {len(holes) - len(claimed)} 개"
        )

    outline = max(shapely.get_parts(plate.geometry), key=lambda q: q.area).exterior
    webs = [h.distance(outline) for h in holes]
    webs += [a.distance(b) for i, a in enumerate(holes) for b in holes[i + 1 :]]
    errs["web"] = min(webs, default=float("inf"))
    errs["n"] = len(holes)
    return errs


def _span(g, axis: int) -> tuple[float, float]:
    b = g.bounds
    return b[axis], b[axis + 2]


def _plate_expected(
    placed: Sequence[TabbedSheet],
    plate: Plate,
    z_mm: Mapping[int, float],
    p: AssemblyParams,
    side: Plate | None,
    top: bool,
) -> list[_Slot]:
    """바닥판 (``top`` 이면 위판) 에 있어야 할 슬롯. 시트 · 옆벽의 하단 (상단) 탭 도형에서 구한다."""
    thick = p.slot_width_mm  # 종이 두께 + 여유
    which = "상단" if top else "하단"
    # 시트 탭 → (X = 탭 중심 x + origin, Y = z + front)
    expected = [
        _Slot(
            (t.bounds[0] + t.bounds[2]) / 2 + plate.origin_mm,
            z_mm[s.sheet] + p.front_mm,
            t.bounds[2] - t.bounds[0] + p.clearance_mm,
            thick,
            "Y",
            f"시트 {s.sheet} {which} 탭 {i}",
        )
        for s in placed
        for i, t in enumerate(s.top_tabs if top else s.bottom_tabs)
    ]
    # 옆벽 탭 → (X = 옆벽 면 x + origin, Y = 옆벽 탭 X). 옆벽 면은 시트 측면 탭이
    # 시트 밖으로 나온 길이의 가운데 (시트 도형에서 잰다).
    if side is not None and placed:
        s0 = placed[0]
        bx0, bx1 = _span(s0.base_geometry, 0)
        sx0 = min(t.bounds[0] for t in s0.side_tabs)
        sx1 = max(t.bounds[2] for t in s0.side_tabs)
        for name, x in (("왼쪽", (sx0 + bx0) / 2), ("오른쪽", (sx1 + bx1) / 2)):
            expected += [
                _Slot(
                    x + plate.origin_mm,
                    (t.bounds[0] + t.bounds[2]) / 2,
                    thick,
                    t.bounds[2] - t.bounds[0] + p.clearance_mm,
                    "X",
                    f"{name} 옆벽 {which} 탭 {i}",
                    is_sheet=False,
                )
                for i, t in enumerate(side.top_tabs if top else side.tabs)
            ]
    return expected


def check_assembly(
    sheets: Sequence[TabbedSheet],
    base: Plate,
    z_mm: Mapping[int, float],
    p: AssemblyParams,
    side: Plate | None = None,
    top: Plate | None = None,
) -> AssemblyCheck:
    """판 도형의 구멍을 재서 시트 · 옆벽 탭과 배치 z 에 맞는지, 재료가 남는지 확인한다.

    ``top`` (위판) 을 주면 시트 · 옆벽의 상단 탭과도 맞춘다.
    """
    import shapely

    problems: list[str] = []
    if set(z_mm) != {s.sheet for s in sheets}:
        problems.append(
            f"z 의 시트 {sorted(z_mm)} ≠ 도면의 시트 {sorted(s.sheet for s in sheets)}"
        )
    placed = [s for s in sheets if s.sheet in z_mm]
    thick = p.slot_width_mm  # 종이 두께 + 여유

    expected = _plate_expected(placed, base, z_mm, p, side, top=False)
    n_expected = len(expected)
    errs = [_measure(base, expected, problems)]

    if top is not None:
        top_expected = _plate_expected(placed, top, z_mm, p, side, top=True)
        if not top_expected:
            problems.append("위판이 있는데 상단 탭이 없다")
        n_expected += len(top_expected)
        errs.append(_measure(top, top_expected, problems))

    if side is not None:
        # 옆벽: 시트 왼쪽 측면 탭 → (X = z + front, Y = 탭 중심 y)
        side_expected = [
            _Slot(
                z_mm[s.sheet] + p.front_mm,
                (t.bounds[1] + t.bounds[3]) / 2,
                thick,
                t.bounds[3] - t.bounds[1] + p.clearance_mm,
                "X",
                f"시트 {s.sheet} 측면 탭",
            )
            for s in placed
            for t in s.side_tabs[:1]
        ]
        n_expected += len(side_expected)
        errs.append(_measure(side, side_expected, problems))

    width_err = max(e["width"] for e in errs)
    length_err = max(e["length"] for e in errs)
    x_err = max(e["offset"] for e in errs)
    z_err = max(e["z"] for e in errs)
    min_web = min(e["web"] for e in errs)
    n_slots = sum(e["n"] for e in errs)

    tol = p.z_tol_mm
    if n_slots != n_expected:
        problems.append(f"판의 슬롯 {n_slots} 개 ≠ 탭 {n_expected} 개")
    if width_err > tol:
        problems.append(
            f"슬롯 폭 ≠ 종이 두께 + 여유 (오차 {width_err:.4f} mm > {tol} mm)"
        )
    if length_err > tol:
        problems.append(f"슬롯 길이 ≠ 탭 폭 + 여유 (오차 {length_err:.4f} mm)")
    if x_err > tol:
        problems.append(f"슬롯 위치가 탭과 어긋난다 ({x_err:.4f} mm)")
    if z_err > tol:
        problems.append(f"슬롯 z 오차 {z_err:.4f} mm > {tol} mm")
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
        for t in (*s.bottom_tabs, *s.top_tabs, *s.side_tabs)
    )
    # 옆벽 탭은 판에서 깎이지 않았는지 (한 조각인지는 _holes 가 본다)
    if side is not None:
        attached &= all(
            t.difference(side.geometry).area < 1e-9
            for t in (*side.tabs, *side.top_tabs)
        )
    if not attached:
        problems.append("재료와 붙어 있지 않은 탭이 있다")

    return AssemblyCheck(
        n_slots=n_slots,
        expected_slots=n_expected,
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
    top_tabs: tuple[object, ...] = ()
    """위판에 끼우는 상단 탭 (y < 0). ``top_tabs`` 를 끄면 비어 있다."""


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
    top: Plate | None = None
    """위판 (``top_tabs`` 를 끄면 None)."""
    top_svg: str | None = None


def build_assembly(
    drawings: SheetDrawings,
    z_mm: Mapping[int, float],
    *,
    title: str = "",
    **params,
) -> Assembly:
    """J5-1 시트 도면에 탭을 달고 바닥판 · 위판 (필요하면 옆벽과 그 고정 슬롯) 을 만든 뒤 정합을 검사한다.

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
    y_top = (
        -p.tab_height_mm if p.top_tabs else 0.0
    )  # 상단 탭이 있으면 viewBox 가 사진 위로 넓어진다
    sheets = []
    for d in drawings.sheets:
        base_geom = affinity.scale(d.geometry_px, s, s, origin=(0, 0))
        bt = tuple(bottom_tabs(W, H, p))
        tt = tuple(top_tabs(W, p)) if p.top_tabs else ()
        st = tuple(side_tabs(W, H, p)) if use_side else ()
        geom = union_all([base_geom, *bt, *tt, *st])
        x0 = -p.tab_height_mm if use_side else 0.0
        x1 = W + p.tab_height_mm if use_side else W
        svg = _svg(
            _kerf(geom, p),
            (x0, y_top, x1, H + p.tab_height_mm),
            f"{title} sheet {d.sheet}".strip(),
            [(first_tab, H + p.tab_height_mm / 2, str(d.sheet))],
        )
        sheets.append(TabbedSheet(d.sheet, base_geom, bt, st, geom, svg, tt))

    side = side_svg = None
    if use_side:
        side = side_wall(z_mm, H, p)
        side_marks = [(z + p.front_mm, p.margin_mm, str(k)) for k, z in z_mm.items()]
        side_svg = _svg(
            _kerf(side.geometry, p),
            (0, y_top, side.width_mm, side.height_mm + p.tab_height_mm),
            f"{title} side wall".strip(),
            side_marks,
        )
    base = base_plate(z_mm, W, p, side)
    base_marks = [(p.margin_mm / 2, z + p.front_mm, str(k)) for k, z in z_mm.items()]
    base_svg = _svg(
        _kerf(base.geometry, p),
        (0, 0, base.width_mm, base.height_mm),
        f"{title} base".strip(),
        base_marks,
    )
    top = top_svg = None
    if p.top_tabs:
        top = top_plate(base)
        top_svg = _svg(
            _kerf(top.geometry, p),
            (0, 0, top.width_mm, top.height_mm),
            f"{title} top".strip(),
            base_marks,
        )
    check = check_assembly(sheets, base, z_mm, p, side, top)
    return Assembly(
        p, z_mm, tuple(sheets), base, base_svg, side, side_svg, check, top, top_svg
    )

"""시트 배정 → 시트별 절단 SVG. 탭 · 슬롯은 없다 (J5-1).

담당: 정아람 · 작업 항목: J5-1. 탭 · 슬롯은 J5-2, SVG 제조 유효성은 J5-3.

절차 (사진 한 장)
-----------------
1. 라벨맵 전체를 사진 색 경계에 맞춘다 (``matting.matte_labels``). 시트마다 따로 매팅하지
   않는다 — 시트끼리 겹치거나 빈틈이 생긴다. 다듬은 라벨맵은 라벨맵 계약을 지키므로 시트
   마스크는 서로 겹치지 않고 사진을 빈틈없이 나눈다 (프레임 띠는 모든 시트에 들어간다).
2. 시트 k 마스크 = 시트 k 영역의 합집합 ∪ 프레임 띠. ``z_mm`` 을 주면 여기에 노출 띠와 지지대를
   더한다 (``pixel.print_sheet.band_masks`` · ``support_masks``) — 인쇄 그림과 같은 모양이어야 띠 · 지지대
   그림이 절단선에서 잘리지 않는다. 같은 (매팅한) 라벨맵 · 같은 폭으로 부른다.
3. potrace → 평탄화한 다각형 [px] (``vectorize.mask_to_geometry``).
4. 검증: 다각형을 화소 중심에서 다시 래스터화해 2 의 마스크와 IoU 를 잰다.
5. 커프 오프셋 → mm → SVG.

프레임 띠
---------
사진 **안쪽** 테두리 w_f 띠다 (바깥에 덧붙이지 않는다). 테두리 거리
``b(p) = min(r, c, H−1−r, W−1−c)`` 가 ``ceil(w_f_px)`` 보다 작은 화소이고, 연결 기준
``connectivity.anchored_on_frame_ring`` 이 재는 고리 바로 바깥까지다. 그래서 시트 외곽은 사진
직사각형 그대로 (W · s) × (H · s) mm 이다.

프레임에 이어지지 않은 조각은 고치지 않고 기록만 한다 (``floating``) — 고치는 것은 배정의 몫이고
제조 유효성 판정은 J5-3 의 몫이다. 이어졌는지는 예은의 연결 기준 (J1-12, ``graph/connectivity.py``)
그대로다: 영역끼리는 경계 길이가 w_min 이상, 프레임 쪽은 띠 안쪽 고리에 w_min 이상 연속으로
닿아야 이어진 것이다. 다만 SVG 는 매팅 후 모양으로 그려지므로 경계 길이와 고리 접촉을 **매팅 후
라벨맵에서 다시 잰다** (:func:`label_connectivity`). 화소가 1 px 만 닿아도 이어졌다고 보는 4-연결
조각 수와는 다르다.

좌표와 인쇄용 PNG 정렬
----------------------
SVG 원점 = 사진 왼쪽 위, x 오른쪽, y 아래, 단위 mm. 화소 (r, c) 는 x ∈ [c·s, (c+1)·s],
y ∈ [r·s, (r+1)·s] 를 덮는다. 작업 해상도의 인쇄용 PNG 를 :func:`print_dpi` (25.4 / s ≈ 175.7)
dpi 로 저장해 왼쪽 위를 맞추면 SVG 와 같은 크기로 겹친다.

커프 오프셋
-----------
``CFG.placement.kerf_offset_mm`` (기본 0) 만큼 도형을 바깥으로 넓힌다 (모서리는 각지게).
칼이 선 위를 지나며 깎아 내는 만큼 미리 키우는 것이다. 검증 (IoU) 은 오프셋 **전** 도형으로 한다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from paper_theater.config import CFG
from paper_theater.geometry.matting import MatteStatus, matte_labels
from paper_theater.geometry.vectorize import mask_to_geometry, rasterize, svg_path_data
from paper_theater.graph.adjacency import build_adjacency
from paper_theater.graph.connectivity import (
    Connectivity,
    anchored_on_frame_ring,
    find_unanchored,
)

__all__ = [
    "CUT_STROKE_MM",
    "SheetDrawing",
    "SheetDrawings",
    "build_sheet_drawings",
    "frame_band",
    "label_connectivity",
    "print_dpi",
    "sheet_masks",
    "sheet_svg",
]

CUT_STROKE_MM = 0.1
"""SVG 에서 절단선을 그리는 굵기 [mm]. 화면 · 인쇄 표시용이고 절단 형상과는 무관하다."""


def print_dpi(mm_per_px: float | None = None) -> float:
    """작업 해상도 PNG 를 SVG 와 같은 크기로 인쇄하는 dpi. 25.4 / s."""
    s = CFG.s_mm_per_px if mm_per_px is None else mm_per_px
    return 25.4 / s


def frame_band(shape: tuple[int, int], band_px: float | None = None) -> np.ndarray:
    """테두리 거리가 ``ceil(band_px)`` 보다 작은 화소 (H×W bool). 기본 ``CFG.w_f_px``."""
    band_px = CFG.w_f_px if band_px is None else band_px
    if not band_px >= 0:
        raise ValueError(f"band_px 는 0 이상이어야 한다: {band_px}")
    h, w = shape
    t = math.ceil(band_px)
    r = np.arange(h)[:, None]
    c = np.arange(w)[None, :]
    border = np.minimum(np.minimum(r, h - 1 - r), np.minimum(c, w - 1 - c))
    return border < t


def sheet_masks(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    *,
    frame_px: float | None = None,
) -> dict[int, np.ndarray]:
    """시트 번호 → 그 시트 영역의 합집합 ∪ 프레임 띠 (H×W bool). 시트 번호 오름차순.

    ``frame_px`` 기본은 ``CFG.w_f_px``. 0 이면 프레임 없이 영역만이다.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2 or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"labels 는 2 차원 정수 배열이어야 한다: shape={labels.shape}, dtype={labels.dtype}"
        )
    rids = np.unique(labels)
    missing = [int(r) for r in rids if int(r) not in sheet]
    if missing:
        raise ValueError(f"시트가 배정되지 않은 영역: {missing}")
    lut = np.full(int(rids.max()) + 1, -1, dtype=np.int64)
    for r in rids:
        lut[r] = sheet[int(r)]
    per_px = lut[labels]
    frame = frame_band(labels.shape, frame_px)
    return {int(k): (per_px == k) | frame for k in sorted(set(lut[rids].tolist()))}


def label_connectivity(
    labels: np.ndarray,
    *,
    min_contact_px: float | None = None,
    band_px: float | None = None,
) -> Connectivity:
    """라벨맵만으로 만든 연결성. 기준은 ``connectivity.frame_connectivity`` (J1-12) 와 같다.

    ``frame_connectivity`` 는 그래프에 저장된 경계 길이를 쓰는데, 매팅으로 경계가 움직이면 그 값이
    실제 모양과 달라진다. 그래서 경계 길이를 라벨맵에서 다시 잰다 (``adjacency.build_adjacency``,
    그래프의 ``boundary_len`` 과 같은 정의 — 4-이웃 경계 화소 쌍의 수).

    ``min_contact_px`` 기본은 ``CFG.w_min_px``, ``band_px`` 기본은 ``CFG.w_f_px``.
    """
    need = CFG.w_min_px if min_contact_px is None else min_contact_px
    adj = build_adjacency(labels)
    return Connectivity(
        frozenset(adj.stats),
        frozenset(pair for pair, n in adj.pairs.items() if n >= need),
        anchored_on_frame_ring(labels, min_contact_px=need, band_px=band_px),
    )


def sheet_svg(geom_mm, width_mm: float, height_mm: float, title: str = "") -> str:
    """mm 단위 도형 하나를 절단용 SVG 문서로. 외곽선만 (채우지 않음), 구멍은 짝홀 규칙."""
    d = svg_path_data(geom_mm)
    title_el = f"<title>{title}</title>" if title else ""
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'width="{width_mm:.3f}mm" height="{height_mm:.3f}mm" '
        f'viewBox="0 0 {width_mm:.3f} {height_mm:.3f}">'
        f"{title_el}"
        f'<path id="cut" d="{d}" fill="none" stroke="#000000" '
        f'stroke-width="{CUT_STROKE_MM:g}" fill-rule="evenodd"/>'
        "</svg>\n"
    )


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    union = np.count_nonzero(a | b)
    return 1.0 if union == 0 else np.count_nonzero(a & b) / union


def _off_boundary(back: np.ndarray, mask: np.ndarray) -> int:
    """``back`` 과 ``mask`` 가 다른 화소 중 ``mask`` 경계 (안팎 한 줄) 에서 1 px 넘게 떨어진 수."""
    from scipy import ndimage

    edge = (mask & ~ndimage.binary_erosion(mask, border_value=1)) | (
        ~mask & ndimage.binary_dilation(mask)
    )
    return int(np.count_nonzero((back ^ mask) & ~ndimage.binary_dilation(edge)))


@dataclass(frozen=True)
class SheetDrawing:
    sheet: int
    mask: np.ndarray
    """벡터화한 시트 마스크 (H×W bool) — 매팅 후 영역 합집합 ∪ 프레임 띠."""
    geometry_px: object
    """커프 오프셋 전 도형 [px] (shapely)."""
    geometry_mm: object
    """커프 오프셋 후 도형 [mm] (shapely). SVG 와 J5-2 의 입력."""
    svg: str
    iou: float
    """``geometry_px`` 를 래스터화한 것과 ``mask`` 의 IoU."""
    off_boundary_px: int
    """래스터화가 ``mask`` 와 다른 화소 중 경계에서 1 px 넘게 떨어진 수. 0 이어야 한다."""
    floating: tuple[tuple[int, ...], ...]
    """프레임에 이어지지 않은 조각마다 그 조각의 영역 id (연결 기준 J1-12, 매팅 후 라벨맵)."""

    @property
    def n_floating(self) -> int:
        return len(self.floating)

    @property
    def area_mm2(self) -> float:
        return float(self.geometry_mm.area)

    @property
    def n_rings(self) -> int:
        import shapely

        return sum(
            1 + len(p.interiors) for p in shapely.get_parts(self.geometry_mm) if not p.is_empty
        )


@dataclass(frozen=True)
class SheetDrawings:
    labels: np.ndarray
    """시트 마스크를 만든 라벨맵 (매팅했으면 다듬은 것)."""
    width_mm: float
    height_mm: float
    mm_per_px: float
    sheets: tuple[SheetDrawing, ...]
    matting: dict[int, MatteStatus] = field(default_factory=dict)
    """영역 id → 매팅 여부. 매팅하지 않았으면 비어 있다."""
    matting_reverted: tuple[int, ...] = ()
    """매팅 결과가 라벨맵 계약을 깨서 되돌린 영역 id."""


def build_sheet_drawings(
    image: np.ndarray | None,
    labels: np.ndarray,
    sheet: Mapping[int, int],
    *,
    matte: bool = True,
    band: int | None = None,
    turdsize: int | None = None,
    alphamax: float | None = None,
    tol: float | None = None,
    kerf_mm: float | None = None,
    frame_px: float | None = None,
    mm_per_px: float | None = None,
    title: str = "",
    z_mm: Mapping[int, float] | None = None,
    bands: bool = True,
    support_px: float | None = None,
    support_route: str | None = None,
) -> SheetDrawings:
    """사진 한 장의 시트 K 장을 절단 SVG 로 만든다 (탭 · 슬롯 없음).

    입력
        image: H×W×3 사진 (uint8 또는 0..1 실수), ``labels`` 와 같은 H×W (작업 해상도).
            ``matte=False`` 면 쓰지 않으므로 None 이어도 된다.
        labels: 라벨맵 (int). sheet: region_id → 시트 번호 (모든 영역).
        band · turdsize · alphamax · tol · kerf_mm · frame_px: 안 주면 config 값
            (``CFG.drawing``, ``CFG.potrace_turdsize``, ``CFG.placement.kerf_offset_mm``,
            ``CFG.w_f_px``).
        z_mm: 시트 번호 → z [mm]. 주면 시트 마스크에 노출 띠 (``bands``) 와 지지대 (``support_px``) 를
            더한다. 안 주면 영역 ∪ 프레임만이다 (이전 동작).
        bands: ``z_mm`` 이 있을 때 노출 띠를 더할지. 인쇄를 ``plain`` (띠 없음) 으로 만들면 False.
        support_px: 지지대 폭 [px]. 기본 ``CFG.w_min_px``, 0 이면 지지대 없이. ``compose_sheet_prints`` 와 같게 준다.
        support_route: 지지 경로 방식 (``print_sheet.support_paths``). 기본 ``CFG.drawing.support_route``.
            ``compose_sheet_prints`` 와 같게 준다.
        mm_per_px: 안 주면 ``CFG.s_mm_per_px`` 이고, 장변이 ``CFG.output.long_side_px`` 가
            아니면 ValueError (s 가 틀어진다).

    입력은 바뀌지 않는다.
    """
    from shapely import affinity

    labels = np.asarray(labels)
    if mm_per_px is None:
        if max(labels.shape) != CFG.output.long_side_px:
            raise ValueError(
                f"장변 {max(labels.shape)} px ≠ {CFG.output.long_side_px} px: "
                "s 가 틀어진다. mm_per_px 를 명시할 것"
            )
        mm_per_px = CFG.s_mm_per_px
    kerf_mm = CFG.placement.kerf_offset_mm if kerf_mm is None else kerf_mm
    band = CFG.drawing.trimap_band_px if band is None else band

    status: dict[int, MatteStatus] = {}
    reverted: tuple[int, ...] = ()
    if matte:
        if image is None:
            raise ValueError("matte=True 면 image 가 필요하다")
        lm = matte_labels(image, labels, band=band, tile=CFG.drawing.matting_tile_px)
        labels, status, reverted = lm.labels, lm.status, lm.reverted

    h, w = labels.shape
    width_mm, height_mm = w * mm_per_px, h * mm_per_px
    masks = sheet_masks(labels, sheet, frame_px=frame_px)
    if z_mm is not None:
        from paper_theater.pixel.print_sheet import band_masks, support_masks

        extra = [
            support_masks(
                labels, sheet, support_px=support_px, z_mm=z_mm, route=support_route
            )
        ]
        if bands:
            extra.append(band_masks(labels, sheet, z_mm))
        for add in extra:
            for k in masks:
                masks[k] = masks[k] | add[k]
    conn = label_connectivity(labels, band_px=frame_px)
    floating: dict[int, list[tuple[int, ...]]] = {k: [] for k in masks}
    for comp in find_unanchored({v: sheet[v] for v in conn.vertices}, conn):
        floating[sheet[comp[0]]].append(comp)
    out = []
    for k, mask in masks.items():
        geom_px = mask_to_geometry(mask, turdsize=turdsize, alphamax=alphamax, tol=tol)
        back = rasterize(geom_px, mask.shape)
        geom_mm = affinity.scale(geom_px, mm_per_px, mm_per_px, origin=(0, 0))
        if kerf_mm:
            geom_mm = geom_mm.buffer(kerf_mm, join_style="mitre")
        name = f"{title} sheet {k}".strip()
        out.append(
            SheetDrawing(
                sheet=k,
                mask=mask,
                geometry_px=geom_px,
                geometry_mm=geom_mm,
                svg=sheet_svg(geom_mm, width_mm, height_mm, name),
                iou=_iou(back, mask),
                off_boundary_px=_off_boundary(back, mask),
                floating=tuple(floating[k]),
            )
        )
    return SheetDrawings(
        labels=labels,
        width_mm=width_mm,
        height_mm=height_mm,
        mm_per_px=mm_per_px,
        sheets=tuple(out),
        matting=status,
        matting_reverted=reverted,
    )

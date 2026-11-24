"""제조 유효성 검사 — 시트 마스크 · 절단 SVG 에서 위반 영역 찾기 (J3-12, J5-3).

담당: 정아람 · 작업 항목: J3-12 (판정 규칙), J5-3 (SVG 에 적용)

지표 (제안서 8절)
-----------------
    통과율 = 1 − 위반 조각 수 / 전체 조각 수            (``metrics/validity_rate.py``)

**조각 = 배정의 영역 하나** (2026-10-13 확정, 결과를 보기 전에 정했다 — PR 리뷰에서 3인 확인).
시트에 프레임 띠와 탭이 붙으면 시트마다 연결 덩어리가 거의 하나라서 연결 성분을 조각으로 세면
분모가 너무 작다. 영역 단위면 마스크 단계와 SVG 단계의 분모가 같아 둘을 비교할 수 있다.

영역이 위반인 경우
------------------
- ``thin``     가는 부분이 그 영역 화소에 걸친다. 가는 부분은 ``width.thin_mask`` (지름 w_min 원판이
               닿지 못하는 화소) 의 4-연결 성분이고, 성분마다 ``JUDGE_RULE`` 로 판정한다.
- ``isolated`` 프레임에 이어지지 않는다. 연결 기준은 J1-12 (예은과 합의) 그대로다 — 영역끼리는
               4-이웃 경계 화소 쌍의 **합계**가 w_min (7 px) 이상, 프레임 쪽은 프레임 띠 **안쪽
               경계선** 고리 하나에서 **최장 연속 구간**이 w_min 이상. 흩어진 접점이 합계로 넘는
               경우의 가는 목은 ``thin`` 이 잡는다.
               **이음 재료** (2026-11-23, 사전등록 E9 변경 기록): 프레임 띠 안쪽에서 그 시트의 영역이
               아닌 재료 (지지대 · 노출 띠) 의 4-연결 덩어리를 영역처럼 한 꼭짓점으로 본다. 영역과는 같은
               경계 합계 기준으로, 프레임과는 같은 고리 기준으로 잇는다. 프레임 띠 안에만 있어 고리에 닿지
               않는 영역은 띠 재료와 경계 합계 w_min 이상이면 잇는다. 지지대 (#167) 가 생기기 전에 정한
               규칙이라 지지대로 붙은 조각을 고립으로 셌다. ``connectors=False`` 면 예전 규칙이다.
- ``missing``  SVG 에 그 영역 화소가 하나도 남지 않았다 (potrace turdsize 가 지운 작은 조각 등).

프레임 · 탭 화소에만 걸친 가는 부분은 영역이 아니므로 통과율에 넣지 않고 ``frame`` 위반으로
따로 남긴다.

판정 규칙 (J3-12)
-----------------
``JUDGE_RULE = width.provisional_rule`` 을 확정안으로 고정했다 (2026-10-13, PR 리뷰에서 3인 확인).
whole · neck 은 위반, spur 는 돌출 깊이가 r/2 (r = w_min/2, 약 0.5 mm) 를 넘을 때만 위반이다.
직각 모서리 (깊이 ≈ 0.41 r) 는 넘기고 약 84° 보다 뾰족한 끝과 가는 가시는 잡는다.

두 단계
-------
같은 함수 (:func:`evaluate_sheet`) 로 두 재료 마스크를 잰다.

- 마스크 단계: SVG 를 그린 시트 마스크 (매팅 후 영역 합집합 ∪ 프레임 띠, ``drawing.sheet_masks``)
- SVG 단계: 절단 SVG 를 작업 해상도 격자로 래스터화한 것 (:func:`read_svg` → :func:`rasterize_sheet`)

둘의 차이가 벡터화 · 탭 삽입에서 생긴 위반이다.

격자와 좌표
-----------
래스터화 격자는 작업 해상도 (s = ``CFG.s_mm_per_px``) 그대로이고 사진 화소와 칸이 맞는다.
SVG 가 사진 밖으로 나가면 (탭) 격자를 그만큼 넓힌다. 위반 좌표는 시트 SVG 와 같은 mm 좌표
(원점 = 사진 왼쪽 위, y 아래) 라 웹 뷰어 도면 위에 그대로 겹친다.

격자 밖은 재료로 본다 (``width.thin_mask`` 규약). SVG 단계에서 격자가 탭까지 넓어지면 사진 아래
가장자리 (탭 사이) 는 진짜 경계가 되지만 그 자리는 프레임 띠 (5 mm) 라 가늘지 않다.
"""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import numpy as np

from paper_theater.config import CFG
from paper_theater.geometry.width import (
    Rule,
    _thin_components,
    provisional_rule,
    thin_mask,
)
from paper_theater.graph.adjacency import build_adjacency
from paper_theater.graph.connectivity import (
    Connectivity,
    anchored_on_frame_ring,
    find_unanchored,
)

__all__ = [
    "JUDGE_RULE",
    "SheetCanvas",
    "SheetResult",
    "SvgSheet",
    "Violation",
    "evaluate_sheet",
    "mask_canvas",
    "rasterize_sheet",
    "read_svg",
    "region_map",
]

JUDGE_RULE: Rule = provisional_rule
"""J3-12 판정 규칙. 2026-10-13 확정안 (PR 리뷰에서 3인 확인). 결과를 본 뒤 바꾸지 않는다."""

FRAME = -1
"""영역 지도에서 프레임 · 탭 재료 (그 시트의 영역이 아닌 재료)."""

EMPTY = -2
"""영역 지도에서 재료가 아닌 곳."""

_CROSS = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)

ViolationKind = Literal["thin", "isolated", "missing", "frame"]


# ---------------------------------------------------------------------------
# SVG 읽기 · 래스터화
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SvgSheet:
    """절단 SVG 하나. 좌표는 mm."""

    geometry: object
    """절단선 고리들을 짝홀 규칙으로 합친 도형 (shapely)."""
    viewbox: tuple[float, float, float, float]
    """(x0, y0, 폭, 높이) mm."""


_NUM = r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"


def _rings_from_path(d: str) -> list[list[tuple[float, float]]]:
    """``M x,y x,y … Z`` 꼴 경로 (이 저장소가 쓰는 꼴, ``L`` 도 받는다) 의 닫힌 고리들.

    곡선 명령 (C, Q, A …) 은 받지 않는다 — 이 저장소의 SVG 는 평탄화한 꺾은선만 쓴다.
    """
    unknown = set(re.findall(r"[A-Za-z]", re.sub(_NUM, "", d))) - {
        "M",
        "L",
        "Z",
        "e",
        "E",
    }
    if unknown:
        raise ValueError(f"꺾은선이 아닌 경로 명령: {sorted(unknown)}")
    rings = []
    for sub in re.split(r"(?=M)", d):
        nums = [float(x) for x in re.findall(_NUM, sub)]
        if len(nums) >= 6:
            rings.append(list(zip(nums[0::2], nums[1::2], strict=True)))
    return rings


def read_svg(path: str | Path) -> SvgSheet:
    """절단 SVG 의 ``id="cut"`` 경로를 도형으로 읽는다. 없으면 첫 ``path``."""
    from functools import reduce

    import shapely

    text = Path(path).read_text(encoding="utf-8")
    vb = re.search(r'viewBox="([^"]+)"', text)
    if vb is None:
        raise ValueError(f"{path}: viewBox 가 없다")
    x0, y0, w, h = (float(v) for v in vb.group(1).split())
    m = re.search(r'<path[^>]*id="cut"[^>]*\sd="([^"]*)"', text) or re.search(
        r'<path[^>]*\sd="([^"]*)"', text
    )
    if m is None:
        raise ValueError(f"{path}: path 가 없다")
    polys = [
        shapely.make_valid(shapely.Polygon(r)) for r in _rings_from_path(m.group(1))
    ]
    geom = reduce(shapely.symmetric_difference, polys) if polys else shapely.Polygon()
    return SvgSheet(geom, (x0, y0, w, h))


@dataclass(frozen=True)
class SheetCanvas:
    """작업 해상도 격자 위의 재료 마스크. 사진 화소 (r, c) 가 격자 (r + oy, c + ox) 다."""

    material: np.ndarray
    """H'×W' bool."""
    ox: int
    oy: int
    mm_per_px: float

    def mm(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """격자 화소 중심 → 시트 mm 좌표 (x, y)."""
        s = self.mm_per_px
        return (cols - self.ox + 0.5) * s, (rows - self.oy + 0.5) * s


def mask_canvas(mask: np.ndarray, mm_per_px: float | None = None) -> SheetCanvas:
    """사진 크기 마스크를 그대로 격자로 (마스크 단계)."""
    s = CFG.s_mm_per_px if mm_per_px is None else mm_per_px
    return SheetCanvas(np.asarray(mask, bool), 0, 0, s)


def rasterize_sheet(
    svg: SvgSheet, image_shape: tuple[int, int], mm_per_px: float | None = None
) -> SheetCanvas:
    """SVG 도형을 작업 해상도 격자로 래스터화한다 (화소 중심이 도형 안이면 재료).

    격자는 사진 화소와 칸이 맞고, 사진과 viewBox 를 모두 덮도록 정수 화소만큼 넓힌다.
    """
    from shapely import affinity

    from paper_theater.geometry.vectorize import rasterize

    s = CFG.s_mm_per_px if mm_per_px is None else mm_per_px
    h, w = image_shape
    x0, y0, vw, vh = svg.viewbox
    eps = 0.01  # viewBox 는 1 µm 로 반올림돼 있다 (≈ 0.004 px)
    c0 = min(0, math.floor(x0 / s + eps))
    r0 = min(0, math.floor(y0 / s + eps))
    c1 = max(w, math.ceil((x0 + vw) / s - eps))
    r1 = max(h, math.ceil((y0 + vh) / s - eps))
    geom_px = affinity.affine_transform(svg.geometry, [1 / s, 0, 0, 1 / s, -c0, -r0])
    material = rasterize(geom_px, (r1 - r0, c1 - c0))
    return SheetCanvas(material, -c0, -r0, s)


# ---------------------------------------------------------------------------
# 영역 지도 · 판정
# ---------------------------------------------------------------------------


def region_map(
    canvas: SheetCanvas, labels: np.ndarray, sheet: Mapping[int, int], k: int
) -> np.ndarray:
    """격자 화소마다 영역 id (시트 k 영역의 재료), ``FRAME`` (그 밖의 재료), ``EMPTY``."""
    labels = np.asarray(labels)
    h, w = labels.shape
    lut = np.full(int(labels.max()) + 1, -1, dtype=np.int64)
    for r, sk in sheet.items():
        if 0 <= r < lut.size:
            lut[r] = sk
    out = np.full(canvas.material.shape, EMPTY, dtype=np.int64)
    out[canvas.material] = FRAME
    win = (slice(canvas.oy, canvas.oy + h), slice(canvas.ox, canvas.ox + w))
    sub_mat = canvas.material[win]
    own = (lut[labels] == k) & sub_mat
    out[win][own] = labels[own]
    return out


@dataclass(frozen=True)
class Violation:
    sheet: int
    kind: ViolationKind
    regions: tuple[int, ...]
    """위반한 영역 id. ``frame`` 이면 비어 있다."""
    bbox_mm: tuple[float, float, float, float]
    """(x0, y0, x1, y1), 시트 SVG 좌표."""
    centroid_mm: tuple[float, float]
    area_mm2: float
    thin_kind: str | None = None
    """``thin`` · ``frame`` 일 때 whole / neck / spur."""
    depth_mm: float | None = None
    """spur · neck 의 돌출 깊이."""

    def to_json(self) -> dict:
        return {
            "sheet": self.sheet,
            "kind": self.kind,
            "regions": list(self.regions),
            "bbox_mm": [round(v, 3) for v in self.bbox_mm],
            "centroid_mm": [round(v, 3) for v in self.centroid_mm],
            "area_mm2": round(self.area_mm2, 4),
            "thin_kind": self.thin_kind,
            "depth_mm": None if self.depth_mm is None else round(self.depth_mm, 4),
        }


@dataclass(frozen=True)
class SheetResult:
    sheet: int
    regions: tuple[int, ...]
    """이 시트에 배정된 영역 (분모에 들어가는 조각)."""
    violations: tuple[Violation, ...]
    violating: frozenset[int] = field(default_factory=frozenset)
    """위반한 영역 (종류 무관, 중복 없음)."""


def _place(canvas: SheetCanvas, rows, cols, kind, sheet, regions, **extra) -> Violation:
    """격자 화소 (rows, cols) 로 위반 하나를 만든다."""
    x, y = canvas.mm(rows, cols)
    s = canvas.mm_per_px
    return Violation(
        sheet=sheet,
        kind=kind,
        regions=tuple(sorted(int(r) for r in regions)),
        bbox_mm=(
            float(x.min() - s / 2),
            float(y.min() - s / 2),
            float(x.max() + s / 2),
            float(y.max() + s / 2),
        ),
        centroid_mm=(float(x.mean()), float(y.mean())),
        area_mm2=float(rows.size * s * s),
        **extra,
    )


def _isolated(
    rmap: np.ndarray, canvas: SheetCanvas, image_shape, k, need, band, connectors
):
    """J1-12 연결 기준으로 프레임에 이어지지 않는 영역 묶음. ``connectors`` 는 머리말 「이음 재료」."""
    from scipy.ndimage import label as label_components

    h, w = image_shape
    sub = rmap[canvas.oy : canvas.oy + h, canvas.ox : canvas.ox + w]
    present = sorted(set(np.unique(sub[sub >= 0]).tolist()))
    if not present:
        return []
    # build_adjacency 는 음수 라벨을 받지 않는다. FRAME · EMPTY 를 큰 id 로 옮긴다
    top = int(sub.max()) + 1
    shifted = np.where(sub == FRAME, top, np.where(sub == EMPTY, top + 1, sub))
    keep = set(present)
    if connectors:
        # 프레임 띠 (고리 바깥) 는 빼야 프레임 쪽 기준이 고리의 최장 연속 구간 그대로 남는다
        t = math.ceil(band)
        inner = np.zeros(sub.shape, bool)
        inner[t : h - t, t : w - t] = True
        lab, n = label_components((sub == FRAME) & inner, structure=_CROSS)
        shifted = np.where(lab > 0, top + 1 + lab, shifted)
        keep |= set(range(top + 2, top + 2 + n))
    adj = build_adjacency(shifted)
    pairs = frozenset(
        (a, b)
        for (a, b), n in adj.pairs.items()
        if a in keep and b in keep and n >= need
    )
    anchored = anchored_on_frame_ring(shifted, min_contact_px=need, band_px=band) & keep
    if connectors:
        # 프레임 띠 안에만 있는 영역 (고리에 닿지 않음) 은 띠 재료와 경계 합계로 잇는다
        in_ring = set(np.unique(sub[inner & (sub >= 0)]).tolist())
        anchored |= {
            r
            for r in present
            if r not in in_ring and adj.pairs.get((r, top), 0) >= need
        }
    conn = Connectivity(frozenset(keep), pairs, frozenset(anchored))
    regions = set(present)
    return [
        comp
        for comp in (
            tuple(v for v in c if v in regions)
            for c in find_unanchored(dict.fromkeys(keep, k), conn)
        )
        if comp
    ]


def evaluate_sheet(
    canvas: SheetCanvas,
    labels: np.ndarray,
    sheet: Mapping[int, int],
    k: int,
    *,
    w_min_mm: float | None = None,
    frame_px: float | None = None,
    rule: Rule = JUDGE_RULE,
    connectors: bool = True,
) -> SheetResult:
    """시트 k 의 재료 마스크에서 위반 영역을 찾는다 (가늘다 · 고립 · 사라짐 · 프레임만 가늘다).

    ``labels`` 는 SVG 를 그린 라벨맵 (매팅 후), ``sheet`` 는 영역 → 시트. 기본값은 config
    (``CFG.optimization.min_sheet_width_mm``, ``CFG.w_f_px``). ``connectors`` 는 머리말 「이음 재료」.
    """
    from scipy.ndimage import find_objects
    from scipy.ndimage import label as label_components

    s = canvas.mm_per_px
    w_min_mm = CFG.optimization.min_sheet_width_mm if w_min_mm is None else w_min_mm
    need = w_min_mm / s
    band = CFG.w_f_px if frame_px is None else frame_px
    labels = np.asarray(labels)
    regions = tuple(sorted(r for r in np.unique(labels).tolist() if sheet.get(r) == k))
    rmap = region_map(canvas, labels, sheet, k)
    out: list[Violation] = []

    # 가늘다 — width.py 와 같은 열림 · 같은 성분 분류. 위치를 얻으려고 같은 라벨링을 한 번 더 한다
    mat = canvas.material
    thin = thin_mask(mat, need) & mat
    comps = _thin_components(mat, thin, s * s)
    thin_lab, n = label_components(thin, structure=_CROSS)
    if n != len(comps):  # 같은 입력 · 같은 구조라 같아야 한다
        raise RuntimeError(f"가는 성분 수가 다르다: {n} ≠ {len(comps)}")
    r_px = need / 2
    boxes = find_objects(thin_lab)
    for j, c in enumerate(comps, start=1):
        if not rule(c, r_px):
            continue
        box = boxes[j - 1]
        rr, cc = np.nonzero(thin_lab[box] == j)
        rows, cols = rr + box[0].start, cc + box[1].start
        hit = np.unique(rmap[rows, cols])
        hit = hit[hit >= 0]
        depth = None if c.depth_px is None else c.depth_px * s
        kind = "thin" if hit.size else "frame"
        out.append(
            _place(canvas, rows, cols, kind, k, hit, thin_kind=c.kind, depth_mm=depth)
        )

    # 고립
    for comp in _isolated(rmap, canvas, labels.shape, k, need, band, connectors):
        rows, cols = np.nonzero(np.isin(rmap, comp))
        out.append(_place(canvas, rows, cols, "isolated", k, comp))

    # 사라짐 — 위치는 라벨맵에서 그 영역이 있던 자리
    present = set(np.unique(rmap[rmap >= 0]).tolist())
    for r in regions:
        if r not in present:
            rr, cc = np.nonzero(labels == r)
            out.append(
                _place(canvas, rr + canvas.oy, cc + canvas.ox, "missing", k, (r,))
            )

    violating = frozenset(r for v in out if v.kind != "frame" for r in v.regions)
    return SheetResult(k, regions, tuple(out), violating)

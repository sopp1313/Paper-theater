"""지지대 가시성 — 직선 지지대 중 앞 시트에 가려지지 않는 부분 (기획서 §8.1 ② 「지지 가시 면적」).

담당: 정아람 · 이슈 #197

지지대는 떠 있는 조각을 프레임 쪽에 잇는 경로에 폭 ``w_min`` 을 준 종이 띠다
(``pixel.print_sheet.support_paths`` · ``support_masks``). 경로 방식 ``route`` 는 직선 (``straight``,
``graph.assign_local.SupportLength``) 또는 가림 경로 (``occluded``) 이고, 인쇄 · 도면과 같은 함수를 쓴다. 기획대로라면 앞 시트
뒤에 숨어야 하는데, 지금은 경로를 고를 때 가려지는지를 보지 않는다. 이 모듈은 얼마나 보이는지 잰다.

무엇을 세는가
-------------
시트 k 의 **지지 띠** = 지지대 마스크 − (그 시트의 영역 ∪ 노출 띠 ∪ 프레임). 원래 종이가 있던 자리를
지나는 부분은 새로 보이는 종이가 아니라서 뺀다.

앞 시트 j (z_j < z_k) 의 재료 = 영역 ∪ 노출 띠 ∪ 지지대. 지지 띠 화소가

- **정면 (θ = 0) 에서 보인다**: 어느 앞 시트의 재료에도 덮이지 않는다.
- **비껴보면 보인다 (θ)**: 어느 앞 시트 j 의 재료 안쪽으로 ``(z_k − z_j)·tanθ`` 보다 깊이 들어가 있지
  않다. 거리가 등방이라 반각 θ 안의 어느 방향에서든 드러날 수 있는 범위다 (``pixel/band.py`` 와 같은 규칙).

탐색 지표다. 사전등록 항목이 없으므로 결정 근거로만 쓴다.

경로를 돌리면 얼마나 숨길 수 있나 (:func:`reroute_estimate`)
-------------------------------------------------------------
지지 선분마다 **같은 두 끝점** 사이를, 보이는 화소 1 · 가려진 화소 ``hidden_cost`` 의 가중 최단 경로
(``skimage.graph.route_through_array``) 로 다시 잇는다. 가려졌다고 볼 화소는 비껴본 기준 (θ) 에
띠 폭의 반을 더 깎은 것이다 — 띠 가운데선이 숨어도 가장자리가 삐져나오지 않게. 트리 구조 · 끝점은
그대로라서 실제로 경로를 바꾸는 방법 (#197 ②) 의 효과를 조금 낮게 잡는다.

끝점까지 풀면 어디까지 숨나 (:func:`free_route_bound`)
-----------------------------------------------------
경로를 바꿔서 얻을 수 있는 몫의 상한을 본다. 시트마다 종이 (영역 ∪ 노출 띠 ∪ 프레임) 의 4-연결 덩어리 중
프레임에 닿지 않은 것이 떠 있는 조각이다. 프레임에 붙은 종이에서 출발해 보이는 화소 1 · 숨은 화소 (위
기준) ≈ 0 의 다중 출발 최단 경로를 구하고, 가장 싸게 닿는 조각부터 하나씩 붙인다 (붙인 조각 · 경로도
출발점이 된다). 조각의 어느 테두리에서든 닿을 수 있어 끝점이 자유다. 보이는 길이가 0 이면 그 조각은
완전히 숨길 수 있다. 앞에 시트가 없는 맨 앞 시트의 조각은 자기 종이 위로만 숨는다.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "SheetVisibility",
    "SupportVisibility",
    "free_route_bound",
    "reroute_estimate",
    "support_visibility",
]

Segment = tuple[tuple[float, float], tuple[float, float]]


@dataclass(frozen=True)
class SheetVisibility:
    sheet: int
    n_segments: int
    strip_mm2: float
    """지지 띠 넓이."""
    visible0_mm2: float
    """정면에서 보이는 넓이."""
    visible_mm2: float
    """θ 로 비껴보면 보일 수 있는 넓이."""
    n_hidden_segments: int
    """θ 에서도 한 화소도 안 보이는 선분 수."""


@dataclass(frozen=True)
class SupportVisibility:
    theta_deg: float
    support_px: float
    picture_mm2: float
    band_mm2: float
    """노출 띠 넓이 합 (비교용 — 인쇄로 메우는 넓이)."""
    sheets: tuple[SheetVisibility, ...]
    segments: dict[int, list[Segment]] = field(default_factory=dict, repr=False)
    strip: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    visible0: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    visible: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    hidden_depth: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    """시트 → 화소마다 「θ 로 봐도 앞 시트에 가려지는 여유」 [px] (음수 = 보임). 경로 다시 잡기에 쓴다."""
    free: dict[int, np.ndarray] = field(default_factory=dict, repr=False)
    """시트 → 원래 종이가 없는 자리 (영역 ∪ 노출 띠 ∪ 프레임 밖). 지지 띠가 생길 수 있는 곳."""

    @property
    def strip_mm2(self) -> float:
        return sum(s.strip_mm2 for s in self.sheets)

    @property
    def visible0_mm2(self) -> float:
        return sum(s.visible0_mm2 for s in self.sheets)

    @property
    def visible_mm2(self) -> float:
        return sum(s.visible_mm2 for s in self.sheets)

    @property
    def n_segments(self) -> int:
        return sum(s.n_segments for s in self.sheets)

    @property
    def n_hidden_segments(self) -> int:
        return sum(s.n_hidden_segments for s in self.sheets)

    def to_doc(self) -> dict:
        def frac(a: float, b: float) -> float | None:
            return a / b if b > 0 else None

        return {
            "theta_deg": self.theta_deg,
            "support_px": self.support_px,
            "picture_mm2": self.picture_mm2,
            "band_mm2": self.band_mm2,
            "n_segments": self.n_segments,
            "n_hidden_segments": self.n_hidden_segments,
            "strip_mm2": self.strip_mm2,
            "visible0_mm2": self.visible0_mm2,
            "visible_mm2": self.visible_mm2,
            "visible0_frac": frac(self.visible0_mm2, self.strip_mm2),
            "visible_frac": frac(self.visible_mm2, self.strip_mm2),
            "sheets": [s.__dict__ for s in self.sheets],
        }


def _rasterize(shape: tuple[int, int], segs, width_px: float) -> np.ndarray:
    """``print_sheet._rasterize_supports`` 와 같은 래스터화 (같은 선분 → 같은 화소)."""
    import cv2

    out = np.zeros(shape, np.uint8)
    t = max(1, round(float(width_px)))
    for (r0, c0), (r1, c1) in segs:
        cv2.line(out, (round(c0), round(r0)), (round(c1), round(r1)), 1, t, cv2.LINE_8)
    return out.astype(bool)


def support_visibility(
    labels: np.ndarray,
    sheet: Mapping[int, int],
    z_mm: Mapping[int, float],
    *,
    theta_deg: float | None = None,
    support_px: float | None = None,
    route: str | None = None,
) -> SupportVisibility:
    """시트별 지지 띠와 그중 보이는 넓이. 라벨맵은 도면 · 인쇄와 같은 (매팅한) 것을 넘긴다.

    ``theta_deg`` 는 잴 때의 관찰각이다. 가림 경로를 고르는 θ 는 인쇄와 같은 ``CFG.viewing.theta_deg`` 다.
    """
    from scipy.ndimage import distance_transform_edt

    from paper_theater.config import CFG
    from paper_theater.geometry.drawing import frame_band
    from paper_theater.pixel.print_sheet import band_masks, support_paths

    labels = np.asarray(labels)
    theta = CFG.viewing.theta_deg if theta_deg is None else float(theta_deg)
    width = CFG.w_min_px if support_px is None else float(support_px)
    s = CFG.s_mm_per_px
    a = s * s
    tan = math.tan(math.radians(theta))

    sheets = sorted(
        {int(sheet[int(i)]) for i in np.unique(labels)}, key=lambda k: z_mm[k]
    )
    region = {k: np.zeros(labels.shape, bool) for k in sheets}
    for rid in np.unique(labels):
        region[int(sheet[int(rid)])] |= labels == rid
    band = band_masks(labels, sheet, z_mm)
    segs = (
        support_paths(labels, sheet, z_mm, route=route, support_px=width)
        if width > 0
        else {}
    )
    support = {k: _rasterize(labels.shape, segs.get(k, []), width) for k in sheets}
    frame = frame_band(labels.shape)

    material = {k: region[k] | band[k] | support[k] for k in sheets}
    inside = {
        k: distance_transform_edt(material[k]) for k in sheets
    }  # 재료 안쪽 깊이 [px]

    rows, strips, vis0, vis, depth, free = [], {}, {}, {}, {}, {}
    for i, k in enumerate(sheets):
        free[k] = ~region[k] & ~band[k] & ~frame
        strip = support[k] & free[k]
        front = sheets[:i]
        covered0 = np.zeros(labels.shape, bool)
        margin = np.full(labels.shape, -np.inf)
        for j in front:
            covered0 |= material[j]
            r = (float(z_mm[k]) - float(z_mm[j])) * tan / s
            margin = np.maximum(margin, inside[j] - r)
        v0 = strip & ~covered0
        v = strip & ~(margin > 0)
        n_hidden = 0
        for seg in segs.get(k, []):
            one = _rasterize(labels.shape, [seg], width) & strip
            if not (one & v).any():
                n_hidden += 1
        rows.append(
            SheetVisibility(
                sheet=k,
                n_segments=len(segs.get(k, [])),
                strip_mm2=float(strip.sum()) * a,
                visible0_mm2=float(v0.sum()) * a,
                visible_mm2=float(v.sum()) * a,
                n_hidden_segments=n_hidden,
            )
        )
        strips[k], vis0[k], vis[k], depth[k] = strip, v0, v, margin

    return SupportVisibility(
        theta_deg=theta,
        support_px=width,
        picture_mm2=float(labels.size) * a,
        band_mm2=float(sum(int(b.sum()) for b in band.values())) * a,
        sheets=tuple(sorted(rows, key=lambda r: r.sheet)),
        segments={k: list(v) for k, v in segs.items()},
        strip=strips,
        visible0=vis0,
        visible=vis,
        hidden_depth=depth,
        free=free,
    )


def reroute_estimate(vis: SupportVisibility, *, hidden_cost: float = 0.02) -> dict:
    """선분마다 같은 끝점 사이를 가려진 쪽으로 돌아가는 경로로 바꾸면 보이는 길이 · 전체 길이가 어떻게 되나.

    반환: 직선 / 우회의 전체 길이 [mm] 와 보이는 길이 [mm] 합, 다 숨겨지는 선분 수.
    「보이는 길이」 는 원래 종이가 없는 자리 (``free``) 에서 앞 시트에 숨지 않는 걸음만 센다 — 자기 시트의
    영역 위를 지나는 부분은 새 종이가 아니라서 비용도 ``hidden_cost`` 다. 맨 앞 시트의 선분은 가려 줄
    시트가 없어 그대로 센다.
    """
    from skimage.graph import route_through_array

    from paper_theater.config import CFG

    s = CFG.s_mm_per_px
    half = vis.support_px / 2
    out = {
        "straight_mm": 0.0,
        "straight_visible_mm": 0.0,
        "routed_mm": 0.0,
        "routed_visible_mm": 0.0,
        "n_segments": 0,
        "n_routed_hidden": 0,
    }
    for k, segs in vis.segments.items():
        # 띠 폭의 반까지 숨거나, 원래 종이가 있는 화소는 보이는 새 종이가 아니다
        hidden = (vis.hidden_depth[k] > half) | ~vis.free[k]
        cost = np.where(hidden, hidden_cost, 1.0)
        h, w = cost.shape
        for (r0, c0), (r1, c1) in segs:
            p0 = (min(max(round(r0), 0), h - 1), min(max(round(c0), 0), w - 1))
            p1 = (min(max(round(r1), 0), h - 1), min(max(round(c1), 0), w - 1))
            straight = _line_pixels(p0, p1)
            out["straight_mm"] += _path_len(straight) * s
            out["straight_visible_mm"] += _visible_len(straight, hidden) * s
            path, _ = route_through_array(
                cost, p0, p1, fully_connected=True, geometric=True
            )
            path = np.asarray(path)
            out["routed_mm"] += _path_len(path) * s
            vis_len = _visible_len(path, hidden) * s
            out["routed_visible_mm"] += vis_len
            out["n_segments"] += 1
            out["n_routed_hidden"] += int(vis_len == 0.0)
    return out


def _line_pixels(p0: tuple[int, int], p1: tuple[int, int]) -> np.ndarray:
    n = max(abs(p1[0] - p0[0]), abs(p1[1] - p0[1])) + 1
    r = np.rint(np.linspace(p0[0], p1[0], n)).astype(int)
    c = np.rint(np.linspace(p0[1], p1[1], n)).astype(int)
    return np.stack([r, c], axis=1)


def _path_len(path: np.ndarray) -> float:
    return (
        float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum())
        if len(path) > 1
        else 0.0
    )


def _visible_len(path: np.ndarray, hidden: np.ndarray) -> float:
    """경로 (화소 열) 중 숨지 않은 화소를 잇는 걸음 길이 합 [px]."""
    if len(path) < 2:
        return 0.0
    step = np.linalg.norm(np.diff(path, axis=0), axis=1)
    seen = ~hidden[path[1:, 0], path[1:, 1]]
    return float(step[seen].sum())


def free_route_bound(vis: SupportVisibility, *, hidden_cost: float = 1e-4) -> dict:
    """끝점이 자유인 우회 경로로 떠 있는 조각을 붙일 때 보이는 길이 (그리디 프림). 머리말 참고.

    반환: 떠 있는 조각 수, 그중 완전히 숨길 수 있는 수 (보이는 길이 < 1 px), 보이는 길이 · 전체 경로 길이
    합 [mm], 맨 앞 시트 (가려 줄 시트가 없음) 의 조각 수.
    """
    from scipy import ndimage
    from skimage.graph import MCP_Geometric

    from paper_theater.config import CFG

    s = CFG.s_mm_per_px
    half = vis.support_px / 2
    out = {
        "n_floating": 0,
        "n_hideable": 0,
        "n_front_sheet": 0,
        "visible_mm": 0.0,
        "path_mm": 0.0,
    }
    four = ndimage.generate_binary_structure(2, 1)
    for k in vis.free:
        paper = ~vis.free[k]
        comp, n = ndimage.label(paper, structure=four)
        edge = np.zeros(paper.shape, bool)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        anchored_ids = set(np.unique(comp[edge & paper]).tolist()) - {0}
        floating = [i for i in range(1, n + 1) if i not in anchored_ids]
        if not floating:
            continue
        out["n_floating"] += len(floating)
        no_front = not np.isfinite(vis.hidden_depth[k]).any()
        if no_front:
            out["n_front_sheet"] += len(floating)
        hidden = (vis.hidden_depth[k] > half) | paper
        cost = np.where(hidden, hidden_cost, 1.0)
        attached = np.isin(comp, list(anchored_ids))
        todo = set(floating)
        while todo:
            ring = attached & ~ndimage.binary_erosion(attached, structure=four)
            starts = np.argwhere(ring)
            mcp = MCP_Geometric(cost, fully_connected=True)
            cum, _ = mcp.find_costs(starts)
            best, best_cost, best_px = None, np.inf, None
            for i in todo:
                rr, cc = np.nonzero(comp == i)
                j = int(np.argmin(cum[rr, cc]))
                if cum[rr[j], cc[j]] < best_cost:
                    best, best_cost, best_px = i, cum[rr[j], cc[j]], (rr[j], cc[j])
            if best is None or not np.isfinite(best_cost):
                break
            path = np.asarray(mcp.traceback(best_px))
            out["path_mm"] += _path_len(path) * s
            vis_len = _visible_len(path, hidden)
            out["visible_mm"] += vis_len * s
            out["n_hideable"] += int(vis_len < 1.0)
            touched = set(np.unique(comp[path[:, 0], path[:, 1]]).tolist()) & todo
            touched.add(best)
            for i in touched:
                attached |= comp == i
            attached[path[:, 0], path[:, 1]] = True
            todo -= touched
            # 지나가며 붙은 다른 조각은 보이는 길이 0 으로 붙은 것과 같다
            out["n_hideable"] += len(touched) - 1
    return out

"""영역 분할 — SAM 자동 마스크 → 겹침·빈틈 없는 int32 라벨맵 → labels.npy.

담당: 이윤교 · 작업 항목: L1-6

출력 계약 (그래프 쪽 Y1-12 와 합의한 것, tests/fixtures/README.md)
-----------------------------------------------------------------
1. 라벨은 ``0..N-1`` 연속. 배경 라벨을 따로 두지 않는다
2. 모든 화소에 라벨이 있다 (빈틈 없음)
3. 한 라벨 = 4-연결 단일 성분
4. int32, 작업 해상도(장변 1024) 기준

왜 후처리가 필요한가
-------------------
SAM 자동 마스크는 서로 **겹치고**, 이미지 전체를 **덮지 않으며**, 한 마스크가
**여러 덩어리**일 수 있다. 제안서 8쪽 프레임 정의는 영역들이 이미지를 빈틈없이
나눈다고 전제하므로 그대로는 못 쓴다.

처리는 세 단계다.

  1. 겹침 해소   면적이 큰 마스크부터 칠한다. 작은 마스크가 위에 남는다
  2. 성분 분리   같은 값이라도 4-연결로 끊긴 덩어리는 별개 영역으로 쪼갠다
  3. 흡수        ``min_region_area_px`` 미만 성분을 경계를 가장 길게 공유하는
                 이웃에 합친다. SAM 이 덮지 않은 화소도 이 단계에서 처리된다

3 이 핵심이다. 나뭇잎 사이로 보이는 하늘 조각, 겹침 해소 뒤 남은 부스러기,
SAM 이 놓친 작은 틈이 전부 같은 규칙 하나로 정리된다. 반대로 SAM 이 놓친
**큰** 영역은 흡수되지 않고 그대로 자기 영역이 된다 — 진짜 영역일 가능성이 높다.

SAM 호출(:func:`run_sam`)과 후처리(:func:`masks_to_labels`)를 분리했다.
후처리는 SAM 없이 가짜 마스크로 테스트한다 (``tests/pixel/test_segment.py``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from paper_theater.config import CFG

__all__ = [
    "SegmentResult",
    "check_contract",
    "components4",
    "masks_to_labels",
    "region_meta",
    "resize_long_side",
    "run_sam",
    "segment_image",
]


# ---------------------------------------------------------------------------
# 연결 성분 — 값이 같은 4-이웃끼리 잇는 그래프의 연결 성분
# ---------------------------------------------------------------------------


def components4(lab: np.ndarray) -> tuple[int, np.ndarray]:
    """값이 같은 4-연결 성분에 0..C-1 번호를 붙인다.

    라벨 값마다 따로 돌리면 라벨이 수천 개일 때(나뭇잎) 너무 느리다.
    대신 "같은 값인 4-이웃" 을 간선으로 하는 희소 그래프 하나의 연결 성분을
    구한다. 번호는 래스터 순서로 처음 만나는 화소 기준이라 결정적이다.
    """
    h, w = lab.shape
    idx = np.arange(h * w, dtype=np.int64).reshape(h, w)
    same_h = lab[:, :-1] == lab[:, 1:]
    same_v = lab[:-1, :] == lab[1:, :]
    rows = np.concatenate([idx[:, :-1][same_h], idx[:-1, :][same_v]])
    cols = np.concatenate([idx[:, 1:][same_h], idx[1:, :][same_v]])
    g = coo_matrix((np.ones(rows.size, dtype=np.int8), (rows, cols)), shape=(h * w, h * w))
    n, comp = connected_components(g, directed=False)
    return int(n), comp.reshape(h, w).astype(np.int64)


def _adjacency_counts(comp: np.ndarray, n: int) -> tuple[np.ndarray, ...]:
    """성분 쌍별 공유 경계 = 4-인접 화소 쌍의 개수. (lo, hi, count)."""
    a = np.concatenate([comp[:, :-1].ravel(), comp[:-1, :].ravel()])
    b = np.concatenate([comp[:, 1:].ravel(), comp[1:, :].ravel()])
    diff = a != b
    a, b = a[diff], b[diff]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key, cnt = np.unique(lo * n + hi, return_counts=True)
    return key // n, key % n, cnt


def _inscribed_radius(comp: np.ndarray, n: int) -> np.ndarray:
    """성분별 내접 반지름 = 성분 안 화소에서 경계까지 거리의 최댓값 [px].

    경계는 이웃 값이 다른 화소와 사진 가장자리다. 폭이 w 인 띠면 약 w/2 가 된다.
    """
    import cv2

    inner = np.ones(comp.shape, np.uint8)
    inner[:, :-1][comp[:, :-1] != comp[:, 1:]] = 0
    inner[:, 1:][comp[:, :-1] != comp[:, 1:]] = 0
    inner[:-1, :][comp[:-1, :] != comp[1:, :]] = 0
    inner[1:, :][comp[:-1, :] != comp[1:, :]] = 0
    inner[0, :] = inner[-1, :] = inner[:, 0] = inner[:, -1] = 0
    dist = cv2.distanceTransform(inner, cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    rad = np.zeros(n, np.float32)
    np.maximum.at(rad, comp.ravel(), dist.ravel())
    return rad


# ---------------------------------------------------------------------------
# 후처리 — SAM 마스크 목록 → 계약을 지키는 라벨맵
# ---------------------------------------------------------------------------


@dataclass
class MaskStats:
    """후처리 진단값. 파라미터를 조정할 때(L1-8) 본다."""

    n_masks: int = 0
    unassigned_ratio: float = 0.0
    """SAM 이 어떤 마스크로도 덮지 않은 화소 비율. 흡수 전 기준."""
    n_components_before: int = 0
    """겹침 해소·성분 분리 직후, 흡수 전 성분 수."""
    n_absorbed: int = 0
    absorb_rounds: int = 0
    n_regions: int = 0


def masks_to_labels(
    masks: list[np.ndarray],
    shape: tuple[int, int],
    *,
    min_area: int | None = None,
    min_width: int | None = None,
    max_rounds: int = 50,
) -> tuple[np.ndarray, np.ndarray, MaskStats]:
    """불리언 마스크 목록을 계약을 지키는 int32 라벨맵으로 만든다.

    반환: ``(labels, filled, stats)``. ``filled`` 는 SAM 이 덮지 않아 흡수로
    채워진 화소의 불리언 맵이다 (진단용).
    """
    min_area = CFG.pixel.min_region_area_px if min_area is None else min_area
    min_width = CFG.pixel.min_region_width_px if min_width is None else min_width
    h, w = shape
    stats = MaskStats(n_masks=len(masks))

    # 1. 겹침 해소 — 큰 것부터 칠해 작은 것이 위에 남게 한다
    lab = np.full((h, w), -1, dtype=np.int64)
    order = sorted(range(len(masks)), key=lambda i: int(masks[i].sum()), reverse=True)
    for i in order:
        m = masks[i]
        if m.shape != (h, w):
            raise ValueError(f"마스크 {i} 모양 {m.shape} 이 이미지 {shape} 와 다르다")
        lab[m] = i
    unassigned = lab < 0
    stats.unassigned_ratio = float(unassigned.mean())

    # 2. 성분 분리 — 미배정(-1)도 하나의 값으로 취급해 덩어리로 묶인다
    n, comp = components4(lab)
    stats.n_components_before = n

    # 3. 흡수 — 작은 성분을 "더 큰" 이웃 중 경계를 가장 길게 공유하는 쪽으로
    for rnd in range(max_rounds):
        area = np.bincount(comp.ravel(), minlength=n)
        small = area < min_area
        if min_width > 1:
            small |= _inscribed_radius(comp, n) < min_width / 2
        if not small.any() or n == 1:
            break
        lo, hi, cnt = _adjacency_counts(comp, n)
        # 양방향으로 펼친다: u 가 v 에 흡수될 후보
        u = np.concatenate([lo, hi])
        v = np.concatenate([hi, lo])
        c = np.concatenate([cnt, cnt])
        # u 가 작고, v 가 u 보다 "크다" (면적, 같으면 번호) — 순환 병합을 막는다
        ok = small[u] & ((area[v] > area[u]) | ((area[v] == area[u]) & (v > u)))
        u, v, c = u[ok], v[ok], c[ok]
        if u.size == 0:
            break
        # u 별로 경계가 가장 긴 v 하나
        o = np.lexsort((-c, u))
        u, v = u[o], v[o]
        first = np.r_[True, u[1:] != u[:-1]]
        target = np.arange(n)
        target[u[first]] = v[first]
        # a→b→c 사슬 해소. "크다" 순서가 엄격해서 순환이 없다
        for _ in range(64):
            nxt = target[target]
            if (nxt == target).all():
                break
            target = nxt
        stats.n_absorbed += int(first.sum())
        n, comp = components4(target[comp])
        stats.absorb_rounds = rnd + 1

    # 4. 0..N-1 연속으로 재번호. 성분 번호가 래스터 순서라 결정적이다
    _, labels = np.unique(comp, return_inverse=True)
    labels = labels.reshape(h, w).astype(np.int32)
    stats.n_regions = int(labels.max()) + 1
    return labels, unassigned, stats


def check_contract(labels: np.ndarray) -> None:
    """출력 계약 검사. 하나라도 어기면 예외 — 조용히 넘기지 않는다."""
    if labels.dtype != np.int32:
        raise AssertionError(f"dtype 이 int32 가 아니다: {labels.dtype}")
    if labels.min() < 0:
        raise AssertionError("배정되지 않은 화소가 있다 (빈틈)")
    ids = np.unique(labels)
    if not (ids == np.arange(ids.size)).all():
        raise AssertionError(f"라벨이 0..N-1 연속이 아니다 (N={ids.size}, max={ids.max()})")
    n, _ = components4(labels)
    if n != ids.size:
        raise AssertionError(f"끊긴 라벨이 있다: 라벨 {ids.size}개인데 4-연결 성분은 {n}개")


# ---------------------------------------------------------------------------
# region 메타
# ---------------------------------------------------------------------------


def region_meta(
    labels: np.ndarray,
    *,
    filled: np.ndarray | None = None,
    depth: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """영역별 메타. 필드 이름은 tests/fixtures/toy_expected.json 과 같다.

    ``depth`` 를 주면 깊이 통계를 붙인다 (클수록 멂, [0,1]). 분할 단계는
    깊이 없이도 돌아야 하므로 선택이다.
    """
    if depth is not None and depth.shape != labels.shape:
        raise ValueError(f"깊이맵 {depth.shape} 과 라벨맵 {labels.shape} 크기가 다르다")
    h, w = labels.shape
    n = int(labels.max()) + 1
    flat = labels.ravel()
    area = np.bincount(flat, minlength=n)
    rr, cc = np.divmod(np.arange(h * w), w)
    ysum = np.bincount(flat, weights=rr, minlength=n)
    xsum = np.bincount(flat, weights=cc, minlength=n)
    border = np.zeros(n, dtype=bool)
    border[np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])] = True
    fill_cnt = (
        np.bincount(flat, weights=filled.ravel().astype(np.float64), minlength=n)
        if filled is not None
        else None
    )

    out: list[dict[str, Any]] = []
    order = np.argsort(flat, kind="stable")
    starts = np.r_[0, np.cumsum(area)]
    for i in range(n):
        pix = order[starts[i] : starts[i + 1]]
        r, c = rr[pix], cc[pix]
        reg: dict[str, Any] = {
            "id": i,
            "area_px": int(area[i]),
            "bbox_px": [int(c.min()), int(r.min()), int(c.max()) + 1, int(r.max()) + 1],
            "centroid_px": [round(xsum[i] / area[i], 3), round(ysum[i] / area[i], 3)],
            "touches_image_border": bool(border[i]),
        }
        if fill_cnt is not None:
            reg["filled_ratio"] = round(float(fill_cnt[i] / area[i]), 4)
        if depth is not None:
            d = depth.ravel()[pix]
            p10, p50, p90 = (float(x) for x in np.percentile(d, [10, 50, 90]))
            reg.update(
                depth_median=round(p50, 5),
                depth_p10=round(p10, 5),
                depth_p90=round(p90, 5),
                depth_range=round(p90 - p10, 5),
            )
        out.append(reg)
    return out


# ---------------------------------------------------------------------------
# SAM
# ---------------------------------------------------------------------------


def resize_long_side(img: np.ndarray, long_side: int | None = None) -> np.ndarray:
    """장변을 ``long_side`` 로 맞춘다. 줄일 때는 INTER_AREA."""
    import cv2

    long_side = CFG.output.long_side_px if long_side is None else long_side
    h, w = img.shape[:2]
    s = long_side / max(h, w)
    if s == 1.0:
        return img
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC
    return cv2.resize(img, (round(w * s), round(h * s)), interpolation=interp)


_SAM_CACHE: dict[str, Any] = {}


def _load_sam():
    """SAM 을 한 번만 읽는다. 여러 장을 돌릴 때 매번 375MB 를 읽지 않게."""
    from segment_anything import sam_model_registry

    key = CFG.models.sam_variant
    if key not in _SAM_CACHE:
        ckpt = CFG.models.sam_checkpoint_path
        if not ckpt.exists():
            raise FileNotFoundError(
                f"SAM 체크포인트가 없다: {ckpt}. python scripts/download_weights.py"
            )
        sam = sam_model_registry[key](checkpoint=str(ckpt))
        sam.to(device=CFG.resolve_device())
        _SAM_CACHE[key] = sam
    return _SAM_CACHE[key]


def sam_params(**override: Any) -> dict[str, Any]:
    """CFG 값에 명령행 덮어쓰기를 얹는다. None 은 덮어쓰지 않는다."""
    p = CFG.pixel
    base = {
        "points_per_side": p.sam_points_per_side,
        "pred_iou_thresh": p.sam_pred_iou_thresh,
        "stability_score_thresh": p.sam_stability_score_thresh,
        "crop_n_layers": p.sam_crop_n_layers,
        "min_mask_region_area": p.sam_min_mask_region_area,
    }
    base.update({k: v for k, v in override.items() if v is not None})
    return base


def run_sam(img_rgb: np.ndarray, **override: Any) -> list[dict]:
    """SamAutomaticMaskGenerator 를 돌린다. 반환은 SAM 원형 그대로."""
    from segment_anything import SamAutomaticMaskGenerator

    return SamAutomaticMaskGenerator(_load_sam(), **sam_params(**override)).generate(img_rgb)


# ---------------------------------------------------------------------------
# 한 장 처리
# ---------------------------------------------------------------------------


@dataclass
class SegmentResult:
    image_id: str
    labels: np.ndarray
    regions: list[dict[str, Any]]
    stats: MaskStats
    meta: dict[str, Any] = field(default_factory=dict)


def segment_image(
    image_path: str | Path,
    *,
    depth: np.ndarray | None = None,
    min_area: int | None = None,
    min_width: int | None = None,
    fill_missed: bool = False,
    **sam_override: Any,
) -> SegmentResult:
    """사진 한 장 → 라벨맵 + region 메타. 저장은 :func:`save_result`.

    ``fill_missed=True`` 면 SAM 이 놓친 화소를 재질문하고 깊이로 채운다 (``pixel/missed.py``, #172).
    그때는 같은 작업 해상도의 ``depth`` 가 있어야 한다. 기본은 끔 — 켜면 라벨맵이 달라진다.
    """
    from PIL import Image

    image_path = Path(image_path)
    if fill_missed and depth is None:
        raise ValueError("fill_missed=True 에는 depth 가 필요하다 (깊이를 분할보다 먼저 계산)")
    t0 = time.perf_counter()
    orig = np.asarray(Image.open(image_path).convert("RGB"))
    img = resize_long_side(orig)
    t_sam0 = time.perf_counter()
    sam_out = run_sam(img, **sam_override)
    t_sam = time.perf_counter() - t_sam0

    masks = [m["segmentation"] for m in sam_out]
    missed_doc = None
    t_missed = 0.0
    if fill_missed:
        from paper_theater.pixel.missed import refine_missed

        t_m0 = time.perf_counter()
        masks, mstats = refine_missed(img, masks, depth)
        t_missed = time.perf_counter() - t_m0
        missed_doc = mstats.to_doc()

    labels, filled, stats = masks_to_labels(
        masks,
        img.shape[:2],
        min_area=min_area,
        min_width=min_width,
    )
    check_contract(labels)
    regions = region_meta(labels, filled=filled, depth=depth)

    p = CFG.pixel
    meta = {
        "image_id": image_path.stem,
        "source": image_path.as_posix(),
        "original_size": [int(orig.shape[1]), int(orig.shape[0])],
        "work_size": [int(img.shape[1]), int(img.shape[0])],
        "scale": round(img.shape[1] / orig.shape[1], 6),
        "contract": {
            "labels": "int32, 0..N-1 연속, 배경 라벨 없음, 빈틈 없음",
            "connectivity": p.region_connectivity,
            "one_label_one_component": True,
            "coords": "bbox_px=(x0,y0,x1,y1) 배타적, centroid_px=(x,y)",
        },
        "params": {
            "sam_variant": CFG.models.sam_variant,
            **sam_params(**sam_override),
            "min_region_area_px": min_area if min_area is not None else p.min_region_area_px,
            "min_region_width_px": min_width if min_width is not None else p.min_region_width_px,
            "device": CFG.resolve_device(),
            "fill_missed": fill_missed,
        },
        "stats": {
            "n_sam_masks": stats.n_masks,
            "unassigned_ratio": round(stats.unassigned_ratio, 4),
            "n_components_before_absorb": stats.n_components_before,
            "n_absorbed": stats.n_absorbed,
            "absorb_rounds": stats.absorb_rounds,
            "n_regions": stats.n_regions,
            "target_vertices": [p.target_vertices_min, p.target_vertices_max],
            "fill_missed": missed_doc,
        },
        "timing_s": {
            "sam": round(t_sam, 2),
            "fill_missed": round(t_missed, 2),
            "total": round(time.perf_counter() - t0, 2),
        },
    }
    return SegmentResult(image_path.stem, labels, regions, stats, meta)


def save_result(res: SegmentResult, out_dir: str | Path | None = None, *, preview_src=None) -> Path:
    """``data/out/<image_id>/`` 에 labels.npy, regions.json (+ 미리보기) 저장."""
    out = Path(out_dir) if out_dir else CFG.data_out_dir / res.image_id
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "labels.npy", res.labels)
    doc = {**res.meta, "regions": res.regions}
    (out / "regions.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    if preview_src is not None:
        save_preview(preview_src, res.labels, out / "segment_preview.png")
    return out


def save_preview(img_rgb: np.ndarray, labels: np.ndarray, path: Path) -> None:
    """원본 | 라벨 색칠 + 경계선. L1-6 육안 확인용.

    ``img_rgb`` 는 ``labels`` 크기에 맞춰 줄인다. 설정값(장변 길이)을 다시 읽지 않으므로
    segment_image 가 다른 해상도로 돌았어도 크기가 어긋나지 않는다.
    """
    import cv2
    from PIL import Image

    h, w = labels.shape
    img = img_rgb
    if img.shape[:2] != (h, w):
        shrink = img.shape[0] > h
        img = cv2.resize(
            img_rgb, (w, h), interpolation=cv2.INTER_AREA if shrink else cv2.INTER_LINEAR
        )
    rng = np.random.default_rng(0)
    pal = rng.integers(40, 230, size=(int(labels.max()) + 1, 3), dtype=np.uint8)
    col = pal[labels]
    edge = np.zeros(labels.shape, bool)
    edge[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    edge[:-1, :] |= labels[:-1, :] != labels[1:, :]
    col[edge] = 0
    blend = (0.45 * img + 0.55 * col).astype(np.uint8)
    blend[edge] = 0
    gap = np.full((img.shape[0], 8, 3), 255, np.uint8)
    Image.fromarray(np.hstack([img, gap, blend])).save(path)

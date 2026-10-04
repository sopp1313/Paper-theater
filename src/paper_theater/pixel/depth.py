"""깊이 추정 — Depth Anything V2 추론 → 경계 보존 업샘플 → depth.npz.

담당: 이윤교 · 작업 항목: L1-5 (L1-3, L1-11 포함)

출력 계약
--------
- float32, 작업 해상도(장변 1024). ``segment.py`` 라벨맵과 크기가 같다
- **[0, 1], 클수록 멀다.** 0 이 가장 가깝고 1 이 가장 멀다
- 이미지별 로그 시차 정규화 (1~99 백분위 클립). 이미지 간 비교는 불가능하다
- depth.npz 에는 'raw'(모델 원출력)도 들어 있다. 받는 쪽은 'depth' 만 쓰면 된다
- 불확실도는 요청했을 때만 잰다 (``estimate_depth(uncertainty=True)``, L4-1).
  재지 않았으면 0 으로 채우지 않고 저장하지 않는다. 쟀으면 depth.npz 의 'uncertainty'

왜 pipeline 을 안 쓰나
---------------------
transformers 의 depth-estimation pipeline 은 결과를 내부에서 bicubic 으로
원본 크기까지 키워서 준다. 그러면 업샘플 방식을 고를 수가 없다. 제안서 2.1 의
요지가 "균일 블러로 업샘플하면 깊이 경계가 뭉개지는데, 깊이 경계가 곧 시트
실루엣이자 가림 관계의 증거" 이므로, 모델의 저해상도 원출력을 직접 받아
업샘플을 우리가 한다.

업샘플 세 방식
-------------
guided_filter     본선. 원본 컬러를 guide 로 경계 보존
joint_bilateral   비교군 (L1-11). 같은 입력 인터페이스
naive_blur        ablation (L1-10). 1/4 다운·업샘플 블러. 경계 보존을 하지 않으면
                  깊이 경계가 얼마나 뭉개지는지 보이는 대조군이다. 옛 프로토타입은
                  남아 있지 않아 이 구현을 대조군 정의로 확정했다 (2주차)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

from paper_theater.config import CFG
from paper_theater.pixel.segment import resize_long_side

__all__ = [
    "UPSAMPLE_METHODS",
    "DepthResult",
    "apply_variant",
    "estimate_depth",
    "estimate_uncertainty",
    "infer_raw",
    "normalize_far",
    "region_depth_stats",
    "undo_variant",
    "upsample",
]

Method = Literal["guided_filter", "joint_bilateral", "naive_blur"]
UPSAMPLE_METHODS: tuple[str, ...] = ("guided_filter", "joint_bilateral", "naive_blur")


# ---------------------------------------------------------------------------
# 방향과 정규화
# ---------------------------------------------------------------------------


def normalize_far(
    raw: np.ndarray,
    *,
    raw_larger_is_near: bool | None = None,
    mode: str | None = None,
    clip: tuple[float, float] | None = None,
) -> np.ndarray:
    """원출력을 [0,1] "클수록 멀다" 로 바꾼다.

    mode="log" (기본)
        시차를 양수로 옮긴 뒤 -log 를 취하고, 백분위로 잘라 [0,1] 로 편다.
        거리 비율이 같은 간격이 된다 (2 m 와 4 m 사이 = 10 m 와 20 m 사이).
    mode="linear"
        값을 선형으로 뒤집는다. 가까운 물체 하나가 범위를 다 차지해 먼 쪽이
        뭉개진다. 비교용으로만 남긴다.

    역수(1/시차)는 쓰지 않는다. 상대 깊이에는 스케일·오프셋이 없어 역수를 취해도
    물리 깊이가 되지 않고, 이번엔 먼 쪽이 범위를 다 차지해 가까운 쪽이 뭉개진다.
    """
    p = CFG.pixel
    near = p.depth_raw_larger_is_near if raw_larger_is_near is None else raw_larger_is_near
    mode = p.depth_normalization if mode is None else mode
    lo_p, hi_p = p.depth_clip_percentile if clip is None else clip
    r = raw.astype(np.float64)
    span = float(r.max() - r.min())
    if span < 1e-12:
        return np.zeros(raw.shape, np.float32)

    if mode == "linear":
        far = -r if near else r
    elif mode == "log":
        # 시차를 (0, 1] 로 옮기고 바닥을 둔다. 방향이 반대인 모델이면 먼저 뒤집는다
        disp = r if near else (r.max() - r)
        disp = (disp - disp.min()) / span + 1e-3
        far = -np.log(disp)
    else:
        raise ValueError(f"모르는 정규화 '{mode}'. 'log' 또는 'linear'")

    lo, hi = np.percentile(far, [lo_p, hi_p])
    if hi - lo < 1e-12:
        lo, hi = far.min(), far.max()
    return np.clip((far - lo) / (hi - lo), 0.0, 1.0).astype(np.float32)


# ---------------------------------------------------------------------------
# 업샘플
# ---------------------------------------------------------------------------


def _guide01(img_rgb: np.ndarray) -> np.ndarray:
    return img_rgb.astype(np.float32) / 255.0


def guided_radius(low_h: int, guide_h: int) -> int:
    """업샘플 배율에 맞춘 guidedFilter 반경.

    config 값이 0 이면 자동. 반경이 배율보다 크면 키우는 것보다 뭉개는 게 많다.
    """
    r = CFG.pixel.guided_filter_radius
    return r if r > 0 else max(2, round(guide_h / max(low_h, 1)))


def upsample(
    low: np.ndarray,
    guide_rgb: np.ndarray,
    method: Method = "guided_filter",
) -> np.ndarray:
    """저해상도 깊이 ``low`` 를 ``guide_rgb`` 크기로 키운다. 입출력 모두 [0,1].

    세 방식 모두 입력 인터페이스가 같다 (L1-11 요구사항).
    """
    import cv2

    h, w = guide_rgb.shape[:2]
    p = CFG.pixel
    base = cv2.resize(low.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    if method == "guided_filter":
        out = cv2.ximgproc.guidedFilter(
            guide=_guide01(guide_rgb),
            src=base,
            radius=guided_radius(low.shape[0], h),
            eps=p.guided_filter_eps,
        )
    elif method == "joint_bilateral":
        out = cv2.ximgproc.jointBilateralFilter(
            _guide01(guide_rgb), base, p.jbu_diameter, p.jbu_sigma_color, p.jbu_sigma_space
        )
    elif method == "naive_blur":
        k = p.naive_downscale
        small = cv2.resize(base, (max(1, w // k), max(1, h // k)), interpolation=cv2.INTER_AREA)
        out = cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)
    else:
        raise ValueError(f"모르는 업샘플 방식 '{method}'. 있는 것: {UPSAMPLE_METHODS}")
    return np.clip(out, 0.0, 1.0).astype(np.float32)


def sharpness_stats(depth: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """업샘플 방식 비교용 간이 수치.

    edge      영역 경계 ±1 px 의 깊이 기울기 평균. **클수록 경계가 또렷하다**
    interior  경계에서 5 px 밖의 기울기 평균. 작을수록 평평하다
    ratio     edge / interior

    ratio 만 보면 안 된다. 전체를 뭉개도 내부가 더 많이 평평해져 ratio 가 오른다.
    실제로 naive 블러가 guided 와 같은 ratio 를 낸 적이 있다. edge 를 함께 본다.

    정식 지표는 관계 방향 정확도(L3-1)다. 이건 주석 전에 쓰는 대용이다.
    """
    import cv2

    gy, gx = np.gradient(depth.astype(np.float64))
    g = np.hypot(gx, gy)
    e = np.zeros(labels.shape, bool)
    e[:, :-1] |= labels[:, :-1] != labels[:, 1:]
    e[:-1, :] |= labels[:-1, :] != labels[1:, :]
    eu = e.astype(np.uint8)
    near = cv2.dilate(eu, np.ones((3, 3), np.uint8)).astype(bool)
    far = ~cv2.dilate(eu, np.ones((11, 11), np.uint8)).astype(bool)
    edge, interior = float(g[near].mean()), float(g[far].mean())
    return {"edge": edge, "interior": interior, "ratio": edge / max(interior, 1e-12)}


# ---------------------------------------------------------------------------
# 모델
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict[str, Any] = {}


def _model_source() -> str:
    """download_weights.py 가 받아둔 로컬 사본이 있으면 그걸, 없으면 허브 ID."""
    local = CFG.models_dir / CFG.models.depth_model_id.replace("/", "__")
    return str(local) if (local / "config.json").exists() else CFG.models.depth_model_id


def _load_model():
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    src = _model_source()
    if src not in _MODEL_CACHE:
        proc = AutoImageProcessor.from_pretrained(src)
        model = AutoModelForDepthEstimation.from_pretrained(src)
        model.to(CFG.resolve_device()).eval()
        _MODEL_CACHE[src] = (proc, model)
    return _MODEL_CACHE[src]


def infer_raw(img_rgb: np.ndarray) -> np.ndarray:
    """모델의 저해상도 원출력 (방향·스케일 가공 없음). float32 2D."""
    import torch
    from PIL import Image

    proc, model = _load_model()
    inputs = proc(images=Image.fromarray(img_rgb), return_tensors="pt")
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    with torch.no_grad():
        out = model(**inputs).predicted_depth
    return out.squeeze().float().cpu().numpy()


# ---------------------------------------------------------------------------
# 불확실도 — L4-1 (방식은 L2-1a 에서 tta_std 로 확정, docs/constants.md)
# ---------------------------------------------------------------------------


def _parse_gamma(name: str) -> float:
    """'gamma_<양수>' 꼴 이름에서 감마 값을 읽는다. 꼴이 다르면 ValueError."""
    try:
        gamma = float(name.split("_", 1)[1])
    except (IndexError, ValueError):
        raise ValueError(f"gamma 변환 이름은 'gamma_<양수>' 꼴이어야 한다: '{name}'") from None
    if not gamma > 0:
        raise ValueError(f"gamma 는 양수여야 한다: '{name}'")
    return gamma


def apply_variant(img_rgb: np.ndarray, name: str) -> np.ndarray:
    """입력 변환 하나를 사진에 적용한다 (uint8 H×W×3 → 같은 모양의 새 배열).

    - ``identity``    그대로
    - ``hflip``       좌우 반전. 추론 뒤 :func:`undo_variant` 로 되돌린다
    - ``gamma_<x>``   밝기 변환 ``255·(v/255)^x``. 기하가 안 바뀌어 되돌릴 것이 없다
    """
    if name == "identity":
        return img_rgb.copy()
    if name == "hflip":
        return np.ascontiguousarray(img_rgb[:, ::-1])
    if name.startswith("gamma_"):
        gamma = _parse_gamma(name)
        return np.clip(255.0 * (img_rgb / 255.0) ** gamma, 0, 255).astype(np.uint8)
    raise ValueError(f"모르는 입력 변환 '{name}'. 있는 것: identity, hflip, gamma_<x>")


def undo_variant(raw: np.ndarray, name: str) -> np.ndarray:
    """변환한 입력으로 얻은 원출력을 원래 화면 좌표로 되돌린다."""
    if name == "hflip":
        return np.ascontiguousarray(raw[:, ::-1])
    if name == "identity" or name.startswith("gamma_"):
        if name != "identity":
            _parse_gamma(name)
        return raw
    raise ValueError(f"모르는 입력 변환 '{name}'. 있는 것: identity, hflip, gamma_<x>")


def estimate_uncertainty(
    img_rgb: np.ndarray,
    *,
    method: Method = "guided_filter",
    base_raw: np.ndarray | None = None,
    variants: tuple[str, ...] | None = None,
) -> np.ndarray:
    """화소별 깊이 불확실도 (tta_std). float32 H×W, 0 이상. 클수록 못 믿는다.

    입력을 ``variants`` 로 조금씩 바꿔 추론하고, 변환을 되돌린 뒤 **정규화 · 업샘플까지
    거친** 깊이맵들의 화소별 표준편차다. 단위는 깊이와 같다 ([0, 1] 정규화 깊이).
    정규화가 이미지별 백분위라 변환마다 범위가 조금씩 달라지는데, 그 흔들림도
    불확실도에 넣는다 — 받는 쪽이 쓰는 것은 정규화된 깊이이기 때문이다.

    ``base_raw`` 는 ``identity`` 의 원출력이다. 이미 추론했으면 넘겨 한 번을 아낀다.
    """
    p = CFG.pixel
    if p.depth_uncertainty_method != "tta_std":
        raise NotImplementedError(
            f"구현된 불확실도 방식은 tta_std 뿐이다: '{p.depth_uncertainty_method}'"
        )
    variants = p.depth_uncertainty_variants if variants is None else variants
    if len(variants) < 2:
        raise ValueError(f"표준편차를 내려면 변환이 둘 이상이어야 한다: {variants}")
    depths = []
    for name in variants:
        if name == "identity" and base_raw is not None:
            raw = base_raw
        else:
            raw = undo_variant(infer_raw(apply_variant(img_rgb, name)), name)
        depths.append(upsample(normalize_far(raw), img_rgb, method))
    return np.std(np.stack(depths), axis=0).astype(np.float32)


# ---------------------------------------------------------------------------
# 한 장 처리
# ---------------------------------------------------------------------------


@dataclass
class DepthResult:
    image_id: str
    depth: np.ndarray
    image: np.ndarray
    raw: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)
    uncertainty: np.ndarray | None = None
    """화소별 불확실도 (:func:`estimate_uncertainty`). 재지 않았으면 ``None``."""


def direction_probe(raw: np.ndarray) -> dict[str, float]:
    """원출력의 위쪽 10% 행과 아래쪽 10% 행 평균 (L1-3 보조 확인).

    야외 사진은 보통 위가 하늘(멂), 아래가 땅(가까움)이다. 원출력이
    "클수록 가깝다" 면 top < bottom 이어야 한다. 실내나 근접 사진에선
    성립하지 않으니 **참고용**이다. 확정은 미리보기를 눈으로 보고 한다.
    """
    h = raw.shape[0]
    k = max(1, h // 10)
    return {"raw_top_mean": float(raw[:k].mean()), "raw_bottom_mean": float(raw[-k:].mean())}


def estimate_depth(
    image_path: str | Path, *, method: Method = "guided_filter", uncertainty: bool = False
) -> DepthResult:
    """사진 한 장의 깊이. ``uncertainty=True`` 면 불확실도도 잰다 (추론이 변환 수만큼 는다)."""
    from PIL import Image

    image_path = Path(image_path)
    t0 = time.perf_counter()
    orig = np.asarray(Image.open(image_path).convert("RGB"))
    img = resize_long_side(orig)
    t1 = time.perf_counter()
    raw = infer_raw(img)
    t_inf = time.perf_counter() - t1
    low = normalize_far(raw)
    depth = upsample(low, img, method)
    p = CFG.pixel
    uncertainty_map = None
    uncertainty_time_s = None
    if uncertainty:
        uncertainty_start_s = time.perf_counter()
        uncertainty_map = estimate_uncertainty(img, method=method, base_raw=raw)
        uncertainty_time_s = time.perf_counter() - uncertainty_start_s
    meta = {
        "image_id": image_path.stem,
        "source": image_path.as_posix(),
        "original_size": [int(orig.shape[1]), int(orig.shape[0])],
        "work_size": [int(img.shape[1]), int(img.shape[0])],
        "raw_size": [int(raw.shape[1]), int(raw.shape[0])],
        "contract": {
            "dtype": "float32",
            "range": [0.0, 1.0],
            "direction": "클수록 멀다",
            "normalization": f"이미지별 {p.depth_normalization}, 백분위 {list(p.depth_clip_percentile)} 클립. 이미지 간 비교 불가",
            "uncertainty": (
                None
                if uncertainty_map is None
                else "float32, 0 이상, 깊이와 같은 단위. 클수록 못 믿는다 (depth.npz 키 'uncertainty')"
            ),
        },
        "params": {
            "model": CFG.models.depth_model_id,
            "model_source": _model_source(),
            "raw_larger_is_near": p.depth_raw_larger_is_near,
            "normalization": p.depth_normalization,
            "clip_percentile": list(p.depth_clip_percentile),
            "upsample": method,
            "guided_filter_radius": guided_radius(raw.shape[0], img.shape[0]),
            "guided_filter_radius_auto": p.guided_filter_radius == 0,
            "guided_filter_eps": p.guided_filter_eps,
            "device": CFG.resolve_device(),
        },
        "direction_probe": direction_probe(raw),
        "timing_s": {"inference": round(t_inf, 2), "total": round(time.perf_counter() - t0, 2)},
    }
    if uncertainty_map is not None:
        meta["params"]["uncertainty_method"] = p.depth_uncertainty_method
        meta["params"]["uncertainty_variants"] = list(p.depth_uncertainty_variants)
        meta["uncertainty_stats"] = {
            "median": round(float(np.median(uncertainty_map)), 5),
            "p90": round(float(np.percentile(uncertainty_map, 90)), 5),
            "max": round(float(uncertainty_map.max()), 5),
        }
        meta["timing_s"]["uncertainty"] = round(uncertainty_time_s, 2)
    return DepthResult(image_path.stem, depth, img, raw, meta, uncertainty_map)


def save_depth(
    res: DepthResult, out_dir: str | Path, *, regions: list[dict[str, Any]] | None = None
) -> Path:
    """depth.npz · depth.json 저장. ``regions`` 가 있으면 depth.json 의 "regions" 에 넣는다."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # raw 는 모델 원출력(저해상도, 가공 없음). 정규화를 바꿔 다시 돌릴 때와
    # L2-1a 불확실도 실험에 쓴다. 받는 쪽은 'depth' 키만 보면 된다.
    arrays = {"depth": res.depth, "raw": res.raw.astype(np.float32)}
    if res.uncertainty is not None:
        # 재지 않았으면 키를 넣지 않는다. 0 으로 채우면 "쟀고 0 이다" 로 읽힌다
        arrays["uncertainty"] = res.uncertainty.astype(np.float32)
    np.savez_compressed(out / "depth.npz", **arrays)
    doc = dict(res.meta)
    if regions is not None:
        doc["regions"] = regions
        doc["regions_labels"] = "labels.npy"
    (out / "depth.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return out


def region_depth_stats(labels: np.ndarray, depth: np.ndarray) -> list[dict[str, Any]]:
    """영역별 깊이 통계. depth.json 의 "regions" 에 들어간다.

    regions.json 은 segment 단계의 파일이라 여기서 고치지 않는다
    (README: 각 단계는 자기 파일만 쓰고, 앞 단계 파일은 읽기만 한다).
    """
    from paper_theater.pixel.segment import region_meta

    if labels.shape != depth.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    keys = ("depth_median", "depth_p10", "depth_p90", "depth_range")
    return [{"id": r["id"], **{k: r[k] for k in keys}} for r in region_meta(labels, depth=depth)]


def save_preview(res: DepthResult, path: Path, extra: dict[str, np.ndarray] | None = None) -> None:
    """원본 | 깊이(밝을수록 멂) [| 비교 방식들]. L1-3 육안 확인용."""
    from PIL import Image, ImageDraw

    def gray(d):
        return np.repeat((d * 255).astype(np.uint8)[:, :, None], 3, axis=2)

    panels = [("image", res.image), (res.meta["params"]["upsample"], gray(res.depth))]
    for name, d in (extra or {}).items():
        panels.append((name, gray(d)))
    if res.uncertainty is not None:
        # 값이 작아 그대로 그리면 새까맣다. 99 백분위를 흰색으로 맞추고 그 값을 적는다 (L2-2)
        white_level = max(float(np.percentile(res.uncertainty, 99)), 1e-6)
        panels.append(
            (
                f"uncertainty (white = {white_level:.3f})",
                gray(np.clip(res.uncertainty / white_level, 0, 1)),
            )
        )
    h = res.image.shape[0]
    gap = np.full((h, 8, 3), 255, np.uint8)
    row = []
    for i, (name, im) in enumerate(panels):
        tile = Image.fromarray(im)
        ImageDraw.Draw(tile).text((8, 8), name, fill=(255, 0, 0))
        row.append(np.asarray(tile))
        if i < len(panels) - 1:
            row.append(gap)
    Image.fromarray(np.hstack(row)).save(path)

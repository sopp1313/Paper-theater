"""깊이 추정 — Depth Anything V2 추론 → 경계 보존 업샘플 → depth.npz.

담당: 이윤교 · 작업 항목: L1-5 (L1-3, L1-11 포함)

출력 계약
--------
- float32, 작업 해상도(장변 1024). ``segment.py`` 라벨맵과 크기가 같다
- **[0, 1], 클수록 멀다.** 0 이 가장 가깝고 1 이 가장 멀다
- 이미지별 로그 시차 정규화 (1~99 백분위 클립). 이미지 간 비교는 불가능하다
- depth.npz 에는 'raw'(모델 원출력)도 들어 있다. 받는 쪽은 'depth' 만 쓰면 된다
- 불확실도는 아직 없다 (L2-1a). 0 으로 채우지 않고 저장하지 않는다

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
naive_blur        ablation (L1-10). 1/4 다운·업샘플 블러. **기존 프로토타입을
                  옮겨오기 전까지의 대용**이다. 프로토타입과 같은지 확인할 것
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
    "attach_depth_to_regions",
    "estimate_depth",
    "infer_raw",
    "normalize_far",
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
            radius=p.guided_filter_radius,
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
# 한 장 처리
# ---------------------------------------------------------------------------


@dataclass
class DepthResult:
    image_id: str
    depth: np.ndarray
    image: np.ndarray
    raw: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)


def direction_probe(raw: np.ndarray) -> dict[str, float]:
    """원출력의 위쪽 10% 행과 아래쪽 10% 행 평균 (L1-3 보조 확인).

    야외 사진은 보통 위가 하늘(멂), 아래가 땅(가까움)이다. 원출력이
    "클수록 가깝다" 면 top < bottom 이어야 한다. 실내나 근접 사진에선
    성립하지 않으니 **참고용**이다. 확정은 미리보기를 눈으로 보고 한다.
    """
    h = raw.shape[0]
    k = max(1, h // 10)
    return {"raw_top_mean": float(raw[:k].mean()), "raw_bottom_mean": float(raw[-k:].mean())}


def estimate_depth(image_path: str | Path, *, method: Method = "guided_filter") -> DepthResult:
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
            "uncertainty": None,
        },
        "params": {
            "model": CFG.models.depth_model_id,
            "model_source": _model_source(),
            "raw_larger_is_near": p.depth_raw_larger_is_near,
            "normalization": p.depth_normalization,
            "clip_percentile": list(p.depth_clip_percentile),
            "upsample": method,
            "guided_filter_radius": p.guided_filter_radius,
            "guided_filter_eps": p.guided_filter_eps,
            "device": CFG.resolve_device(),
        },
        "direction_probe": direction_probe(raw),
        "timing_s": {"inference": round(t_inf, 2), "total": round(time.perf_counter() - t0, 2)},
    }
    return DepthResult(image_path.stem, depth, img, raw, meta)


def save_depth(res: DepthResult, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # raw 는 모델 원출력(저해상도, 가공 없음). 정규화를 바꿔 다시 돌릴 때와
    # L2-1a 불확실도 실험에 쓴다. 받는 쪽은 'depth' 키만 보면 된다.
    np.savez_compressed(out / "depth.npz", depth=res.depth, raw=res.raw.astype(np.float32))
    (out / "depth.json").write_text(
        json.dumps(res.meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return out


def attach_depth_to_regions(out_dir: str | Path, depth: np.ndarray) -> int | None:
    """같은 폴더에 labels.npy·regions.json 이 있으면 영역별 깊이 통계를 붙인다.

    반환: 갱신한 영역 수. 파일이 없으면 None.
    """
    from paper_theater.pixel.segment import region_meta

    out = Path(out_dir)
    lab_p, reg_p = out / "labels.npy", out / "regions.json"
    if not (lab_p.exists() and reg_p.exists()):
        return None
    labels = np.load(lab_p)
    if labels.shape != depth.shape:
        raise ValueError(f"라벨맵 {labels.shape} 과 깊이맵 {depth.shape} 크기가 다르다")
    doc = json.loads(reg_p.read_text(encoding="utf-8"))
    stats = {r["id"]: r for r in region_meta(labels, depth=depth)}
    keys = ("depth_median", "depth_p10", "depth_p90", "depth_range")
    for r in doc["regions"]:
        r.update({k: stats[r["id"]][k] for k in keys})
    doc["depth_attached"] = True
    reg_p.write_text(
        json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return len(doc["regions"])


def save_preview(res: DepthResult, path: Path, extra: dict[str, np.ndarray] | None = None) -> None:
    """원본 | 깊이(밝을수록 멂) [| 비교 방식들]. L1-3 육안 확인용."""
    from PIL import Image, ImageDraw

    def gray(d):
        return np.repeat((d * 255).astype(np.uint8)[:, :, None], 3, axis=2)

    panels = [("image", res.image), (res.meta["params"]["upsample"], gray(res.depth))]
    for name, d in (extra or {}).items():
        panels.append((name, gray(d)))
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

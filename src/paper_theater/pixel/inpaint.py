"""인쇄 내용 생성 — LaMa 인페인팅, 화소별 채움 신뢰도, 쌍별 g* 이분 탐색.

담당: 이윤교 · 작업 항목: 4절

지금 있는 것은 화소별 채움 신뢰도(L4-3)다. 인페인팅(L4-2)은 아직 없다.
채움 신뢰도는 인페인팅 결과를 쓰지 않으므로 LaMa 없이 계산된다.

채움 신뢰도
-----------
    c(p) = exp(-d(p) / τ_c) · (1 - H(p))          (config.py PlacementSpec)

- ``d(p)``: p 에서 가장 가까운 영역 경계까지의 거리 [px]. 경계에 접한 화소는 0.
  band.py 와 같은 4-인접 경계, 등방 거리다.
- ``H(p)``: p 에 채워질 그림이 속한 영역의 질감 복잡도, [0, 1].
  p 에서 가장 가까운 경계 건너편 영역의 값이다. a 가 b 를 가릴 때 a 안쪽의 p 에는
  b 의 그림을 지어내서 채우므로, 믿을 수 있는 정도는 b 의 질감에 달려 있다.

상수 (2026-10-04)
- ``τ_c`` 는 1.44 mm 로 정해졌다 (``placement.fill_confidence_tau_c_mm``). px 로는
  ``CFG.fill_confidence_tau_c_px`` (작업 해상도에서 약 9.96 px) 를 쓴다.
- ``H`` 는 **임시 정의**다. 제안서에 정의가 없어 "영역 안쪽 평균 기울기 크기 ÷ 사진
  전체 기울기 크기의 99 백분위수" 로 잡았다. 정해지면 ``compute_region_texture`` 만
  바꾸면 된다.

경계가 가림 경계인지는 보지 않는다. 시그니처가 라벨맵만 받기 때문이고, 가리는
쪽이 아닌 화소의 값은 쓰이지 않는다 (채울 일이 없다).
상수는 paper_theater.config 에서 가져온다. 코드에 숫자를 직접 쓰지 않는다.
"""

from __future__ import annotations

import numpy as np

from paper_theater.config import CFG

__all__ = [
    "compute_boundary_distance",
    "compute_region_texture",
    "fill_confidence",
    "resolve_tau_c_px",
]


def _check_inputs(image: np.ndarray, labelmap: np.ndarray) -> None:
    """사진과 라벨맵의 모양 · 자료형을 검사한다. 맞지 않으면 ValueError."""
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"image 는 H×W×3 이어야 한다: shape={image.shape}")
    is_numeric = np.issubdtype(image.dtype, np.integer) or np.issubdtype(image.dtype, np.floating)
    if not is_numeric:
        raise ValueError(f"image 는 정수 또는 실수 배열이어야 한다: dtype={image.dtype}")
    if labelmap.ndim != 2 or not np.issubdtype(labelmap.dtype, np.integer):
        raise ValueError(
            f"labelmap 은 2 차원 정수 배열이어야 한다: shape={labelmap.shape}, dtype={labelmap.dtype}"
        )
    if image.shape[:2] != labelmap.shape:
        raise ValueError(f"사진 {image.shape[:2]} 과 라벨맵 {labelmap.shape} 크기가 다르다")


def resolve_tau_c_px(tau_c_px: float | None = None) -> float:
    """감쇠 상수 τ_c [px]. 인자를 주면 그 값, 안 주면 config 의 mm 값을 px 로 바꾼 값."""
    if tau_c_px is None:
        return CFG.fill_confidence_tau_c_px
    tau_px = float(tau_c_px)
    if not np.isfinite(tau_px) or tau_px <= 0:
        raise ValueError(f"τ_c 는 양수여야 한다: {tau_c_px}")
    return tau_px


def compute_boundary_distance(labelmap: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """화소마다 (가장 가까운 영역 경계까지 거리 [px], 그 경계 건너편 영역 id).

    경계 화소는 4-인접 이웃 중 라벨이 다른 것이 있는 화소다 (거리 0).
    영역이 하나뿐이라 경계가 없으면 거리는 전부 inf, 건너편 id 는 전부 -1 이다.
    """
    from scipy import ndimage

    label_map = np.asarray(labelmap)
    across = np.full(label_map.shape, -1, dtype=np.int64)
    diff_h = label_map[:, :-1] != label_map[:, 1:]
    diff_v = label_map[:-1, :] != label_map[1:, :]
    across[:, :-1][diff_h] = label_map[:, 1:][diff_h]
    across[:, 1:][diff_h] = label_map[:, :-1][diff_h]
    across[:-1, :][diff_v] = label_map[1:, :][diff_v]
    across[1:, :][diff_v] = label_map[:-1, :][diff_v]

    boundary = np.zeros(label_map.shape, dtype=bool)
    boundary[:, :-1] |= diff_h
    boundary[:, 1:] |= diff_h
    boundary[:-1, :] |= diff_v
    boundary[1:, :] |= diff_v
    if not boundary.any():
        return np.full(label_map.shape, np.inf, dtype=np.float32), across

    dist_px, (rows, cols) = ndimage.distance_transform_edt(~boundary, return_indices=True)
    return dist_px.astype(np.float32), across[rows, cols]


def compute_region_texture(image: np.ndarray, labelmap: np.ndarray) -> dict[int, float]:
    """영역 id → 질감 복잡도 H ∈ [0, 1]. **임시 정의** (모듈 설명 참고).

    영역 안쪽(경계 화소 제외) 기울기 크기의 평균을 사진 전체 기울기 크기의
    ``fill_texture_ref_percentile`` 백분위수로 나눈다. 경계 화소를 빼는 것은
    영역 사이의 윤곽선이 질감으로 세어지지 않게 하려는 것이다. 안쪽 화소가 없는
    영역은 전체 화소로 잰다.
    """
    import cv2

    _check_inputs(image, labelmap)
    gray = np.asarray(image, dtype=np.float32).mean(axis=2)
    grad = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    grad_ref = float(np.percentile(grad, CFG.pixel.fill_texture_ref_percentile))

    dist_px, _ = compute_boundary_distance(labelmap)
    interior = dist_px > 0
    ids, inverse = np.unique(labelmap, return_inverse=True)
    inverse = inverse.reshape(labelmap.shape)
    num_regions = ids.size
    sum_in = np.bincount(inverse[interior], weights=grad[interior], minlength=num_regions)
    cnt_in = np.bincount(inverse[interior], minlength=num_regions)
    sum_all = np.bincount(inverse.ravel(), weights=grad.ravel(), minlength=num_regions)
    cnt_all = np.bincount(inverse.ravel(), minlength=num_regions)
    grad_mean = np.where(cnt_in > 0, sum_in / np.maximum(cnt_in, 1), sum_all / cnt_all)
    texture = np.zeros(num_regions) if grad_ref <= 0 else np.clip(grad_mean / grad_ref, 0.0, 1.0)
    return {int(i): float(v) for i, v in zip(ids, texture, strict=True)}


def fill_confidence(
    image: np.ndarray,
    labelmap: np.ndarray,
    *,
    tau_c_px: float | None = None,
    band_px: float | None = None,
) -> np.ndarray:
    """화소별 채움 신뢰도 맵 ``c(p) = exp(-d(p)/τ_c) · (1 - H(p))``.

    입력
        image: 작업 해상도의 원본 사진 (H×W×3, RGB). uint8 이 기본이고 실수 배열도
            받는다. 질감은 사진 전체 기준으로 정규화하므로 값 범위와 무관하다. 고치지 않는다.
        labelmap: 영역 라벨맵 (정수 H×W, L1-6 출력 계약). 고치지 않는다.
        tau_c_px: 감쇠 상수 [px]. 안 주면 config 의 mm 값을 px 로 바꿔 쓴다
            (``CFG.fill_confidence_tau_c_px``).
        band_px: 채울 수 있는 띠의 폭 [px]. 경계에서 이보다 먼 화소는 NaN 이다.
            안 주면 최대 띠 폭 ``CFG.max_exposure_band_px`` 를 쓴다.

    출력
        ``c_map``: float32 H×W. 화소마다 "여기를 인페인팅으로 채웠을 때 믿을 수 있는
        정도" 다. 1 이 가장 믿을 만하고 0 이 가장 못 믿는다. **띠 바깥은 NaN** 이다.

    보장
        - 모양은 ``labelmap`` 과 같다. NaN 이 아닌 값은 [0, 1] 안이다.
        - 경계에서 ``band_px`` 보다 먼 화소는 NaN 이다. 어떤 간격으로 쌓아도 드러나지
          않아 채울 일이 없는 자리이고, "신뢰도 0" 과 구분하려는 것이다. 평균을 낼
          때는 ``np.nanmean`` 을 쓰거나 ``np.isfinite`` 로 걸러야 한다.
        - 영역이 하나뿐이면 (경계가 없으면) 전 화소 NaN 이다. 채울 곳이 없다.
        - 입력 배열은 바뀌지 않는다.
        - 경계에서 멀어질수록 작아진다 (같은 건너편 영역 기준).

    오류
        ValueError: ``image`` 가 H×W×3 이 아니거나 숫자형(정수 · 실수)이 아닐 때,
            ``labelmap`` 이 2 차원 정수 배열이 아닐 때, 둘의 H×W 가 다를 때,
            ``tau_c_px`` 가 양수가 아닐 때, ``band_px`` 가 음수일 때.
    """
    _check_inputs(image, labelmap)
    tau_px = resolve_tau_c_px(tau_c_px)
    band_px = CFG.max_exposure_band_px if band_px is None else float(band_px)
    if not band_px >= 0:
        raise ValueError(f"띠 폭은 음수일 수 없다: {band_px}")
    dist_px, other = compute_boundary_distance(labelmap)
    if not np.isfinite(dist_px).any():
        return np.full(labelmap.shape, np.nan, np.float32)

    texture = compute_region_texture(image, labelmap)
    ids = np.fromiter(texture.keys(), dtype=np.int64)
    values = np.fromiter(texture.values(), dtype=np.float64)
    h = values[np.searchsorted(ids, other)]
    c = np.clip(np.exp(-dist_px.astype(np.float64) / tau_px) * (1.0 - h), 0.0, 1.0)
    c[dist_px > band_px] = np.nan
    return c.astype(np.float32)

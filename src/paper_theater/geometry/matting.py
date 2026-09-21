"""마스크 -> trimap -> 알파 매팅 -> 알파 임계."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

# pymatting 의 closed-form 매팅은 마스크 크기에 비례해 느려진다.
# 경계띠 폭(px)은 상수 정본(config.py)이 생기면 그쪽으로 옮긴다.
TRIMAP_BAND_PX = 8
ALPHA_THRESHOLD = 0.5


def make_trimap(mask: np.ndarray, band: int = TRIMAP_BAND_PX) -> np.ndarray:
    """이진 마스크(H×W, bool)에서 trimap(float64: 0 배경 / 0.5 미정 / 1 전경)을 만든다."""
    mask = mask.astype(bool)
    fg = ndimage.binary_erosion(mask, iterations=band)
    bg = ~ndimage.binary_dilation(mask, iterations=band)
    trimap = np.full(mask.shape, 0.5, dtype=np.float64)
    trimap[fg] = 1.0
    trimap[bg] = 0.0
    return trimap


def estimate_alpha(image: np.ndarray, trimap: np.ndarray) -> np.ndarray:
    """image(H×W×3, float64 0..1)와 trimap 으로 알파(H×W, 0..1)를 추정한다."""
    from pymatting import estimate_alpha_cf

    return np.clip(estimate_alpha_cf(image, trimap), 0.0, 1.0)


def threshold_alpha(alpha: np.ndarray, threshold: float = ALPHA_THRESHOLD) -> np.ndarray:
    """알파를 임계값으로 다시 이진화한다."""
    return alpha >= threshold

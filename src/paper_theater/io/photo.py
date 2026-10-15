"""원본 사진 읽기 — ``data/raw/<id>`` 를 작업 해상도로 (J5-1 · J5-2 스크립트가 같이 쓴다)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from paper_theater.config import CFG

__all__ = ["PHOTO_EXTS", "load_photo"]

PHOTO_EXTS = (".jpg", ".jpeg", ".png")


def load_photo(
    image_id: str, shape: tuple[int, int], raw_dir: str | Path | None = None
) -> np.ndarray:
    """``<raw_dir>/<id>`` 사진을 장변 맞춤 (``segment.resize_long_side``) RGB uint8 로.

    ``raw_dir`` 기본값은 ``CFG.data_raw_dir``. 사진이 없으면 FileNotFoundError,
    줄인 크기가 라벨맵 ``shape`` 와 다르면 ValueError.
    """
    from PIL import Image

    from paper_theater.pixel.segment import resize_long_side

    raw = CFG.data_raw_dir if raw_dir is None else Path(raw_dir)
    for ext in PHOTO_EXTS:
        path = raw / f"{image_id}{ext}"
        if path.is_file():
            break
    else:
        raise FileNotFoundError(f"{raw} 에 {image_id} 사진이 없다")
    with Image.open(path) as im:
        rgb = np.asarray(im.convert("RGB"))
    img = resize_long_side(rgb)
    if img.shape[:2] != tuple(shape):
        raise ValueError(f"{image_id}: 사진 {img.shape[:2]} ≠ 라벨맵 {tuple(shape)}")
    return img

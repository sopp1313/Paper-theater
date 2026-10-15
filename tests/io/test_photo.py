"""io.photo.load_photo: 원본 사진을 작업 해상도로 읽는다."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.config import CFG
from paper_theater.io.photo import load_photo

pytest.importorskip("PIL")
pytest.importorskip("cv2")

from PIL import Image


def write_png(path, h: int, w: int) -> None:
    Image.fromarray(np.full((h, w, 3), 128, np.uint8)).save(path)


def test_resizes_long_side_and_checks_shape(tmp_path):
    L = CFG.output.long_side_px
    write_png(tmp_path / "x.png", L // 4, L // 2)  # 장변이 L 로 두 배 커진다
    img = load_photo("x", (L // 2, L), raw_dir=tmp_path)
    assert img.shape == (L // 2, L, 3) and img.dtype == np.uint8
    with pytest.raises(ValueError, match="라벨맵"):
        load_photo("x", (L // 2 + 1, L), raw_dir=tmp_path)


def test_missing_photo(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_photo("nope", (1, 1), raw_dir=tmp_path)

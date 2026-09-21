"""J1-10: 더미 마스크 -> trimap -> 매팅 -> 알파 임계 -> potrace -> SVG 관통 확인."""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET

import numpy as np

from paper_theater.geometry.matting import estimate_alpha, make_trimap, threshold_alpha
from paper_theater.geometry.vectorize import mask_to_svg

SIZE = 96


def dummy_mask() -> np.ndarray:
    yy, xx = np.mgrid[:SIZE, :SIZE]
    return (yy - SIZE / 2) ** 2 + (xx - SIZE / 2) ** 2 <= 30**2


def dummy_image(mask: np.ndarray) -> np.ndarray:
    """전경은 밝은 주황, 배경은 짙은 파랑 + 약한 잡음. 매팅이 분리할 수 있게 색을 다르게 한다."""
    rng = np.random.default_rng(0)
    img = np.empty((SIZE, SIZE, 3))
    img[mask] = (0.9, 0.5, 0.1)
    img[~mask] = (0.1, 0.2, 0.6)
    return np.clip(img + rng.normal(0, 0.02, img.shape), 0, 1)


def test_trimap_has_three_regions():
    tri = make_trimap(dummy_mask())
    assert set(np.unique(tri)) == {0.0, 0.5, 1.0}


def test_full_toolchain_produces_svg(tmp_path):
    mask = dummy_mask()
    tri = make_trimap(mask)
    alpha = estimate_alpha(dummy_image(mask), tri)
    assert alpha.shape == mask.shape
    assert 0.0 <= alpha.min() and alpha.max() <= 1.0

    binary = threshold_alpha(alpha)
    iou = (binary & mask).sum() / (binary | mask).sum()
    assert iou > 0.95

    svg = mask_to_svg(binary)
    out = tmp_path / "circle.svg"
    out.write_text(svg, encoding="utf-8")

    root = ET.parse(out).getroot()  # 올바른 XML 인지
    path = root.find("{http://www.w3.org/2000/svg}path")
    assert path is not None and path.get("d", "").startswith("M")

    # 전경(원)을 추적했는지: 배경을 추적하면 이미지 테두리(0, SIZE)가 경로에 들어간다.
    # 베지어 제어점은 곡선 밖으로 조금 나가므로 여유를 둔다.
    nums = [float(n) for n in re.findall(r"-?\d+\.\d+", path.get("d"))]
    assert min(nums) > 2 and max(nums) < SIZE - 2

"""fill_confidence 인터페이스 스텁 (C-2). 실물(L4-3)이 와도 깨지면 안 되는 것만 단언한다."""

from __future__ import annotations

import numpy as np
import pytest

from paper_theater.pixel.inpaint import fill_confidence

H, W = 12, 16


def test_fill_confidence_contract():
    """출력 계약: 모양, 자료형, 값 범위를 지키고 입력을 바꾸지 않는다."""
    image = np.zeros((H, W, 3), np.uint8)
    labels = np.zeros((H, W), np.int32)
    image_before, labels_before = image.copy(), labels.copy()
    c = fill_confidence(image, labels)
    assert c.shape == (H, W)
    assert c.dtype == np.float32
    assert np.isfinite(c).all()
    assert c.min() >= 0.0 and c.max() <= 1.0
    assert np.array_equal(image, image_before)
    assert np.array_equal(labels, labels_before)


def test_fill_confidence_stub_is_all_ones():
    """더미 동작: 전 화소 1.0 을 돌려준다."""
    c = fill_confidence(np.zeros((H, W, 3), np.uint8), np.zeros((H, W), np.int32))
    assert (c == 1.0).all()  # 더미 동작. 실물(L4-3)이 오면 이 테스트는 지운다


def test_fill_confidence_accepts_float_image():
    """실수 사진도 받는다."""
    labels = np.zeros((H, W), np.int32)
    c = fill_confidence(np.zeros((H, W, 3), np.float32), labels)  # uint8 이 아니어도 받는다
    assert c.shape == (H, W) and c.dtype == np.float32


def test_fill_confidence_rejects_bad_input():
    """모양이나 자료형이 맞지 않으면 ValueError 를 낸다."""
    image = np.zeros((H, W, 3), np.uint8)
    labels = np.zeros((H, W), np.int32)
    with pytest.raises(ValueError):
        fill_confidence(image[:, :, 0], labels)  # H×W×3 이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image, labels[:-1])  # 크기가 다르다
    with pytest.raises(ValueError):
        fill_confidence(image, labels.astype(np.float32))  # 정수 라벨맵이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image.astype(str), labels)  # 숫자형 사진이 아니다
    with pytest.raises(ValueError):
        fill_confidence(image.astype(bool), labels)  # bool 도 받지 않는다

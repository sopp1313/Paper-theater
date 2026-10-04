"""인쇄 내용 생성 — LaMa 인페인팅, 화소별 채움 신뢰도, 쌍별 g* 이분 탐색.

담당: 이윤교 · 작업 항목: 4절

지금 있는 것은 ``fill_confidence`` **인터페이스 스텁** 하나다 (4~6주차 체크리스트 C-2).
인페인팅(L4-2)과 채움 신뢰도 실물(L4-3)은 4주차에 채운다.
상수는 paper_theater.config 에서 가져온다. 코드에 숫자를 직접 쓰지 않는다.
"""

from __future__ import annotations

import numpy as np

__all__ = ["fill_confidence"]


def fill_confidence(image: np.ndarray, labelmap: np.ndarray) -> np.ndarray:
    """화소별 채움 신뢰도 맵. 지금은 **스텁** — 전 화소 1.

    실물(L4-3)이 오기 전에 깊이 배치 쪽(J4-4, 최악 노출 결함 면적)이 호출할 수 있게
    시그니처만 고정해 둔 것이다. 실물이 와도 ``fill_confidence(image, labelmap) -> c_map``
    시그니처와 아래 보장 · 오류 조건은 유지한다.

    입력
        image: 작업 해상도의 원본 사진 (H×W×3, RGB). uint8 이 기본이고 실수 배열도
            받는다. 고치지 않는다.
        labelmap: 영역 라벨맵 (정수 H×W, L1-6 출력 계약). 고치지 않는다.

    출력
        ``c_map``: float32 H×W. 화소마다 "여기를 인페인팅으로 채웠을 때 믿을 수 있는
        정도" 다. 1 이 가장 믿을 만하고 0 이 가장 못 믿는다.

    보장
        - 모양은 ``labelmap`` 과 같고 값은 [0, 1] 안이다. NaN 이 없다.
        - 입력 배열은 바뀌지 않는다.

    오류
        ValueError: ``image`` 가 H×W×3 이 아니거나 숫자형(정수 · 실수)이 아닐 때,
            ``labelmap`` 이 2 차원 정수 배열이 아닐 때, 둘의 H×W 가 다를 때.

    더미 동작
        전 화소 ``c = 1`` (C-2 표). 실물은 가림 경계에서 멀어질수록 감쇠한다
        (감쇠 상수 ``CFG.placement.fill_confidence_tau_c``, J3-10 값).
    """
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
    return np.ones(labelmap.shape, np.float32)

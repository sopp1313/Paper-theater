"""기준 마커 — 인쇄물에 ArUco 를 그리고, 사진에서 찾아 mm 평면으로 편다.

담당: 정아람 · 쓰는 곳: :mod:`.geom_specimen`, :mod:`.parallax`

인쇄할 때 마커 네 모서리의 mm 좌표를 알고 있으므로, 사진에서 찾은 모서리 화소와 짝지으면
그 평면의 호모그래피가 나온다. 사진 전체를 그 평면의 mm 격자로 다시 그리면 (정사영) 길이를
mm 로 바로 잴 수 있다. **마커가 놓인 평면만** 정확히 펴진다 — 다른 깊이의 종이는 시차만큼
어긋나 보이고, 노출 띠 측정은 바로 그 어긋남을 잰다.

좌표는 종이 왼쪽 위가 원점, x 는 오른쪽, y 는 아래 [mm] 다.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

__all__ = [
    "ARUCO_DICT",
    "Marker",
    "Rectified",
    "detect_corners",
    "draw_marker",
    "plane_homography",
    "read_gray",
    "rectify",
]

ARUCO_DICT = "DICT_4X4_50"
"""마커 사전. 4×4 비트라 모듈이 커서 작게 인쇄해도 잘 찾는다."""


@dataclass(frozen=True)
class Marker:
    """인쇄물 위 마커 하나. (x_mm, y_mm) 은 왼쪽 위 모서리, size_mm 는 검은 테두리 포함 한 변."""

    id: int
    x_mm: float
    y_mm: float
    size_mm: float

    def corners_mm(self) -> np.ndarray:
        """네 모서리 [4, 2] mm. OpenCV 가 돌려주는 순서 (왼쪽 위부터 시계 방향) 와 같다."""
        x, y, s = self.x_mm, self.y_mm, self.size_mm
        return np.array([[x, y], [x + s, y], [x + s, y + s], [x, y + s]], float)


@dataclass(frozen=True)
class Rectified:
    image: np.ndarray
    """mm 격자로 편 사진. 화소 (r, c) 의 중심이 ((c + 0.5)/ppm, (r + 0.5)/ppm) mm."""
    px_per_mm: float
    homography: np.ndarray
    """사진 화소 → 평면 mm (3×3)."""
    marker_ids: tuple[int, ...]
    reproj_mm: float
    """마커 모서리 재투영 오차 RMS [mm]. 종이가 휘었거나 마커를 잘못 찾으면 커진다."""


def read_gray(path) -> np.ndarray:
    """사진을 회색 uint8 로 읽는다. EXIF 방향을 따른다.

    ``cv2.imread`` 는 Windows 에서 한글이 든 경로를 못 읽어 PIL 로 연다.
    """
    from PIL import Image, ImageOps

    with Image.open(path) as im:
        return np.asarray(ImageOps.exif_transpose(im).convert("L"))


def _dictionary():
    import cv2

    return cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, ARUCO_DICT))


def draw_marker(canvas: np.ndarray, marker: Marker, px_per_mm: float) -> None:
    """canvas (H×W 또는 H×W×3 uint8) 에 마커를 제자리에 그린다. 흰 여백은 부르는 쪽이 비워 둔다."""
    import cv2

    side = round(marker.size_mm * px_per_mm)
    img = cv2.aruco.generateImageMarker(_dictionary(), int(marker.id), side)
    r0 = round(marker.y_mm * px_per_mm)
    c0 = round(marker.x_mm * px_per_mm)
    if canvas.ndim == 3:
        img = np.repeat(img[:, :, None], canvas.shape[2], axis=2)
    canvas[r0 : r0 + side, c0 : c0 + side] = img


def detect_corners(image: np.ndarray) -> dict[int, np.ndarray]:
    """사진에서 찾은 마커 id → 모서리 화소 [4, 2] (x, y). 못 찾으면 빈 dict."""
    import cv2

    gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    corners, ids, _ = cv2.aruco.ArucoDetector(_dictionary(), params).detectMarkers(gray)
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2).astype(float) for i, c in zip(ids.ravel(), corners)}


def plane_homography(
    found: Mapping[int, np.ndarray], markers: Mapping[int, Marker], *, need: int = 4
) -> tuple[np.ndarray, tuple[int, ...], float]:
    """찾은 모서리와 인쇄 좌표로 사진 화소 → mm 호모그래피. (H, 쓴 id, 재투영 RMS mm).

    ``markers`` 에 있는 id 만 쓴다. ``need`` 개보다 적게 찾으면 ValueError.
    """
    import cv2

    ids = tuple(sorted(i for i in found if i in markers))
    if len(ids) < need:
        raise ValueError(
            f"마커 {need}개가 필요한데 {len(ids)}개 찾음 (찾은 id {sorted(found)}, 필요 id {sorted(markers)})"
        )
    src = np.concatenate([found[i] for i in ids])
    dst = np.concatenate([markers[i].corners_mm() for i in ids])
    H, _ = cv2.findHomography(src, dst, 0)
    if H is None:
        raise ValueError("호모그래피를 구하지 못했다")
    proj = cv2.perspectiveTransform(src[None], H)[0]
    rms = float(np.sqrt(np.mean(np.sum((proj - dst) ** 2, axis=1))))
    return H, ids, rms


def rectify(
    image: np.ndarray,
    markers: Mapping[int, Marker],
    size_mm: tuple[float, float],
    px_per_mm: float = 10.0,
    *,
    need: int = 4,
) -> Rectified:
    """사진을 마커 평면의 mm 격자 (가로 × 세로 = ``size_mm``) 로 편다.

    오류: 마커가 ``need`` 개보다 적으면 ValueError (:func:`plane_homography`).
    """
    import cv2

    found = detect_corners(image)
    H, ids, rms = plane_homography(found, markers, need=need)
    w = round(size_mm[0] * px_per_mm)
    h = round(size_mm[1] * px_per_mm)
    # mm → 출력 화소: 화소 중심이 (c + 0.5)/ppm 이 되게 반 화소 민다
    S = np.array([[px_per_mm, 0, -0.5], [0, px_per_mm, -0.5], [0, 0, 1]], float)
    out = cv2.warpPerspective(image, S @ H, (w, h), flags=cv2.INTER_LINEAR)
    return Rectified(out, float(px_per_mm), H, ids, rms)

"""평면 호모그래피에서 카메라 위치를 구하고, 그 자리에서 보이는 노출 띠 폭을 원근 그대로 계산한다.

E4 축소 예비 측정 (사전등록 E4 변경 기록 2026-12-01) 용. 각도를 정해 두지 않고 손으로 찍은 사진마다
뒤 시트 마커로 카메라 위치 (뒤 시트 평면 mm 좌표, 높이 Z_c) 를 구한다. 주점은 사진 가운데, 화소는
정사각형, 초점거리는 주어진 값으로 둔다 (정면에 가까운 사진은 호모그래피만으로 초점거리를 가를 수 없다).

앞 시트 가장자리 x_e 가 뒤 시트에서 g 위에 있을 때, 카메라 (X_c, Z_c) 에서 그 가장자리를 지나는 광선은
뒤 시트에서 가장자리보다 ``g · (X_c − x_e) / (Z_c − g)`` 만큼 왼쪽에 닿고, 그 폭이 드러나는 띠다 (카메라가
오른쪽이면 +). 카메라가 멀어
Z_c ≫ g 이면 ``g · tanθ`` (θ = 가장자리에서 본 카메라의 가로 각) 와 같다.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class CameraPose:
    x_mm: float
    y_mm: float
    z_mm: float
    """뒤 시트 위 높이 (> 0)."""

    def theta_deg(self, edge_x_mm: float) -> float:
        """가장자리 x_e 에서 본 카메라의 가로 각. 오른쪽 +."""
        return math.degrees(math.atan2(self.x_mm - edge_x_mm, self.z_mm))


def camera_pose(
    H_img_to_mm: np.ndarray, image_shape: tuple[int, int], focal_px: float
) -> CameraPose:
    """사진 화소 → 평면 mm 호모그래피 (``aruco.plane_homography``) 에서 카메라 위치.

    ``image_shape``: (높이, 너비). 주점은 가운데로 둔다.
    """
    h, w = image_shape[:2]
    H = np.linalg.inv(np.asarray(H_img_to_mm, float))
    T = np.array([[1.0, 0.0, -w / 2], [0.0, 1.0, -h / 2], [0.0, 0.0, 1.0]])
    B = np.diag([1 / focal_px, 1 / focal_px, 1.0]) @ T @ H
    lam = 1 / np.linalg.norm(B[:, 0])
    r1, r2, t = B[:, 0] * lam, B[:, 1] * lam, B[:, 2] * lam
    if t[2] < 0:  # 평면이 카메라 앞에 오게
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack([r1, r2, np.cross(r1, r2)])
    c = -R.T @ t
    return CameraPose(float(c[0]), float(c[1]), abs(float(c[2])))


def perspective_band_mm(g_mm: float, pose: CameraPose, edge_x_mm: float) -> float:
    """카메라 ``pose`` 에서 본 노출 띠 폭 [mm]. 오른쪽에서 보면 +."""
    if pose.z_mm <= g_mm:
        raise ValueError(f"카메라 높이 {pose.z_mm:.1f} mm 가 간격 {g_mm} mm 이하")
    return g_mm * (pose.x_mm - edge_x_mm) / (pose.z_mm - g_mm)

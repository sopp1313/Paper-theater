from __future__ import annotations

import math

import numpy as np
import pytest

from paper_theater.measure.camera_pose import (
    CameraPose,
    camera_pose,
    perspective_band_mm,
)

F = 3100.0
SHAPE = (3024, 4032)


def look_at(c: np.ndarray, target: np.ndarray) -> np.ndarray:
    """카메라 c 가 target 을 보는 회전 (행 = 카메라 축, 평면 좌표계 x 오른쪽 · y 아래 · z 뒤 시트 위)."""
    zc = target - c
    zc /= np.linalg.norm(zc)
    xc = np.cross(zc, [0.0, 1.0, 0.0])
    xc /= np.linalg.norm(xc)
    yc = np.cross(zc, xc)
    return np.stack([xc, yc, zc])


def project(c: np.ndarray, R: np.ndarray, pts: np.ndarray) -> np.ndarray:
    cam = (pts - c) @ R.T
    h, w = SHAPE
    return np.column_stack(
        [F * cam[:, 0] / cam[:, 2] + w / 2, F * cam[:, 1] / cam[:, 2] + h / 2]
    )


def homography_img_to_mm(c: np.ndarray) -> np.ndarray:
    cv2 = pytest.importorskip("cv2")
    R = look_at(c, np.array([105.0, 110.0, 0.0]))
    plane = np.array([[45, 65], [165, 65], [165, 155], [45, 155], [100, 100]], float)
    img = project(c, R, np.column_stack([plane, np.zeros(len(plane))]))
    H, _ = cv2.findHomography(img, plane, 0)
    return H


@pytest.mark.parametrize(
    "c", [(250.0, 150.0, 280.0), (100.0, 130.0, 270.0), (60.0, 90.0, 400.0)]
)
def test_camera_pose_recovers_position(c):
    pose = camera_pose(homography_img_to_mm(np.array(c)), SHAPE, F)
    assert (pose.x_mm, pose.y_mm, pose.z_mm) == pytest.approx(c, abs=0.5)


def test_perspective_band_matches_ray_through_edge():
    pose = CameraPose(250.0, 150.0, 280.0)
    g, x_e = 4.0, 30.0
    band = perspective_band_mm(g, pose, x_e)
    # 카메라에서 (x_e, g) 를 지나는 광선이 z = 0 에 닿는 x
    t = pose.z_mm / (pose.z_mm - g)
    x_hit = pose.x_mm + t * (x_e - pose.x_mm)
    assert band == pytest.approx(x_e - x_hit)
    assert band > 0


def test_perspective_band_far_camera_is_g_tan_theta():
    pose = CameraPose(30.0 + 1e6 * math.tan(math.radians(30)), 0.0, 1e6)
    assert perspective_band_mm(6.0, pose, 30.0) == pytest.approx(
        6.0 * math.tan(math.radians(30)), rel=1e-4
    )
    assert pose.theta_deg(30.0) == pytest.approx(30.0)


def test_perspective_band_rejects_camera_below_gap():
    with pytest.raises(ValueError):
        perspective_band_mm(5.0, CameraPose(0.0, 0.0, 4.0), 30.0)

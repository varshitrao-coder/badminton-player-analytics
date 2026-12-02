"""Synthetic court calibration and keypoint generators shared by the tests."""

from __future__ import annotations

import numpy as np

from analytics.court import CourtCalibration
from analytics.pose import L_ANKLE, L_SHOULDER, R_ANKLE, R_SHOULDER, empty_keypoints

#: A plausible end-on broadcast view of the outer corners (far-left, far-right, near-right, near-left).
IMAGE_CORNERS = np.array([[520.0, 210.0], [760.0, 210.0], [1010.0, 660.0], [270.0, 660.0]])
BODY_HEIGHT_PX = 200.0


def make_calibration() -> CourtCalibration:
    return CourtCalibration.from_corners(IMAGE_CORNERS)


def keypoints_from_track(
    calib: CourtCalibration,
    court_xy: np.ndarray,
    lift_left: np.ndarray | None = None,
    lift_right: np.ndarray | None = None,
    stance_px: float = 20.0,
    noise_px: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """Build a ``(T, 17, 3)`` keypoint track whose ankle midpoint follows ``court_xy``.

    ``lift_*`` raise each ankle (pixels, upwards) above the ground point.
    Only shoulders and ankles are filled; other joints stay NaN.
    """
    t_len = len(court_xy)
    ground = calib.court_to_image(court_xy)
    lift_left = np.zeros(t_len) if lift_left is None else lift_left
    lift_right = np.zeros(t_len) if lift_right is None else lift_right
    kps = empty_keypoints(t_len, 1)[:, 0]
    kps[:, L_ANKLE, 0] = ground[:, 0] - stance_px / 2
    kps[:, R_ANKLE, 0] = ground[:, 0] + stance_px / 2
    kps[:, L_ANKLE, 1] = ground[:, 1] - lift_left
    kps[:, R_ANKLE, 1] = ground[:, 1] - lift_right
    kps[:, L_SHOULDER, 0] = ground[:, 0] - 15
    kps[:, R_SHOULDER, 0] = ground[:, 0] + 15
    kps[:, [L_SHOULDER, R_SHOULDER], 1] = ground[:, 1, None] - BODY_HEIGHT_PX
    joints = [L_ANKLE, R_ANKLE, L_SHOULDER, R_SHOULDER]
    if noise_px:
        rng = np.random.default_rng(seed)
        kps[:, joints, :2] += rng.normal(0.0, noise_px, size=(t_len, len(joints), 2))
    kps[:, joints, 2] = 0.9
    return kps


def straight_walk(start: tuple[float, float], end: tuple[float, float], speed: float, fps: float) -> np.ndarray:
    """Constant-speed straight line on the court, ``(T, 2)`` metres."""
    a, b = np.asarray(start, float), np.asarray(end, float)
    n = int(round(np.linalg.norm(b - a) / speed * fps)) + 1
    return a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)

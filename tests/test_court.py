import numpy as np
import pytest

from analytics.court import (
    COURT_CORNERS_M,
    COURT_LENGTH,
    COURT_WIDTH,
    NET_Y,
    CourtCalibration,
    court_half,
    court_line_segments,
    draw_court_overlay,
    draw_minimap,
    in_court,
)
from synthetic import IMAGE_CORNERS


def test_official_dimensions():
    assert (COURT_LENGTH, COURT_WIDTH, NET_Y) == pytest.approx((13.40, 6.10, 6.70))
    xs = sorted({round(x, 2) for seg in court_line_segments() for x, _ in seg})
    assert xs == [0.0, 0.46, 3.05, 5.64, 6.1]  # doubles, singles and centre lines
    ys = sorted({round(y, 2) for seg in court_line_segments() for _, y in seg})
    assert {0.76, 4.72, 8.68, 12.64} <= set(ys)  # long (doubles) and short service lines


def test_homography_maps_corners(calib):
    np.testing.assert_allclose(calib.image_to_court(IMAGE_CORNERS), COURT_CORNERS_M, atol=1e-6)
    np.testing.assert_allclose(calib.court_to_image(COURT_CORNERS_M), IMAGE_CORNERS, atol=1e-6)


def test_round_trip_and_nan(calib):
    rng = np.random.default_rng(1)
    pts = rng.uniform([0, 0], [COURT_WIDTH, COURT_LENGTH], size=(200, 2))
    np.testing.assert_allclose(calib.image_to_court(calib.court_to_image(pts)), pts, atol=1e-6)
    out = calib.image_to_court(np.array([[np.nan, np.nan], [640.0, 400.0]]))
    assert np.isnan(out[0]).all() and np.isfinite(out[1]).all()
    assert calib.image_to_court((640.0, 400.0)).shape == (2,)


def test_net_projects_between_baselines(calib):
    net_left = calib.court_to_image((0.0, NET_Y))
    assert IMAGE_CORNERS[0, 1] < net_left[1] < IMAGE_CORNERS[3, 1]


def test_save_load(calib, tmp_path):
    path = tmp_path / "corners.json"
    calib.save(path, video="clip.mp4")
    loaded = CourtCalibration.load(path)
    np.testing.assert_allclose(loaded.image_to_court_h, calib.image_to_court_h)


def test_bad_corners():
    with pytest.raises(ValueError):
        CourtCalibration.from_corners([[0, 0], [1, 0], [1, 1]])


def test_near_far_and_in_court():
    assert court_half((3.0, 10.0)) == "near"
    assert court_half((3.0, 2.0)) == "far"
    assert in_court((-0.5, 14.0), margin_m=1.0)
    assert not in_court((-1.5, 6.0), margin_m=1.0)
    assert not in_court((np.nan, 1.0))


def test_drawing(calib):
    frame = np.zeros((720, 1280, 3), np.uint8)
    assert draw_court_overlay(frame, calib).any() and not frame.any()
    mini = draw_minimap({"near": (3.0, 10.0), "far": None}, px_per_m=20, margin_m=1.0)
    assert mini.shape == (round(15.4 * 20), round(8.1 * 20), 3)

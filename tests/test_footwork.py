import numpy as np
import pytest

from analytics.court import NET_Y
from analytics.footwork import (
    FootworkConfig,
    analyze_player,
    detect_split_steps,
    distance_covered,
    interpolate_gaps,
    recovery_times,
    speed_and_acceleration,
    zone_times,
)
from synthetic import keypoints_from_track, straight_walk

FPS = 30.0


def test_straight_walk_distance_and_speed(calib):
    track = straight_walk((1.0, 8.0), (1.0, 12.0), speed=2.0, fps=FPS)
    res = analyze_player(keypoints_from_track(calib, track), calib, FPS, "near")
    assert res.distance_m == pytest.approx(4.0, rel=0.01)
    assert np.nanmedian(res.speed) == pytest.approx(2.0, rel=0.01)
    assert np.nanmax(np.abs(res.accel)) < 0.5


def test_smoothing_suppresses_jitter(calib):
    track = straight_walk((1.0, 8.0), (4.0, 12.0), speed=2.5, fps=FPS)
    kps = keypoints_from_track(calib, track, noise_px=1.0, seed=3)
    smoothed = analyze_player(kps, calib, FPS, "near").distance_m
    raw = analyze_player(kps, calib, FPS, "near", FootworkConfig(smooth_window_s=0.0)).distance_m
    assert raw > smoothed
    assert smoothed == pytest.approx(5.0, rel=0.08)


def test_diagonal_distance_kinematics():
    xy = np.stack([np.linspace(0, 3, 61), np.linspace(0, 4, 61)], axis=1)
    assert distance_covered(xy) == pytest.approx(5.0)
    speed, _ = speed_and_acceleration(xy, fps=12.0)  # 60 steps of 1/12 m -> 1 m/s
    assert np.allclose(speed, 1.0)


def test_zone_times_sum_to_total():
    rng = np.random.default_rng(0)
    xy = rng.uniform([0, 0], [6.1, 13.4], size=(900, 2))
    xy[::17] = np.nan
    zones = zone_times(xy, FPS, (2.0, 4.0))
    assert sum(zones.values()) == pytest.approx(900 / FPS)
    assert zones["untracked"] == pytest.approx(len(xy[::17]) / FPS)


def test_zone_assignment_by_net_distance():
    xy = np.array([[3.0, NET_Y + 1.0], [3.0, NET_Y - 3.0], [3.0, NET_Y + 6.0]])
    zones = zone_times(xy, 1.0, (2.0, 4.0))
    assert zones == {"front": 1.0, "mid": 1.0, "rear": 1.0, "untracked": 0.0}


def test_interpolate_gaps_respects_max_gap():
    x = np.array([0.0, np.nan, np.nan, 3.0, np.nan, np.nan, np.nan, np.nan, 8.0])
    out = interpolate_gaps(x, max_gap=2)
    np.testing.assert_allclose(out[:4], [0, 1, 2, 3])
    assert np.isnan(out[4:8]).all()


def _hop(n: int, center: int, frames: int, height: float) -> np.ndarray:
    lift = np.zeros(n)
    phase = np.arange(frames + 1) / frames
    lift[center - frames // 2 : center - frames // 2 + frames + 1] = height * np.sin(np.pi * phase)
    return lift


def test_split_step_fires_on_hop(calib):
    n = 120
    track = np.tile([3.0, 10.0], (n, 1))
    lift = _hop(n, center=60, frames=6, height=14.0)
    kps = keypoints_from_track(calib, track, lift, lift.copy(), noise_px=0.3)
    events = detect_split_steps(kps, FPS)
    assert len(events) == 1
    assert abs(events[0].peak - 60) <= 1
    assert events[0].lift_ratio == pytest.approx(14.0 / 200.0, rel=0.25)


def test_split_step_silent_on_steady_movement(calib):
    n = 240
    track = straight_walk((1.0, 7.5), (5.0, 12.5), speed=1.8, fps=FPS)[:n]
    phase = 2 * np.pi * 1.6 * np.arange(len(track)) / FPS  # 1.6 strides per second
    left, right = 18 * np.clip(np.sin(phase), 0, None), 18 * np.clip(-np.sin(phase), 0, None)
    kps = keypoints_from_track(calib, track, left, right, noise_px=0.3)
    assert detect_split_steps(kps, FPS) == []


def test_split_step_linked_to_opponent_hit(calib):
    n = 200
    track = np.tile([3.0, 10.0], (n, 1))
    lift = _hop(n, 60, 6, 14.0) + _hop(n, 150, 6, 14.0)
    kps = keypoints_from_track(calib, track, lift, lift.copy())
    events = detect_split_steps(kps, FPS, opponent_hits=[66])
    assert [e.opponent_hit for e in events] == [66]  # the hop at 150 is not near a hit


def test_recovery_times():
    fps = 10.0
    xy = np.zeros((40, 2))
    xy[10:15, 0] = 2.0  # away from base after hit at 10, back at 15
    xy[25:, 0] = 3.0  # never returns after hit at 25
    out = recovery_times(xy, [10, 25], fps, base_m=(0.0, 0.0), radius_m=0.5)
    assert out == [0.5, None]

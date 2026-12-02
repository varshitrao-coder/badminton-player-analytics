"""Footwork and movement metrics from ankle keypoints on the calibrated court plane.

Pipeline for one player (``kps``: ``(T, 17, 3)`` pixel keypoints):

1. foot point = midpoint of the two ankles (either ankle if only one is confident);
2. project to court metres via the homography;
3. fill short gaps (linear) and smooth (Savitzky-Golay);
4. derive distance, speed, acceleration, coverage heatmap and zone times;
5. detect split steps from the *image-space* vertical ankle motion;
6. optionally, recovery-to-base time after each of the player's own hits.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.signal import savgol_filter

from analytics.court import COURT_LENGTH, COURT_WIDTH, NET_Y, CourtCalibration
from analytics.pose import L_ANKLE, L_SHOULDER, R_ANKLE, R_SHOULDER

ZONES = ("front", "mid", "rear")


@dataclass(frozen=True)
class FootworkConfig:
    """Tunable parameters. Defaults assume 25-60 fps broadcast or academy footage."""

    min_kp_score: float = 0.3
    max_gap_s: float = 0.5
    smooth_window_s: float = 0.25
    heatmap_cell_m: float = 0.25
    heatmap_margin_m: float = 1.0
    #: Distances from the net (m) separating front|mid and mid|rear. Default: thirds of a half.
    zone_bounds_m: tuple[float, float] = (NET_Y / 3, 2 * NET_Y / 3)
    #: Split step: both ankles must rise by at least this fraction of body height.
    split_lift_ratio: float = 0.025
    split_min_s: float = 0.06
    split_max_s: float = 0.45
    #: Half-width of the window used to estimate the local ground line.
    split_window_s: float = 0.5
    #: min(lift_left, lift_right) / max(...) must exceed this (rejects running gait).
    split_symmetry: float = 0.5
    #: A split step is linked to an opponent hit if its peak falls in [hit - before, hit + after].
    split_hit_before_s: float = 0.6
    split_hit_after_s: float = 0.15
    recovery_radius_m: float = 0.6


@dataclass(frozen=True)
class SplitStep:
    """One detected split step (frame indices are inclusive)."""

    start: int
    peak: int
    end: int
    lift_ratio: float  # peak lift / body height
    widening_ratio: float  # ankle separation after landing / before take-off
    opponent_hit: int | None = None


@dataclass
class FootworkResult:
    """All per-player outputs of :func:`analyze_player`."""

    role: str
    fps: float
    court_xy: np.ndarray  # (T, 2) smoothed foot position, metres
    speed: np.ndarray  # (T,) m/s
    accel: np.ndarray  # (T,) m/s^2, tangential (d|v|/dt)
    distance_m: float
    heatmap: np.ndarray  # (nx, ny) seconds spent per cell
    heatmap_edges: tuple[np.ndarray, np.ndarray]
    zone_seconds: dict[str, float]
    split_steps: list[SplitStep] = field(default_factory=list)
    base_m: tuple[float, float] | None = None
    recovery_s: list[float | None] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.court_xy) / self.fps


# --------------------------------------------------------------------------- positions


def foot_position_image(kps: np.ndarray, min_score: float = 0.3) -> np.ndarray:
    """Ankle midpoint per frame in pixels, ``(T, 2)``; NaN where no ankle is confident."""
    ankles = kps[:, [L_ANKLE, R_ANKLE], :]  # (T, 2, 3)
    valid = np.isfinite(ankles).all(axis=-1) & (np.nan_to_num(ankles[..., 2], nan=0.0) >= min_score)
    xy = np.where(valid[..., None], ankles[..., :2], np.nan)
    with np.errstate(invalid="ignore"):
        counts = valid.sum(axis=1, keepdims=True)
        mean = np.nansum(xy, axis=1) / np.where(counts == 0, np.nan, counts)
    return mean


def interpolate_gaps(xy: np.ndarray, max_gap: int) -> np.ndarray:
    """Linearly fill interior NaN runs of at most ``max_gap`` frames (works on ``(T,)`` or ``(T, D)``)."""
    out = np.array(xy, dtype=np.float64, copy=True)
    flat = out.reshape(len(out), -1)
    missing = ~np.isfinite(flat).all(axis=1)
    t = 0
    while t < len(missing):
        if not missing[t]:
            t += 1
            continue
        start = t
        while t < len(missing) and missing[t]:
            t += 1
        end = t  # first finite index after the run
        if 0 < start and end < len(missing) and end - start <= max_gap:
            w = np.linspace(0.0, 1.0, end - start + 2)[1:-1, None]
            flat[start:end] = (1 - w) * flat[start - 1] + w * flat[end]
    return out


def _finite_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return ``[start, end)`` index pairs of consecutive True values."""
    padded = np.concatenate([[False], mask, [False]])
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)))
    return list(zip(edges[::2], edges[1::2]))


def smooth_track(xy: np.ndarray, fps: float, window_s: float) -> np.ndarray:
    """Savitzky-Golay smoothing (order 2) applied independently to each finite segment."""
    win = max(5, int(round(window_s * fps)) | 1)  # odd, >= 5
    out = np.array(xy, dtype=np.float64, copy=True)
    for start, end in _finite_runs(np.isfinite(out.reshape(len(out), -1)).all(axis=1)):
        if end - start >= win:
            out[start:end] = savgol_filter(out[start:end], win, polyorder=2, axis=0)
    return out


# --------------------------------------------------------------------------- kinematics


def distance_covered(xy: np.ndarray) -> float:
    """Path length in metres: sum of ``||p_t - p_{t-1}||`` over consecutive finite frames."""
    steps = np.linalg.norm(np.diff(xy, axis=0), axis=1)
    return float(np.nansum(steps))


def speed_and_acceleration(xy: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Speed ``|v|`` (m/s) and tangential acceleration ``d|v|/dt`` (m/s^2) via central differences."""
    speed = np.full(len(xy), np.nan)
    accel = np.full(len(xy), np.nan)
    for start, end in _finite_runs(np.isfinite(xy).all(axis=1)):
        if end - start < 3:
            continue
        vel = np.gradient(xy[start:end], 1.0 / fps, axis=0)
        speed[start:end] = np.linalg.norm(vel, axis=1)
        accel[start:end] = np.gradient(speed[start:end], 1.0 / fps)
    return speed, accel


def coverage_heatmap(
    xy: np.ndarray, fps: float, cell_m: float = 0.25, margin_m: float = 1.0
) -> tuple[np.ndarray, tuple[np.ndarray, np.ndarray]]:
    """2D histogram of time (seconds) spent in each ``cell_m`` square of the court."""
    x_edges = np.arange(-margin_m, COURT_WIDTH + margin_m + 1e-9, cell_m)
    y_edges = np.arange(-margin_m, COURT_LENGTH + margin_m + 1e-9, cell_m)
    pts = xy[np.isfinite(xy).all(axis=1)]
    hist, _, _ = np.histogram2d(pts[:, 0], pts[:, 1], bins=(x_edges, y_edges))
    return hist / fps, (x_edges, y_edges)


def zone_labels(xy: np.ndarray, bounds_m: tuple[float, float]) -> np.ndarray:
    """Per-frame zone label by distance from the net: front / mid / rear / untracked."""
    d = np.abs(xy[:, 1] - NET_Y)
    labels = np.full(len(xy), "untracked", dtype=object)
    ok = np.isfinite(xy).all(axis=1)
    labels[ok & (d < bounds_m[0])] = "front"
    labels[ok & (d >= bounds_m[0]) & (d < bounds_m[1])] = "mid"
    labels[ok & (d >= bounds_m[1])] = "rear"
    return labels


def zone_times(xy: np.ndarray, fps: float, bounds_m: tuple[float, float]) -> dict[str, float]:
    """Seconds spent per zone; the values always sum to ``T / fps``."""
    labels = zone_labels(xy, bounds_m)
    return {z: float(np.sum(labels == z)) / fps for z in (*ZONES, "untracked")}


# --------------------------------------------------------------------------- split step


def body_height_px(kps: np.ndarray, min_score: float = 0.3) -> float:
    """Median shoulder-midpoint -> ankle-midpoint distance in pixels (player scale)."""
    pts = kps[:, [L_SHOULDER, R_SHOULDER, L_ANKLE, R_ANKLE], :]
    ok = np.isfinite(pts).all(axis=-1).all(axis=-1) & (np.nan_to_num(pts[..., 2], nan=0.0) >= min_score).all(axis=-1)
    if not ok.any():
        return float("nan")
    shoulders = pts[ok, :2, :2].mean(axis=1)
    ankles = pts[ok, 2:, :2].mean(axis=1)
    return float(np.median(np.linalg.norm(ankles - shoulders, axis=1)))


def ground_lift(y: np.ndarray, half_window: int) -> np.ndarray:
    """Height (pixels) of an ankle above its local ground line.

    Image ``y`` grows downwards, so a planted foot is a local *maximum* of ``y``.
    For each frame the lowest points in the preceding and following
    ``half_window`` frames are joined by a straight line - the local ground line -
    and lift is how far the ankle sits above it. Interpolating between two
    contacts (rather than taking a rolling max) makes the estimate unbiased
    when the player drifts towards or away from the camera.
    """
    lift = np.full(len(y), np.nan)
    for t in range(half_window, len(y) - half_window):
        pre, post = y[t - half_window : t], y[t + 1 : t + half_window + 1]
        if not (np.isfinite(pre).all() and np.isfinite(post).all() and np.isfinite(y[t])):
            continue
        t0 = t - half_window + int(np.argmax(pre))
        t1 = t + 1 + int(np.argmax(post))
        base = y[t0] + (y[t1] - y[t0]) * (t - t0) / (t1 - t0)
        lift[t] = max(0.0, base - y[t])
    return lift


def detect_split_steps(
    kps: np.ndarray,
    fps: float,
    cfg: FootworkConfig = FootworkConfig(),
    opponent_hits: Sequence[int] | None = None,
) -> list[SplitStep]:
    """Detect split steps: short, simultaneous, symmetric two-footed hops.

    A frame is a hop candidate when *both* ankles are lifted by at least
    ``split_lift_ratio * body_height`` and the two lifts are similar
    (``min/max >= split_symmetry``). Walking or running lifts one foot at a time
    (or both very asymmetrically), so it does not qualify. Candidate runs lasting
    between ``split_min_s`` and ``split_max_s`` become events. The stance
    ``widening_ratio`` (ankle separation after landing vs. before take-off) is
    reported for each event as a quality indicator.

    If ``opponent_hits`` is given, only hops whose peak falls within
    ``[hit - split_hit_before_s, hit + split_hit_after_s]`` of an opponent hit are
    kept, and that hit frame is attached to the event.
    """
    scale = body_height_px(kps, cfg.min_kp_score)
    if not np.isfinite(scale) or scale <= 0:
        return []
    max_gap = int(round(0.1 * fps))
    ankles = kps[:, [L_ANKLE, R_ANKLE], :].copy()
    ankles[np.nan_to_num(ankles[..., 2], nan=0.0) < cfg.min_kp_score] = np.nan
    ankle_xy = interpolate_gaps(ankles[..., :2].reshape(len(kps), 4), max_gap).reshape(-1, 2, 2)

    half_window = max(2, int(round(cfg.split_window_s * fps)))
    lifts = np.stack([ground_lift(ankle_xy[:, i, 1], half_window) for i in range(2)], axis=1) / scale
    lo, hi = lifts.min(axis=1), lifts.max(axis=1)  # NaN if either ankle is unknown
    with np.errstate(invalid="ignore", divide="ignore"):
        candidate = (lo >= cfg.split_lift_ratio) & (lo / hi >= cfg.split_symmetry)

    separation = np.abs(ankle_xy[:, 0, 0] - ankle_xy[:, 1, 0]) / scale
    ctx = max(1, int(round(0.15 * fps)))
    hits = sorted(opponent_hits) if opponent_hits is not None else None
    events: list[SplitStep] = []
    for start, end in _finite_runs(candidate):
        duration = (end - start) / fps
        if not (cfg.split_min_s <= duration <= cfg.split_max_s):
            continue
        peak = start + int(np.argmax(lo[start:end]))
        before = _finite_median(separation[max(0, start - ctx) : start])
        after = _finite_median(separation[end : end + ctx])
        widening = after / before if before > 0 else float("nan")
        linked: int | None = None
        if hits is not None:
            near = [h for h in hits if h - cfg.split_hit_before_s * fps <= peak <= h + cfg.split_hit_after_s * fps]
            if not near:
                continue
            linked = int(min(near, key=lambda h: abs(h - peak)))
        events.append(SplitStep(int(start), int(peak), int(end - 1), float(lo[peak]), widening, linked))
    return events


def _finite_median(values: np.ndarray) -> float:
    finite = values[np.isfinite(values)]
    return float(np.median(finite)) if finite.size else float("nan")


# --------------------------------------------------------------------------- recovery


def recovery_times(
    xy: np.ndarray,
    own_hits: Sequence[int],
    fps: float,
    base_m: Sequence[float],
    radius_m: float = 0.6,
) -> list[float | None]:
    """Seconds from each of the player's own hits until the foot is back within ``radius_m`` of base.

    ``0.0`` means the player hit from inside the base circle. ``None`` means the
    player did not get back before their next hit (or the end of the clip).
    """
    hits = sorted(int(h) for h in own_hits)
    dist = np.linalg.norm(xy - np.asarray(base_m, dtype=np.float64), axis=1)
    out: list[float | None] = []
    for i, h in enumerate(hits):
        stop = hits[i + 1] if i + 1 < len(hits) else len(xy)
        window = dist[h:stop]
        inside = np.flatnonzero(np.nan_to_num(window, nan=np.inf) <= radius_m)
        out.append(float(inside[0]) / fps if inside.size else None)
    return out


# --------------------------------------------------------------------------- entry point


def analyze_player(
    kps: np.ndarray,
    calib: CourtCalibration,
    fps: float,
    role: str,
    cfg: FootworkConfig = FootworkConfig(),
    own_hits: Sequence[int] | None = None,
    opponent_hits: Sequence[int] | None = None,
    base_m: Sequence[float] | None = None,
) -> FootworkResult:
    """Compute all footwork metrics for one player's ``(T, 17, 3)`` keypoint track.

    Args:
        kps: pixel keypoints with scores, NaN where the player was not detected.
        calib: court homography.
        fps: video frame rate.
        role: ``"near"`` or ``"far"`` (used for labelling only).
        cfg: thresholds and smoothing parameters.
        own_hits: frames where this player struck the shuttle (enables recovery time).
        opponent_hits: frames where the opponent struck (gates split-step detection).
        base_m: base position for recovery; defaults to the player's median position.
    """
    foot_px = foot_position_image(kps, cfg.min_kp_score)
    raw_m = calib.image_to_court(foot_px)
    filled = interpolate_gaps(raw_m, int(round(cfg.max_gap_s * fps)))
    xy = smooth_track(filled, fps, cfg.smooth_window_s)

    speed, accel = speed_and_acceleration(xy, fps)
    heatmap, edges = coverage_heatmap(xy, fps, cfg.heatmap_cell_m, cfg.heatmap_margin_m)
    tracked = xy[np.isfinite(xy).all(axis=1)]

    base: tuple[float, float] | None = None
    if base_m is not None:
        base = (float(base_m[0]), float(base_m[1]))
    elif len(tracked):
        med = np.median(tracked, axis=0)
        base = (float(med[0]), float(med[1]))
    recovery = recovery_times(xy, own_hits, fps, base, cfg.recovery_radius_m) if own_hits and base else []

    return FootworkResult(
        role=role,
        fps=fps,
        court_xy=xy,
        speed=speed,
        accel=accel,
        distance_m=distance_covered(xy),
        heatmap=heatmap,
        heatmap_edges=edges,
        zone_seconds=zone_times(xy, fps, cfg.zone_bounds_m),
        split_steps=detect_split_steps(kps, fps, cfg, opponent_hits),
        base_m=base,
        recovery_s=recovery,
    )

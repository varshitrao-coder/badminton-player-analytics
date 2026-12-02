"""Badminton court model, homography calibration and drawing helpers.

Court coordinate frame (metres), as seen from the main (broadcast / end-on) camera:

* origin at the **far-left** outer corner,
* ``+x`` runs across the court (0 -> 6.10 m, doubles width),
* ``+y`` runs towards the camera (0 -> 13.40 m),
* the net sits at ``y = 6.70``; ``y > 6.70`` is the **near** half.

Dimensions follow the BWF Laws of Badminton (Law 1, Court and court equipment).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Mapping, Sequence

import cv2
import numpy as np

COURT_LENGTH = 13.40
COURT_WIDTH = 6.10  # doubles
SINGLES_WIDTH = 5.18
NET_Y = COURT_LENGTH / 2
SHORT_SERVICE_FROM_NET = 1.98
LONG_SERVICE_DOUBLES_FROM_BACK = 0.76
SINGLES_INSET = (COURT_WIDTH - SINGLES_WIDTH) / 2  # 0.46 m
CENTRE_X = COURT_WIDTH / 2

Role = Literal["near", "far"]
ROLES: tuple[Role, Role] = ("near", "far")

#: Order in which the four outer (doubles) corners must be supplied.
CORNER_ORDER = ("far_left", "far_right", "near_right", "near_left")
COURT_CORNERS_M = np.array(
    [[0.0, 0.0], [COURT_WIDTH, 0.0], [COURT_WIDTH, COURT_LENGTH], [0.0, COURT_LENGTH]]
)

#: Per-player drawing colours (BGR for OpenCV).
ROLE_COLORS_BGR: dict[str, tuple[int, int, int]] = {"near": (224, 125, 37), "far": (48, 114, 244)}

Point = tuple[float, float]
Segment = tuple[Point, Point]


def court_line_segments() -> list[Segment]:
    """Return every painted court line as a segment in court metres (net excluded)."""
    w, length = COURT_WIDTH, COURT_LENGTH
    s0, s1 = SINGLES_INSET, w - SINGLES_INSET
    far_short, near_short = NET_Y - SHORT_SERVICE_FROM_NET, NET_Y + SHORT_SERVICE_FROM_NET
    far_long, near_long = LONG_SERVICE_DOUBLES_FROM_BACK, length - LONG_SERVICE_DOUBLES_FROM_BACK
    return [
        ((0, 0), (w, 0)),  # far back boundary
        ((0, length), (w, length)),  # near back boundary
        ((0, 0), (0, length)),  # doubles side lines
        ((w, 0), (w, length)),
        ((s0, 0), (s0, length)),  # singles side lines
        ((s1, 0), (s1, length)),
        ((0, far_short), (w, far_short)),  # short service lines
        ((0, near_short), (w, near_short)),
        ((0, far_long), (w, far_long)),  # doubles long service lines
        ((0, near_long), (w, near_long)),
        ((CENTRE_X, 0), (CENTRE_X, far_short)),  # centre lines
        ((CENTRE_X, near_short), (CENTRE_X, length)),
    ]


NET_SEGMENT: Segment = ((0.0, NET_Y), (COURT_WIDTH, NET_Y))


def _apply_homography(h: np.ndarray, points: np.ndarray | Sequence[float]) -> np.ndarray:
    """Apply a 3x3 homography to ``(..., 2)`` points; NaN inputs stay NaN."""
    arr = np.asarray(points, dtype=np.float64)
    flat = arr.reshape(-1, 2)
    out = np.full_like(flat, np.nan)
    ok = np.isfinite(flat).all(axis=1)
    if ok.any():
        out[ok] = cv2.perspectiveTransform(flat[ok].reshape(-1, 1, 2), h).reshape(-1, 2)
    return out.reshape(arr.shape)


@dataclass(frozen=True)
class CourtCalibration:
    """Planar homography between image pixels and court metres.

    Attributes:
        image_to_court_h: 3x3 matrix mapping homogeneous pixel coords to court metres.
        image_points: the pixel correspondences used to fit it, shape ``(N, 2)``.
    """

    image_to_court_h: np.ndarray
    image_points: np.ndarray

    @classmethod
    def from_corners(cls, image_points: Sequence[Sequence[float]] | np.ndarray) -> CourtCalibration:
        """Fit from the four outer corners given in :data:`CORNER_ORDER`."""
        pts = np.asarray(image_points, dtype=np.float64)
        if pts.shape != (4, 2):
            raise ValueError(f"expected 4 corners with shape (4, 2), got {pts.shape}")
        return cls.from_correspondences(pts, COURT_CORNERS_M)

    @classmethod
    def from_correspondences(
        cls, image_points: np.ndarray, court_points: np.ndarray
    ) -> CourtCalibration:
        """Fit from >= 4 arbitrary pixel <-> metre pairs (RANSAC when more than 4)."""
        img = np.asarray(image_points, dtype=np.float64).reshape(-1, 2)
        crt = np.asarray(court_points, dtype=np.float64).reshape(-1, 2)
        if len(img) < 4 or len(img) != len(crt):
            raise ValueError("need at least 4 matching image/court points")
        method = cv2.RANSAC if len(img) > 4 else 0
        h, _ = cv2.findHomography(img, crt, method)
        if h is None:
            raise ValueError("degenerate correspondences: homography could not be estimated")
        return cls(image_to_court_h=h, image_points=img)

    @property
    def court_to_image_h(self) -> np.ndarray:
        """Inverse homography (court metres -> pixels)."""
        return np.linalg.inv(self.image_to_court_h)

    def image_to_court(self, points: np.ndarray | Sequence[float]) -> np.ndarray:
        """Project pixel point(s) ``(..., 2)`` onto the court plane in metres."""
        return _apply_homography(self.image_to_court_h, points)

    def court_to_image(self, points: np.ndarray | Sequence[float]) -> np.ndarray:
        """Project court point(s) in metres ``(..., 2)`` into the image."""
        return _apply_homography(self.court_to_image_h, points)

    def save(self, path: str | Path, **metadata: object) -> None:
        """Write the corner points (plus optional metadata) as JSON."""
        payload = {"order": list(CORNER_ORDER), "image_points": self.image_points.tolist(), **metadata}
        Path(path).write_text(json.dumps(payload, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> CourtCalibration:
        """Load a corners JSON written by :meth:`save` or ``tools/pick_court_corners.py``."""
        data: Mapping[str, object] = json.loads(Path(path).read_text())
        return cls.from_corners(np.asarray(data["image_points"], dtype=np.float64))


def court_half(point_m: Sequence[float] | np.ndarray) -> Role:
    """Return ``"near"`` or ``"far"`` for a court-plane point (net line counts as near)."""
    return "near" if float(point_m[1]) >= NET_Y else "far"


def in_court(point_m: Sequence[float] | np.ndarray, margin_m: float = 1.0) -> bool:
    """True if a court-plane point lies inside the doubles court grown by ``margin_m``.

    A margin is needed because players regularly stand behind the back boundary.
    """
    x, y = float(point_m[0]), float(point_m[1])
    if not (np.isfinite(x) and np.isfinite(y)):
        return False
    return -margin_m <= x <= COURT_WIDTH + margin_m and -margin_m <= y <= COURT_LENGTH + margin_m


def draw_court_overlay(
    frame: np.ndarray,
    calib: CourtCalibration,
    color: tuple[int, int, int] = (0, 255, 255),
    net_color: tuple[int, int, int] = (255, 255, 255),
    thickness: int = 2,
) -> np.ndarray:
    """Draw the projected court lines (and net) on a copy of ``frame``.

    A homography maps straight lines to straight lines, so projecting segment
    endpoints is exact.
    """
    out = frame.copy()
    for segments, col in ((court_line_segments(), color), ([NET_SEGMENT], net_color)):
        for a, b in segments:
            pa, pb = calib.court_to_image(np.array([a, b], dtype=np.float64))
            cv2.line(out, _ipt(pa), _ipt(pb), col, thickness, cv2.LINE_AA)
    return out


def draw_minimap(
    positions_m: Mapping[str, Sequence[float] | np.ndarray | None],
    px_per_m: float = 24.0,
    margin_m: float = 1.0,
    trails_m: Mapping[str, np.ndarray] | None = None,
) -> np.ndarray:
    """Render a top-down court with player dots (and optional recent trails).

    Args:
        positions_m: role -> current court position in metres (``None``/NaN = hidden).
        px_per_m: render scale.
        margin_m: border drawn around the outer lines.
        trails_m: role -> ``(K, 2)`` recent positions drawn as a fading polyline.

    Returns:
        BGR image of size ``((L + 2m) * s, (W + 2m) * s)``.
    """
    w_px = int(round((COURT_WIDTH + 2 * margin_m) * px_per_m))
    h_px = int(round((COURT_LENGTH + 2 * margin_m) * px_per_m))
    img = np.full((h_px, w_px, 3), (60, 110, 50), dtype=np.uint8)

    def to_px(p: Sequence[float] | np.ndarray) -> tuple[int, int]:
        return _ipt(((p[0] + margin_m) * px_per_m, (p[1] + margin_m) * px_per_m))

    for a, b in court_line_segments():
        cv2.line(img, to_px(a), to_px(b), (255, 255, 255), 1, cv2.LINE_AA)
    cv2.line(img, to_px(NET_SEGMENT[0]), to_px(NET_SEGMENT[1]), (200, 200, 200), 2, cv2.LINE_AA)

    for role, trail in (trails_m or {}).items():
        pts = [to_px(p) for p in np.asarray(trail) if np.isfinite(p).all()]
        color = ROLE_COLORS_BGR.get(role, (0, 255, 255))
        for i in range(1, len(pts)):
            cv2.line(img, pts[i - 1], pts[i], color, 1, cv2.LINE_AA)
    for role, pos in positions_m.items():
        if pos is None or not np.isfinite(np.asarray(pos, dtype=float)).all():
            continue
        cv2.circle(img, to_px(pos), max(3, int(px_per_m * 0.2)), ROLE_COLORS_BGR.get(role, (0, 255, 255)), -1, cv2.LINE_AA)
        cv2.circle(img, to_px(pos), max(3, int(px_per_m * 0.2)), (255, 255, 255), 1, cv2.LINE_AA)
    return img


def _ipt(p: Sequence[float] | np.ndarray) -> tuple[int, int]:
    return int(round(float(p[0]))), int(round(float(p[1])))

"""Player detection + multi-object tracking, reduced to the two players on court.

Detection and tracking use Ultralytics YOLO with its built-in ByteTrack or
BoT-SORT trackers. Ultralytics is an *optional* dependency: everything except
:class:`PlayerTracker` (notably :class:`PlayerAssigner`) works without it.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np

from analytics.court import ROLES, CourtCalibration, Role, court_half, in_court

PERSON_CLASS_ID = 0  # COCO "person"


@dataclass(frozen=True)
class Detection:
    """A tracked person box in one frame (pixel ``xyxy``)."""

    track_id: int
    bbox: tuple[float, float, float, float]
    conf: float = 1.0

    @property
    def foot_point(self) -> tuple[float, float]:
        """Bottom-centre of the box: a cheap proxy for the ground contact point."""
        x1, _, x2, y2 = self.bbox
        return (x1 + x2) / 2, y2

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def _require_ultralytics() -> Any:
    try:
        from ultralytics import YOLO
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "Player detection needs the 'ultralytics' package. Install the full stack with "
            "`pip install -r requirements-full.txt`, or pass pre-computed keypoints "
            "(--keypoints) to run_pipeline.py to skip detection and pose."
        ) from exc
    return YOLO


class PlayerTracker:
    """Run YOLO person detection + ByteTrack/BoT-SORT over a video.

    Args:
        weights: YOLO weights name or path (downloaded by Ultralytics on first use).
        tracker: ``"bytetrack.yaml"`` or ``"botsort.yaml"`` (or a custom tracker YAML).
        conf: detection confidence threshold.
        imgsz: inference size; broadcast far-court players are small, so >= 960 helps.
        device: e.g. ``"cpu"``, ``"0"``; ``None`` lets Ultralytics choose.
    """

    def __init__(
        self,
        weights: str = "yolo11m.pt",
        tracker: str = "bytetrack.yaml",
        conf: float = 0.25,
        imgsz: int = 1280,
        device: str | None = None,
    ) -> None:
        self.model = _require_ultralytics()(weights)
        self.tracker = tracker
        self.conf = conf
        self.imgsz = imgsz
        self.device = device

    def track(
        self, video_path: str | Path, max_frames: int | None = None
    ) -> Iterator[tuple[int, np.ndarray, list[Detection]]]:
        """Yield ``(frame_index, frame_bgr, detections)`` for every frame of the video."""
        results = self.model.track(
            source=str(video_path),
            stream=True,
            persist=True,
            classes=[PERSON_CLASS_ID],
            tracker=self.tracker,
            conf=self.conf,
            imgsz=self.imgsz,
            device=self.device,
            verbose=False,
        )
        for idx, result in enumerate(results):
            if max_frames is not None and idx >= max_frames:
                break
            yield idx, result.orig_img, _parse_boxes(result.boxes)


def _parse_boxes(boxes: Any) -> list[Detection]:
    """Convert an Ultralytics ``Boxes`` object into :class:`Detection` objects."""
    if boxes is None or boxes.id is None:
        return []
    xyxy = boxes.xyxy.cpu().numpy()
    ids = boxes.id.int().cpu().tolist()
    confs = boxes.conf.cpu().numpy()
    return [
        Detection(track_id=int(i), bbox=tuple(float(v) for v in b), conf=float(c))
        for i, b, c in zip(ids, xyxy, confs)
    ]


class PlayerAssigner:
    """Select the two on-court players per frame and give them stable ``near``/``far`` IDs.

    Tracker IDs are not stable identities: they fragment on occlusion and
    spectators, umpires or coaches also get tracks. Two badminton facts make the
    problem tractable:

    1. players stay on court, so the box foot point projected through the court
       homography must lie inside the court (plus a margin behind the lines);
    2. players never cross the net, so the court half is a physically stable
       identity for singles.

    Within a half the candidate with the highest score wins, where
    ``score = frames_seen_on_court + stickiness * [was assigned last frame]``,
    ties broken by box area. The stickiness bonus prevents ID flicker while
    still letting a clearly more persistent track take over.
    """

    def __init__(self, calib: CourtCalibration, margin_m: float = 1.0, stickiness: int = 15) -> None:
        self.calib = calib
        self.margin_m = margin_m
        self.stickiness = stickiness
        self.seen: Counter[int] = Counter()
        self.current: dict[Role, int] = {}

    def update(self, detections: Sequence[Detection]) -> dict[Role, Detection]:
        """Consume one frame of detections; return ``{role: detection}`` (roles may be missing)."""
        candidates: dict[Role, list[Detection]] = {role: [] for role in ROLES}
        for det in detections:
            foot_m = self.calib.image_to_court(det.foot_point)
            if in_court(foot_m, self.margin_m):
                candidates[court_half(foot_m)].append(det)
                self.seen[det.track_id] += 1

        assigned: dict[Role, Detection] = {}
        for role, dets in candidates.items():
            if not dets:
                continue
            prev = self.current.get(role)
            best = max(
                dets,
                key=lambda d: (self.seen[d.track_id] + (self.stickiness if d.track_id == prev else 0), d.area),
            )
            assigned[role] = best
            self.current[role] = best.track_id
        return assigned

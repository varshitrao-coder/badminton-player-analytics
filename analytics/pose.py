"""2D pose estimation (MMPose) and keypoint I/O.

Keypoint arrays throughout the project use the layout ``(T, P, 17, 3)``:
frames x players (``ROLES`` order: near, far) x COCO-17 keypoints x ``(x, y, score)``
in image pixels. Missing detections are NaN.

MMPose is optional: :func:`load_keypoints` lets the metric and report stages run
from keypoints computed elsewhere.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from analytics.court import ROLES

COCO_KEYPOINTS: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)  # fmt: skip
KP_INDEX: dict[str, int] = {name: i for i, name in enumerate(COCO_KEYPOINTS)}
NUM_KEYPOINTS = len(COCO_KEYPOINTS)
L_SHOULDER, R_SHOULDER = KP_INDEX["left_shoulder"], KP_INDEX["right_shoulder"]
L_ANKLE, R_ANKLE = KP_INDEX["left_ankle"], KP_INDEX["right_ankle"]

COCO_SKELETON: tuple[tuple[int, int], ...] = (
    (15, 13), (13, 11), (16, 14), (14, 12), (11, 12), (5, 11), (6, 12), (5, 6),
    (5, 7), (6, 8), (7, 9), (8, 10), (1, 2), (0, 1), (0, 2), (1, 3), (2, 4),
)  # fmt: skip

BBox = Sequence[float]


def empty_keypoints(num_frames: int, num_players: int = len(ROLES)) -> np.ndarray:
    """Allocate a NaN-filled ``(T, P, 17, 3)`` keypoint array."""
    return np.full((num_frames, num_players, NUM_KEYPOINTS, 3), np.nan)


class PoseEstimator:
    """Top-down pose on given player boxes via ``mmpose.apis.MMPoseInferencer``.

    Each box is padded, cropped and passed to the inferencer with its own person
    detector disabled (``det_model="whole_image"``), so pose is computed exactly
    for the tracked players and nobody else. Keypoints are mapped back to
    full-frame pixels.

    Args:
        model: MMPose model alias or config, e.g. ``"human"`` (RTMPose-m, body-8)
            or ``"rtmpose-l_8xb256-420e_body8-256x192"``.
        device: ``"cpu"``, ``"cuda:0"``, ... (``None`` = MMPose default).
        pad: fractional padding added around each box before cropping.
    """

    def __init__(self, model: str = "human", device: str | None = None, pad: float = 0.15) -> None:
        try:
            from mmpose.apis import MMPoseInferencer
        except ImportError as exc:  # pragma: no cover - depends on the environment
            raise ImportError(
                "Pose estimation needs the MMPose stack (mmengine, mmcv, mmdet, mmpose). "
                "See requirements-full.txt, or pass pre-computed keypoints with --keypoints."
            ) from exc
        self._inferencer = MMPoseInferencer(pose2d=model, det_model="whole_image", device=device)
        self.pad = pad

    def __call__(self, frame: np.ndarray, bboxes: Sequence[BBox]) -> np.ndarray:
        """Estimate COCO-17 keypoints for each box; returns ``(len(bboxes), 17, 3)``."""
        out = np.full((len(bboxes), NUM_KEYPOINTS, 3), np.nan)
        crops, offsets = [], []
        for box in bboxes:
            x1, y1, x2, y2 = _pad_box(box, self.pad, frame.shape[1], frame.shape[0])
            crops.append(frame[y1:y2, x1:x2])
            offsets.append((x1, y1))
        if not crops:
            return out
        predictions: list[Any] = []
        for result in self._inferencer(crops, batch_size=len(crops), return_vis=False):
            predictions.extend(result["predictions"])
        for i, (instances, (ox, oy)) in enumerate(zip(predictions, offsets)):
            if not instances:
                continue
            best = max(instances, key=lambda inst: float(np.mean(inst["keypoint_scores"])))
            kps = np.asarray(best["keypoints"], dtype=np.float64)[:NUM_KEYPOINTS]
            out[i, :, 0] = kps[:, 0] + ox
            out[i, :, 1] = kps[:, 1] + oy
            out[i, :, 2] = np.asarray(best["keypoint_scores"], dtype=np.float64)[:NUM_KEYPOINTS]
        return out


def _pad_box(box: BBox, pad: float, width: int, height: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = (float(v) for v in box)
    dx, dy = (x2 - x1) * pad, (y2 - y1) * pad
    return (
        max(0, int(x1 - dx)),
        max(0, int(y1 - dy)),
        min(width, int(np.ceil(x2 + dx))),
        min(height, int(np.ceil(y2 + dy))),
    )


def save_keypoints_csv(path: str | Path, keypoints: np.ndarray, roles: Sequence[str] = ROLES) -> None:
    """Write a ``(T, P, 17, 3)`` array as long-format CSV (finite rows only).

    Columns: ``frame, player, keypoint, x, y, score``.
    """
    with Path(path).open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["frame", "player", "keypoint", "x", "y", "score"])
        for t, p, k in zip(*np.nonzero(np.isfinite(keypoints[..., :2]).all(axis=-1))):
            x, y, s = keypoints[t, p, k]
            writer.writerow([int(t), roles[p], COCO_KEYPOINTS[k], f"{x:.2f}", f"{y:.2f}", f"{s:.4f}"])


def load_keypoints(path: str | Path, roles: Sequence[str] = ROLES, num_frames: int | None = None) -> np.ndarray:
    """Load pre-computed keypoints from ``.npy`` or long-format ``.csv``.

    * ``.npy``: an array of shape ``(T, P, 17, 3)``.
    * ``.csv``: columns ``frame, player, keypoint, x, y, score``; ``player`` is a
      role name (``near``/``far``) and ``keypoint`` a COCO name or index.
      Missing rows become NaN. ``num_frames`` pads the result to a known length.
    """
    path = Path(path)
    if path.suffix.lower() == ".npy":
        arr = np.load(path)
        if arr.ndim != 4 or arr.shape[2:] != (NUM_KEYPOINTS, 3):
            raise ValueError(f"expected (T, P, 17, 3) keypoints, got {arr.shape}")
        return arr.astype(np.float64)
    if path.suffix.lower() != ".csv":
        raise ValueError(f"unsupported keypoint file type: {path.suffix}")

    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    max_frame = max((int(r["frame"]) for r in rows), default=-1)
    out = empty_keypoints(max(max_frame + 1, num_frames or 0), len(roles))
    role_index = {r: i for i, r in enumerate(roles)}
    for r in rows:
        k = r["keypoint"]
        k_idx = int(k) if k.isdigit() else KP_INDEX[k]
        out[int(r["frame"]), role_index[r["player"]], k_idx] = (float(r["x"]), float(r["y"]), float(r["score"]))
    return out

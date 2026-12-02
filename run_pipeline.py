"""End-to-end pipeline: video + court corners -> tracking -> pose -> footwork metrics -> report.

Examples::

    # full run (needs requirements-full.txt)
    python run_pipeline.py --video match.mp4 --corners corners.json --out outputs/match

    # metrics + report only, from keypoints saved by a previous run (no YOLO / MMPose)
    python run_pipeline.py --keypoints outputs/match/keypoints.npy --corners corners.json \
        --fps 30 --out outputs/match_rerun
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from analytics.court import ROLE_COLORS_BGR, ROLES, CourtCalibration, draw_court_overlay, draw_minimap
from analytics.footwork import FootworkConfig, FootworkResult, analyze_player
from analytics.pose import COCO_SKELETON, empty_keypoints, load_keypoints
from analytics.report import write_report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--video", type=Path, help="input video (broadcast or fixed academy camera)")
    p.add_argument("--corners", type=Path, required=True, help="corners JSON from tools/pick_court_corners.py")
    p.add_argument("--out", type=Path, default=Path("outputs/run"), help="output folder")
    p.add_argument("--keypoints", type=Path, help="pre-computed (T,2,17,3) .npy or long .csv; skips detection + pose")
    p.add_argument("--fps", type=float, help="frame rate (required with --keypoints and no --video)")
    p.add_argument("--hits", type=Path, help='JSON {"near": [frames], "far": [frames]} of shuttle-hit frames')
    p.add_argument("--weights", default="yolo11m.pt", help="Ultralytics YOLO weights")
    p.add_argument("--tracker", default="bytetrack.yaml", choices=["bytetrack.yaml", "botsort.yaml"])
    p.add_argument("--pose-model", default="human", help="MMPose model alias/config (default: RTMPose 'human')")
    p.add_argument("--device", default=None, help="e.g. cpu, 0, cuda:0")
    p.add_argument("--max-frames", type=int, default=None, help="process only the first N frames")
    p.add_argument("--no-video", action="store_true", help="skip writing the annotated video")
    return p.parse_args()


def video_fps_and_length(video: Path) -> tuple[float, int]:
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, n


def extract_keypoints(
    video: Path, calib: CourtCalibration, args: argparse.Namespace, num_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    """Run tracking + player assignment + pose; return keypoints ``(T,2,17,3)`` and boxes ``(T,2,4)``."""
    from analytics.detect_track import PlayerAssigner, PlayerTracker
    from analytics.pose import PoseEstimator

    tracker = PlayerTracker(args.weights, args.tracker, device=args.device)
    assigner = PlayerAssigner(calib)
    pose = PoseEstimator(args.pose_model, device=args.device)

    kps, boxes = empty_keypoints(num_frames), np.full((num_frames, len(ROLES), 4), np.nan)
    last = -1
    for idx, frame, dets in tracker.track(video, args.max_frames):
        if idx >= num_frames:  # container frame counts can be underestimates
            kps = np.concatenate([kps, empty_keypoints(idx + 1 - num_frames)])
            boxes = np.concatenate([boxes, np.full((idx + 1 - num_frames, len(ROLES), 4), np.nan)])
            num_frames = idx + 1
        players = assigner.update(dets)
        roles = [r for r in ROLES if r in players]
        if roles:
            pose_out = pose(frame, [players[r].bbox for r in roles])
            for r, kp in zip(roles, pose_out):
                kps[idx, ROLES.index(r)] = kp
                boxes[idx, ROLES.index(r)] = players[r].bbox
        last = idx
        if idx % 250 == 0:
            print(f"  frame {idx}: players={roles}")
    return kps[: last + 1], boxes[: last + 1]


def load_hits(path: Path | None) -> dict[str, list[int]]:
    if path is None:
        return {}
    data = json.loads(path.read_text())
    return {role: [int(f) for f in data.get(role, [])] for role in ROLES}


def draw_skeleton(frame: np.ndarray, kp: np.ndarray, color: tuple[int, int, int], min_score: float = 0.3) -> None:
    ok = np.isfinite(kp).all(axis=1) & (np.nan_to_num(kp[:, 2]) >= min_score)
    for a, b in COCO_SKELETON:
        if ok[a] and ok[b]:
            cv2.line(frame, tuple(kp[a, :2].astype(int)), tuple(kp[b, :2].astype(int)), color, 2, cv2.LINE_AA)
    for x, y in kp[ok, :2].astype(int):
        cv2.circle(frame, (x, y), 3, (255, 255, 255), -1, cv2.LINE_AA)


def render_video(
    video: Path,
    calib: CourtCalibration,
    kps: np.ndarray,
    boxes: np.ndarray | None,
    results: dict[str, FootworkResult],
    out_path: Path,
) -> None:
    """Write an annotated MP4: court overlay, boxes, skeletons, speed labels and a minimap inset."""
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    trail = int(2 * fps)
    for t in range(len(kps)):
        ok, frame = cap.read()
        if not ok:
            break
        frame = draw_court_overlay(frame, calib, thickness=1)
        positions = {}
        for p, role in enumerate(ROLES):
            color = ROLE_COLORS_BGR[role]
            if boxes is not None and np.isfinite(boxes[t, p]).all():
                x1, y1, x2, y2 = boxes[t, p].astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                speed = results[role].speed[t]
                label = f"{role} {speed:.1f} m/s" if np.isfinite(speed) else role
                cv2.putText(frame, label, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2, cv2.LINE_AA)
            draw_skeleton(frame, kps[t, p], color)
            positions[role] = results[role].court_xy[t]
        trails = {r: results[r].court_xy[max(0, t - trail) : t + 1] for r in ROLES}
        mini = draw_minimap(positions, px_per_m=max(8.0, 0.3 * h / 15.4), trails_m=trails)
        mh, mw = mini.shape[:2]
        if mh < h and mw < w:
            frame[10 : 10 + mh, w - mw - 10 : w - 10] = mini
        writer.write(frame)
    writer.release()
    cap.release()


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    calib = CourtCalibration.load(args.corners)

    if args.video is not None:
        fps, n_frames = video_fps_and_length(args.video)
        if args.max_frames:
            n_frames = min(n_frames, args.max_frames)
    elif args.keypoints is not None and args.fps:
        fps, n_frames = args.fps, 0
    else:
        raise SystemExit("provide --video, or --keypoints together with --fps")

    boxes: np.ndarray | None = None
    if args.keypoints is not None:
        print(f"[1/3] loading keypoints from {args.keypoints}")
        kps = load_keypoints(args.keypoints, num_frames=n_frames or None)
        if args.max_frames:
            kps = kps[: args.max_frames]
    else:
        print(f"[1/3] detecting, tracking and estimating pose on {args.video}")
        kps, boxes = extract_keypoints(args.video, calib, args, n_frames)
        np.save(args.out / "keypoints.npy", kps)
        np.save(args.out / "boxes.npy", boxes)

    print("[2/3] computing footwork metrics")
    hits = load_hits(args.hits)
    cfg = FootworkConfig()
    results = {
        role: analyze_player(
            kps[:, p], calib, fps, role, cfg,
            own_hits=hits.get(role) or None,
            opponent_hits=hits.get(ROLES[1 - p]) or None,
        )
        for p, role in enumerate(ROLES)
    }  # fmt: skip
    paths = write_report(results, args.out)

    if args.video is not None and not args.no_video:
        print("[3/3] rendering annotated video")
        paths["video"] = args.out / "annotated.mp4"
        render_video(args.video, calib, kps, boxes, results, paths["video"])
    for name, path in paths.items():
        print(f"  {name:>12}: {path}")


if __name__ == "__main__":
    main()

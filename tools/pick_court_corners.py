"""Click the four outer court corners on a video frame and save them as JSON.

Usage::

    python tools/pick_court_corners.py --video match.mp4 --frame 120 --out corners.json

Click the *outer doubles* corners in this order: far-left, far-right, near-right,
near-left ("far" = the end away from the camera). Keys: ``u`` undo, ``r`` reset,
``s``/Enter save (once 4 points are set), ``q``/Esc quit without saving.
A live court overlay is drawn after the fourth click so you can check the fit.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analytics.court import CORNER_ORDER, CourtCalibration, draw_court_overlay  # noqa: E402

WINDOW = "pick court corners"


def read_frame(video: Path, index: int) -> np.ndarray:
    cap = cv2.VideoCapture(str(video))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise SystemExit(f"could not read frame {index} from {video}")
    return frame


def render(frame: np.ndarray, points: list[tuple[int, int]]) -> np.ndarray:
    view = frame.copy()
    if len(points) == 4:
        view = draw_court_overlay(view, CourtCalibration.from_corners(points))
    for i, (x, y) in enumerate(points):
        cv2.circle(view, (x, y), 6, (0, 0, 255), -1, cv2.LINE_AA)
        cv2.putText(view, CORNER_ORDER[i], (x + 8, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)
    prompt = f"click {CORNER_ORDER[len(points)]}" if len(points) < 4 else "s/Enter: save   u: undo   r: reset"
    cv2.putText(view, prompt, (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return view


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--frame", type=int, default=0, help="frame index to annotate")
    parser.add_argument("--out", type=Path, default=Path("corners.json"))
    args = parser.parse_args()

    frame = read_frame(args.video, args.frame)
    points: list[tuple[int, int]] = []

    def on_mouse(event: int, x: int, y: int, *_: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append((x, y))

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, on_mouse)
    while True:
        cv2.imshow(WINDOW, render(frame, points))
        key = cv2.waitKey(20) & 0xFF
        if key in (ord("q"), 27):
            print("quit without saving")
            break
        if key == ord("u") and points:
            points.pop()
        elif key == ord("r"):
            points.clear()
        elif key in (ord("s"), 13) and len(points) == 4:
            h, w = frame.shape[:2]
            CourtCalibration.from_corners(points).save(
                args.out, video=args.video.name, frame=args.frame, image_size=[w, h]
            )
            print(f"saved {args.out}")
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

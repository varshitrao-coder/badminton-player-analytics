# Badminton Player Analytics

**Detection, tracking, pose and footwork metrics on a court-calibrated plane.**

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)
![Tests](https://img.shields.io/badge/tests-pytest%20%28CPU%2C%20synthetic%29-informational)
![YOLO](https://img.shields.io/badge/detection-Ultralytics%20YOLO-purple)
![MMPose](https://img.shields.io/badge/pose-MMPose%20%2F%20RTMPose-orange)

This pipeline turns singles badminton video (a broadcast camera or a fixed academy camera) into
per-player movement analytics measured in **metres and seconds on the real court**, not in pixels.
You give it the four court corners, and it:

1. detects and tracks people with **Ultralytics YOLO + ByteTrack/BoT-SORT**, then keeps only the two
   players on court and labels them **near** and **far** consistently;
2. estimates **COCO-17 2D pose** for each player with **MMPose (RTMPose)**;
3. projects the ankles onto the court plane through a **homography** and computes footwork metrics:
   distance, speed, acceleration, a coverage heatmap, time in front/mid/rear court, split steps and
   recovery-to-base time;
4. writes a JSON summary, matplotlib figures and an annotated video with boxes, skeletons and a
   top-down minimap.

I worked on badminton player analytics professionally. That code belongs to a former employer and
is not included here. This repository is a **fresh, from-scratch implementation** of the same ideas,
written for this portfolio.

---

## Pipeline

```mermaid
flowchart LR
    V[Video] --> D[YOLO person detection]
    D --> T[ByteTrack / BoT-SORT<br/>multi-object tracking]
    C[4 court corners<br/>pick_court_corners.py] --> H[Homography<br/>image ↔ court metres]
    T --> A[PlayerAssigner<br/>on-court filter + near/far IDs]
    H --> A
    A --> P[MMPose top-down<br/>COCO-17 keypoints]
    K[(Pre-computed<br/>keypoints CSV/NPY)] -.skip detection + pose.-> F
    P --> F[Footwork metrics<br/>ankles → court plane]
    H --> F
    HT[(Hit frames JSON<br/>optional)] -.-> F
    F --> R[Report<br/>summary.json + figures]
    F --> O[Annotated video<br/>boxes · skeletons · minimap]
```

Only `detect_track.PlayerTracker` and `pose.PoseEstimator` need the deep-learning stack. Calibration,
metrics, reporting and every test run on plain NumPy, OpenCV, SciPy and matplotlib. If you already
have keypoints (from MMPose run elsewhere, or from a previous run), the pipeline starts directly at
the metrics stage.

---

## Court calibration

**Court model.** Dimensions follow the BWF Laws of Badminton: 13.40 m × 6.10 m (doubles), singles
width 5.18 m (sidelines inset by 0.46 m), short service lines 1.98 m from the net, and doubles long
service lines 0.76 m inside the back boundary. The coordinate frame has its origin at the far-left
outer corner. `x` runs across the court, `y` runs towards the camera, and the net is at `y = 6.70`.

**Homography.** The court floor is a plane, so pixels and court metres are related by a 3×3
homography $H$:

$$
\begin{bmatrix} X \\ Y \\ 1 \end{bmatrix} \sim H \begin{bmatrix} u \\ v \\ 1 \end{bmatrix},
\qquad (X, Y) = \left(\frac{h_1 \cdot \tilde{p}}{h_3 \cdot \tilde{p}},\ \frac{h_2 \cdot \tilde{p}}{h_3 \cdot \tilde{p}}\right)
$$

$H$ is estimated with `cv2.findHomography` from the four outer corners, clicked once per camera
position with `tools/pick_court_corners.py`. Four points determine $H$ exactly. With more than four
correspondences (`CourtCalibration.from_correspondences`), RANSAC is used. The inverse $H^{-1}$
projects court lines back into the image for the overlay. A homography maps lines to lines, so
projecting segment endpoints is exact.

**Near/far identity.** Tracker IDs fragment whenever a player is occluded, and umpires, line judges
and coaches get tracks too. `PlayerAssigner` relies on two facts about the sport:

- players stay on court, so a box's foot point (bottom-centre), projected through $H$, must land
  inside the court plus a margin (default 1 m) behind the lines;
- players never cross the net, so in singles the court half is a stable identity.

Within each half the winner is the track with the highest score:
`score = frames_seen_on_court + stickiness · [assigned last frame]`, with ties broken by box area.
The stickiness bonus stops IDs flickering, but a track that is clearly more persistent can still take over.

---

## Footwork metrics

All metrics use the **ankle midpoint** $p_t$ (or a single ankle if only one is confident),
projected to court metres, with gaps of ≤ 0.5 s filled linearly and smoothed with a
Savitzky–Golay filter (order 2, 0.25 s window). $\Delta t = 1/\text{fps}$.

| Metric | Definition |
|---|---|
| Distance covered | $D = \sum_t \lVert p_t - p_{t-1} \rVert_2$ over consecutive tracked frames |
| Speed | $s_t = \lVert \dot p_t \rVert$, with $\dot p_t$ from central differences (`np.gradient`) |
| Acceleration | tangential, $a_t = \mathrm{d}s_t/\mathrm{d}t$ (positive = accelerating, negative = braking). Reported as the 95th percentile of acceleration and of deceleration, which are less noise-sensitive than the maxima |
| Coverage heatmap | 2D histogram of $p_t$ on a 0.25 m grid, weighted by $\Delta t$ (seconds per cell) |
| Zone time | distance from net $d_t = \lvert Y_t - 6.70 \rvert$. **Front** $d < 2.23$, **mid** $2.23 \le d < 4.47$, **rear** $d \ge 4.47$ (thirds of a half, configurable). Untracked frames are counted separately, so the zones always sum to clip duration |
| Split step | see below |
| Recovery-to-base | for each of the player's own hit frames $h$: $\min\{t \ge h : \lVert p_t - b \rVert \le r\} - h$, in seconds. $b$ = median position (or user-supplied), $r$ = 0.6 m. `null` if the player does not get back before their next hit |

**Split-step detector.** A split step is a short, two-footed hop timed around the opponent's hit.
It is detected in image space, where vertical foot motion is visible. The court projection assumes
feet on the ground, so it can't show a hop.

1. For each ankle, a **local ground line** joins the lowest points (largest image $y$) in the
   preceding and following 0.5 s windows. **Lift** $\ell_t$ is the ankle's height above that line,
   normalised by body height (median shoulder-to-ankle distance in pixels). Because the line
   connects real foot contacts, it is not biased when the player drifts towards or away from the camera.
2. A frame is a candidate when **both** ankles are lifted, $\min(\ell^L, \ell^R) \ge 0.025$, and
   **symmetric**, $\min/\max \ge 0.5$. Walking and running lift one foot at a time, so they fail this test.
3. Candidate runs lasting 0.06–0.45 s become events. Each event reports peak lift and the
   stance **widening ratio** (ankle separation after landing ÷ before take-off).
4. If opponent hit frames are provided, only hops peaking within [hit − 0.6 s, hit + 0.15 s] are
   kept, and each is linked to its hit.

All thresholds live in `FootworkConfig`. They are sensible starting points, not values tuned on a
labelled dataset (see *Limitations*).

---

## Quick start

```bash
git clone https://github.com/varshitrao-coder/badminton-player-analytics.git && cd badminton-player-analytics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt                         # core: metrics, report, tests
python -m pytest -q
```

### Run on your own video

```bash
pip install -r requirements-full.txt   # plus PyTorch and the MMPose stack, see comments in that file

# 1) click the 4 outer court corners: far-left, far-right, near-right, near-left
python tools/pick_court_corners.py --video match.mp4 --frame 100 --out corners.json

# 2) optional: shuttle-hit frames for split-step gating and recovery time
#    hits.json -> {"near": [132, 410, ...], "far": [270, 545, ...]}

# 3) full pipeline
python run_pipeline.py --video match.mp4 --corners corners.json --hits hits.json --out outputs/match

# re-run metrics only, from the keypoints saved by step 3 (no GPU, no YOLO/MMPose)
python run_pipeline.py --video match.mp4 --keypoints outputs/match/keypoints.npy \
    --corners corners.json --hits hits.json --out outputs/match_v2
```

Useful flags: `--tracker botsort.yaml`, `--weights yolo11x.pt`, `--pose-model rtmpose-l_8xb256-420e_body8-256x192`,
`--device cuda:0`, `--max-frames 900`, `--no-video`.

**Camera assumptions.** The camera is static, or the corners are re-picked per shot, and it sits
behind one baseline (end-on), so "near" and "far" are well defined. For a moving broadcast camera
you would cut the video into static-camera rallies first.

**Keypoint file formats.** `.npy` arrays have shape `(T, 2, 17, 3)`: frames × [near, far] × COCO-17 ×
(x, y, score) in pixels, with NaN where a player is missing. `.csv` files are long format with
columns `frame, player, keypoint, x, y, score`.

---

## Outputs

| File | Contents |
|---|---|
| `summary.json` | Per player: duration and tracked time, distance (m), mean/p95/max speed, p95 acceleration and deceleration, seconds and share per zone, split-step events (frames, lift, widening, linked hit), base position, recovery time per hit |
| `heatmap_near.png`, `heatmap_far.png` | Top-down court with official lines. Cells are shaded by seconds spent there (single-hue blue scale), and a dot marks the player's base (median position) |
| `speed.png` | Speed over time, one panel per player on a shared y-axis, with detected split steps as dotted vertical lines |
| `zones.png` | Grouped bars comparing the share of tracked time in front / mid / rear court for both players |
| `annotated.mp4` | Input video with the projected court overlay, player boxes labelled with live speed, skeletons, and a minimap with 2 s movement trails |
| `keypoints.npy`, `boxes.npy` | Raw per-frame pose and boxes, so metrics can be re-run without inference |

---

## Results

**No results on real match footage are reported here, and no numbers in this README are measured
results.** I don't have redistributable match video or a labelled dataset I can publish, and I
won't quote figures I can't back up with reproducible data.

What *is* verified, by the test suite:

- the homography maps the four calibration corners exactly and round-trips random court points to
  within 1e-6 m;
- on a synthetic constant-speed walk, distance and median speed match ground truth within 1 %;
- with simulated keypoint jitter, smoothing lowers the distance error and keeps it within 8 % of the true path length;
- zone times always sum to clip duration;
- the split-step detector fires once, at the correct frame, on a synthetic two-footed hop. It stays
  silent on alternating-foot gait that drifts diagonally across the court, and it respects
  opponent-hit gating.

If you run this on your own footage, the honest way to report accuracy is to label hit frames and
split steps by hand for a few rallies and compare them with the detector's output, or to check
distance against a tape-measured drill.

---

## Testing

```bash
python -m pytest -q
```

The tests use **synthetic data only**: a synthetic perspective court and keypoint tracks generated
from known court trajectories. They need no YOLO, no MMPose and no video, and they run on CPU in a
few seconds.

| File | Covers |
|---|---|
| `tests/test_court.py` | official dimensions, corner mapping, round trip, NaN handling, save/load, near/far halves, drawing |
| `tests/test_detect_track.py` | near/far assignment, off-court rejection, persistence + stickiness, ID fragmentation |
| `tests/test_footwork.py` | distance/speed on a straight walk, jitter smoothing, zones, gap filling, split-step positive/negative/gated cases, recovery time |
| `tests/test_pose_io.py` | CSV and NPY keypoint round trips and validation |
| `tests/test_report.py` | summary JSON and every figure written to `tmp_path` |

---

## Project structure

```
badminton-player-analytics/
├── analytics/
│   ├── court.py          # court model, homography, near/far, overlay + minimap drawing
│   ├── detect_track.py   # YOLO + ByteTrack/BoT-SORT wrapper, PlayerAssigner (near/far IDs)
│   ├── pose.py           # MMPoseInferencer wrapper, COCO-17 constants, keypoint CSV/NPY I/O
│   ├── footwork.py       # projection, smoothing, kinematics, heatmap, zones, split steps, recovery
│   └── report.py         # summary JSON + matplotlib figures
├── tools/
│   └── pick_court_corners.py   # OpenCV click tool -> corners JSON
├── tests/                # pytest, synthetic data only
├── run_pipeline.py       # end-to-end CLI
├── requirements.txt      # core
├── requirements-full.txt # + ultralytics, MMPose stack
└── pyproject.toml
```

---

## Limitations and next steps

- **Ankle ≠ ground contact.** Ankles sit a few centimetres above the floor and rise during lunges
  and jumps, so their court projection carries small errors. Smoothing reduces these but does not remove them.
- **Far-court players are small** in broadcast frames. Use larger YOLO weights and `imgsz ≥ 1280`.
  Pose confidence for the far player is usually lower.
- **Hit frames are an input.** Detecting shuttle hits automatically (shuttle tracking such as
  TrackNet, or audio onsets) is the obvious next module.
- **Thresholds are heuristic.** Split-step and zone parameters should be calibrated against
  hand-labelled rallies before anyone relies on them for coaching decisions.
- Singles only. Doubles would need two players per half and a different identity rule.

---

## References

- Ultralytics YOLO: https://docs.ultralytics.com · tracking modes: https://docs.ultralytics.com/modes/track/
- Y. Zhang et al., *ByteTrack: Multi-Object Tracking by Associating Every Detection Box*, ECCV 2022. https://arxiv.org/abs/2110.06864
- N. Aharon et al., *BoT-SORT: Robust Associations Multi-Pedestrian Tracking*, 2022. https://arxiv.org/abs/2206.14651
- MMPose (OpenMMLab pose toolbox): https://github.com/open-mmlab/mmpose
- T. Jiang et al., *RTMPose: Real-Time Multi-Person Pose Estimation based on MMPose*, 2023. https://arxiv.org/abs/2303.07399
- T.-Y. Lin et al., *Microsoft COCO: Common Objects in Context* (17-keypoint format), ECCV 2014.
- BWF, *Laws of Badminton*, Law 1 (court dimensions): https://corporate.bwfbadminton.com/statutes/
- R. Hartley & A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., ch. 4 (homography estimation).
- A. Savitzky & M. J. E. Golay, *Smoothing and Differentiation of Data by Simplified Least Squares Procedures*, Anal. Chem. 1964.

## License

MIT © 2026 Divya J

import json

import numpy as np

from analytics.footwork import analyze_player
from analytics.report import write_report
from synthetic import keypoints_from_track, straight_walk

FPS = 30.0


def test_write_report(calib, tmp_path):
    near = straight_walk((1.0, 8.0), (5.0, 12.5), speed=2.0, fps=FPS)
    far = straight_walk((5.0, 5.0), (1.0, 1.0), speed=2.0, fps=FPS)[: len(near)]
    far = np.vstack([far, np.tile(far[-1], (len(near) - len(far), 1))])
    results = {
        "near": analyze_player(keypoints_from_track(calib, near), calib, FPS, "near", own_hits=[10, 60]),
        "far": analyze_player(keypoints_from_track(calib, far), calib, FPS, "far"),
    }
    paths = write_report(results, tmp_path / "report")
    expected = {"summary", "heatmap_near", "heatmap_far", "speed", "zones"}
    assert expected <= set(paths)
    for p in paths.values():
        assert p.exists() and p.stat().st_size > 0
    summary = json.loads(paths["summary"].read_text())
    assert summary["near"]["distance_m"] > 5.0
    assert len(summary["near"]["recovery_s"]["per_hit"]) == 2
    assert abs(sum(summary["far"]["zone_seconds"].values()) - len(far) / FPS) < 0.01

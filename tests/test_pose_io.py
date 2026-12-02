import numpy as np
import pytest

from analytics.pose import COCO_KEYPOINTS, empty_keypoints, load_keypoints, save_keypoints_csv


def test_csv_round_trip(tmp_path):
    kps = empty_keypoints(5)
    kps[1, 0] = np.column_stack([np.arange(17), np.arange(17) * 2, np.full(17, 0.8)])
    kps[3, 1, 15] = (100.0, 200.0, 0.5)
    path = tmp_path / "kps.csv"
    save_keypoints_csv(path, kps)
    loaded = load_keypoints(path, num_frames=5)
    assert loaded.shape == (5, 2, len(COCO_KEYPOINTS), 3)
    np.testing.assert_allclose(np.nan_to_num(loaded, nan=-1), np.nan_to_num(kps, nan=-1), atol=1e-2)


def test_npy_round_trip_and_validation(tmp_path):
    kps = np.random.default_rng(0).random((4, 2, 17, 3))
    np.save(tmp_path / "k.npy", kps)
    np.testing.assert_allclose(load_keypoints(tmp_path / "k.npy"), kps)
    np.save(tmp_path / "bad.npy", np.zeros((4, 17, 3)))
    with pytest.raises(ValueError):
        load_keypoints(tmp_path / "bad.npy")

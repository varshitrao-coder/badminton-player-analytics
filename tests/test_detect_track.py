from analytics.detect_track import Detection, PlayerAssigner


def box_at(calib, x_m, y_m, track_id, height=120.0):
    fx, fy = calib.court_to_image((x_m, y_m))
    return Detection(track_id, (fx - 25, fy - height, fx + 25, fy))


def test_assigns_near_and_far_by_half(calib):
    assigner = PlayerAssigner(calib)
    out = assigner.update([box_at(calib, 3.0, 11.0, 7), box_at(calib, 3.0, 2.5, 3)])
    assert out["near"].track_id == 7 and out["far"].track_id == 3


def test_ignores_people_off_court(calib):
    assigner = PlayerAssigner(calib, margin_m=1.0)
    out = assigner.update([box_at(calib, -3.0, 6.0, 1), box_at(calib, 3.0, 2.0, 2)])
    assert "near" not in out and out["far"].track_id == 2


def test_prefers_persistent_track_and_is_stable(calib):
    assigner = PlayerAssigner(calib, stickiness=5)
    for _ in range(30):
        out = assigner.update([box_at(calib, 3.0, 11.0, 1)])
    assert out["near"].track_id == 1
    # a new, larger box appears in the same half (e.g. a coach stepping in): keep the player
    for _ in range(10):
        out = assigner.update([box_at(calib, 3.0, 11.0, 1), box_at(calib, 5.5, 12.5, 99, height=300)])
        assert out["near"].track_id == 1


def test_track_switch_after_id_fragmentation(calib):
    assigner = PlayerAssigner(calib)
    assigner.update([box_at(calib, 3.0, 11.0, 1)])
    out = assigner.update([box_at(calib, 3.1, 11.0, 2)])  # tracker lost id 1, re-spawned as 2
    assert out["near"].track_id == 2

"""Tests for throw_events (key-frame detection) and throw_metrics (metric
definitions, sign conventions, QA, and the pipeline), on synthetic data.

World frame for the metric tests: drive line = +x (target at +x), y up.
Looking at the target, left of the drive line is -z.
"""

import numpy as np
import pytest

import throw_events as te
import throw_metrics as tm

X, Y, Z = np.eye(3)
DRIVE = X


def rot_y(v, deg):
    """Rotate v about +y by deg (counter-clockwise viewed from above)."""
    t = np.radians(deg)
    R = np.array([[np.cos(t), 0, np.sin(t)], [0, 1, 0], [-np.sin(t), 0, np.cos(t)]])
    return R @ v


def pose(**over):
    """A neutral right-handed pose, one frame, with overrides (3-vectors)."""
    base = {
        "shoulder": np.array([0.2, 1.4, 0.0]),
        "other shoulder": np.array([-0.2, 1.4, 0.0]),
        "elbow": np.array([0.5, 1.4, 0.0]),
        "wrist": np.array([0.8, 1.4, 0.0]),
        "pelvis": np.array([0.0, 0.9, 0.0]),
        "pelvis line": X.copy(),
        "right shoulder line": X.copy(),
        "C7": np.array([0.0, 1.5, 0.0]),
        "plant heel": np.array([0.5, 0.05, 0.0]),
        "trail heel": np.array([-0.5, 0.05, 0.0]),
    }
    base.update(over)
    return {k: np.atleast_2d(np.asarray(v, float)) for k, v in base.items()}


def metrics(L, side="r", drive=DRIVE):
    return tm.per_frame_metrics(L, drive, tm.lateral_axis(drive, side), 0, side)


def value(L, name, side="r"):
    return float(metrics(L, side)[name][0])


# --- reference axes ---------------------------------------------------------

def test_lateral_axis_is_left_of_drive_line_for_right_hander():
    assert np.allclose(tm.lateral_axis(DRIVE, "r"), -Z)


def test_horizontal_angle_is_counter_clockwise_from_above():
    assert tm.horizontal_angle(X, -Z) == pytest.approx(90.0)


# --- angles -----------------------------------------------------------------

def test_x_factor_positive_means_more_coil():
    L = pose(**{"right shoulder line": rot_y(X, 30)})  # shoulders wound 30 past pelvis
    assert value(L, "X-Factor (deg)") == pytest.approx(30.0)


@pytest.mark.parametrize("turn", [0, 60, 90, 110])
def test_shoulder_to_drive_line_goal_is_90(turn):
    s = rot_y(X, turn)  # 0 = right shoulder at target; CCW = rotating into reach back
    L = pose(shoulder=0.2 * s + [0, 1.4, 0], **{"other shoulder": -0.2 * s + [0, 1.4, 0]})
    assert value(L, "Shoulder Line to Drive Line Angle (deg)") == pytest.approx(turn)


@pytest.mark.parametrize("elbow, expected", [
    ([0.2, 1.4, -0.3], 0.0),      # straight in front of the shoulder
    ([0.2 + 0.3 * np.cos(np.radians(170)), 1.4, -0.3 * np.sin(np.radians(170))], -80.0),
    ([0.2 - 0.3 * np.cos(np.radians(45)), 1.4, -0.3 * np.sin(np.radians(45))], -45.0),
    ([0.5, 1.4, 0.0], 90.0),      # in line with the shoulders
    ([0.2 + 0.3 * np.cos(np.radians(45)), 1.4, 0.3 * np.sin(np.radians(45))], 135.0),
])
def test_top_down_zero_is_straight_in_front_negative_toward_the_other_shoulder(elbow, expected):
    # Throwing shoulder at x = 0.2, other shoulder toward -x; the front of the
    # body (chest side) is -z. -80 = tucked across the chest toward the other
    # shoulder; 135 = 45 deg behind the shoulder line.
    L = pose(elbow=np.array(elbow))
    assert value(L, "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)") \
        == pytest.approx(expected)


def test_top_down_wraps_only_straight_behind():
    # Straight behind the shoulder is the one direction at the +-180 wrap.
    L = pose(elbow=np.array([0.2, 1.4, 0.3]))
    assert abs(value(L, "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)")) \
        == pytest.approx(180.0)


def test_side_view_negative_means_elbow_below_shoulder():
    L = pose(elbow=np.array([0.2 + 0.3 * np.cos(np.radians(30)),
                             1.4 - 0.3 * np.sin(np.radians(30)), 0.0]))
    assert value(L, "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)") \
        == pytest.approx(-30.0)


def test_forearm_negative_means_wrist_below_elbow():
    L = pose(wrist=np.array([0.5 + 0.25 * np.cos(np.radians(20)),
                             1.4 - 0.25 * np.sin(np.radians(20)), 0.0]))
    assert value(L, "Forearm Vertical Angle (deg)") == pytest.approx(-20.0)


def test_spine_tilt_along_positive_means_leaning_toward_target():
    lean = np.radians(10)
    L = pose(C7=np.array([0.6 * np.sin(lean), 0.9 + 0.6 * np.cos(lean), 0.2]))
    # the 0.2 m sideways component must not leak into the along-line angle
    assert value(L, "Spine Tilt from Vertical Along the Drive Line (deg)") \
        == pytest.approx(np.degrees(np.arctan2(0.6 * np.sin(lean), 0.6 * np.cos(lean))))


@pytest.mark.parametrize("angle", [0.0, 45.0, 90.0])
def test_elbow_flexion_zero_when_straight(angle):
    """Calls the real marker-angle function (throw_events) on an arm built
    with a known flexion; 0 deg must mean a straight arm."""
    flex = te.elbow_flexion(_arm_with_flexion(np.full(60, angle)), 60.0, "r")
    assert flex == pytest.approx(np.full(60, angle), abs=1e-6)


# --- offsets ----------------------------------------------------------------

def test_plant_heel_ahead_of_pelvis_is_positive_and_back_side_is_negative():
    L = pose(**{"plant heel": np.array([0.5, 0.05, 0.1])})  # 0.1 m to the right
    m = metrics(L)
    along = float(m["Plant Foot Offset from Pelvis Center Along the Drive Line (m)"][0])
    perp = float(m["Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)"][0])
    angle = float(m["Plant Foot to Drive Line Angle (deg)"][0])
    assert along == pytest.approx(0.5)
    assert perp == pytest.approx(-0.1)
    assert angle == pytest.approx(np.degrees(np.arctan2(-0.1, 0.5)))


def test_plant_heel_behind_pelvis_is_negative():
    L = pose(**{"plant heel": np.array([-0.2, 0.05, 0.0])})
    assert value(L, "Plant Foot Offset from Pelvis Center Along the Drive Line (m)") \
        == pytest.approx(-0.2)


def test_wrist_left_of_pelvis_is_positive():
    L = pose(wrist=np.array([0.3, 1.1, -0.25]))
    assert value(L, "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)") \
        == pytest.approx(0.25)


def test_plant_step_stride_and_trail_offset():
    L = pose(**{"plant heel": np.array([1.0, 0.05, 0.1]),
                "trail heel": np.array([0.0, 0.05, 0.0])})
    out = tm.plant_step_metrics(L, DRIVE, tm.lateral_axis(DRIVE, "r"), 0, 0, np.zeros(1))
    assert out["Plant Foot Stride Length (m)"] == pytest.approx(1.0)
    assert out["Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)"] \
        == pytest.approx(-0.1)


def test_plant_to_pull_timing_negative_when_hand_moves_first():
    L = {k: np.repeat(v, 40, axis=0) for k, v in pose().items()}
    out = tm.plant_step_metrics(L, DRIVE, tm.lateral_axis(DRIVE, "r"), 30, 8,
                                np.arange(40) / 60.0)
    assert out["Plant to Pull Timing (ms)"] == pytest.approx(-366.67, abs=0.01)


# --- handedness -------------------------------------------------------------

def test_left_hander_mirror_gives_identical_metrics():
    """Mirror a right-handed pose across the drive line (z -> -z). A left-hander
    in the mirrored pose must report exactly the right-hander's numbers."""
    L = pose(**{
        "right shoulder line": rot_y(X, 25),
        "elbow": np.array([0.4, 1.3, -0.2]),
        "wrist": np.array([0.6, 1.2, -0.3]),
        "C7": np.array([0.05, 1.5, 0.08]),
        "plant heel": np.array([0.5, 0.05, 0.1]),
    })
    L["shoulder"] = np.atleast_2d(0.2 * rot_y(X, 25) + [0, 1.4, 0])
    L["other shoulder"] = np.atleast_2d(-0.2 * rot_y(X, 25) + [0, 1.4, 0])
    mirror = np.diag([1.0, 1.0, -1.0])
    M = {k: v @ mirror for k, v in L.items()}
    # Mirroring swaps anatomical sides: right-minus-left lines reverse direction.
    M["pelvis line"] = -M["pelvis line"]
    M["right shoulder line"] = -M["right shoulder line"]

    right, left = metrics(L, "r"), metrics(M, "L")
    for name in right:
        if right[name] is None:
            continue
        assert float(left[name][0]) == pytest.approx(float(right[name][0]), abs=1e-9), name


# --- end-to-end smoke test on a synthetic throw -----------------------------


@pytest.fixture
def elbow_rule_only(monkeypatch):
    """The synthetic trial's hand never moves back relative to the pelvis (it
    has no backswing), so the bent-arm fallback's premise does not apply to
    it; tests of the other reach back rules switch the fallback off."""
    monkeypatch.setattr(tm, "bent_arm_reach_back", lambda *a, **k: False)


def synthetic_trial(fs=60.0, n=360):
    """Crude right-handed drive. The thrower stands still for 2 s, walks down
    +x, the plant heel lands at 3.5 s (frame 210), and the elbow bends to a
    pocket near 3.8 s and whips straight."""
    t = np.arange(n) / fs
    walk = np.clip(t - 2.0, 0, 2.5)
    P = np.c_[walk, np.full(n, 0.9), np.zeros(n)]
    flex = np.radians(30 + 80 * np.exp(-((t - 3.8) / 0.12) ** 2)
                      - 25 * (t > 3.8) * np.clip((t - 3.8) / 0.15, 0, 1))
    el = P + [0.3, 0.5, 0.2]
    wr = el + np.c_[np.cos(flex), np.zeros(n), -np.sin(flex)] * 0.28
    swing = (t > 2.9) & (t < 3.5)
    heel = np.c_[np.where(t < 3.5, 0.4 + 2.0 * np.clip(t - 2.0, 0, 1.5), 3.4),
                 0.06 + 0.3 * swing * np.sin(np.pi * (t - 2.9) / 0.6),
                 np.full(n, 0.1)]
    m = {}
    m["r_shoulder_study"] = P + [0, 0.5, 0.2]
    m["L_shoulder_study"] = P + [0, 0.5, -0.2]
    m["r_lelbow_study"], m["r_melbow_study"] = el + [0, 0.02, 0], el - [0, 0.02, 0]
    m["r_lwrist_study"], m["r_mwrist_study"] = wr + [0, 0.01, 0], wr - [0, 0.01, 0]
    for k, off in (("r.ASIS", [0.1, 0, 0.12]), ("L.ASIS", [0.1, 0, -0.12]),
                   ("r.PSIS", [-0.1, 0, 0.05]), ("L.PSIS", [-0.1, 0, -0.05])):
        m[f"{k}_study"] = P + off
    m["C7_study"] = P + [0.05, 0.6, 0]
    m["r_calc_study"] = heel
    m["r_5meta_study"] = heel + [0.15, 0, 0]          # forefoot moves with the heel
    m["r_toe_study"] = heel + [0.22, -0.03, 0]        # toe marker sits 3 cm lower
    m["L_calc_study"] = np.c_[np.full(n, 1.5), np.full(n, 0.06), np.zeros(n)]
    return fs, {k: np.asarray(v, float) for k, v in m.items()}


def test_pipeline_runs_and_reports_exactly_the_sheet_metrics(elbow_rule_only):
    fs, markers = synthetic_trial()
    per_frame, plant_step, qa = tm.analyze_markers(markers, fs, "r")
    assert list(per_frame) == list(tm.KEY_FRAMES)
    assert qa["key frames in order"]
    expected = {
        "frame", "time (s)", "X-Factor (deg)", "Elbow Flexion (deg)",
        "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)",
        "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)",
        "Forearm Vertical Angle (deg)", "Shoulder Line to Drive Line Angle (deg)",
        "Wrist Height (m)", "Spine Tilt from Vertical Along the Drive Line (deg)",
        "Plant Foot Offset from Pelvis Center Along the Drive Line (m)",
        "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)",
        "Plant Foot to Drive Line Angle (deg)",
        "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)",
    }
    for row in per_frame.values():
        assert set(row) == expected
        assert all(np.isfinite(v) for v in row.values())
    assert set(plant_step) == {
        "Plant Foot Stride Length (m)",
        "Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)",
        "Plant to Pull Timing (ms)",
    }


def test_drive_line_ends_at_plant():
    fs, markers = synthetic_trial()
    per_frame, _, qa = tm.analyze_markers(markers, fs, "r")
    start, end = qa["drive line frames"]
    assert end == per_frame["plant"]["frame"]
    assert start == per_frame["reach back"]["frame"] - 30


def test_empty_drive_line_window_raises():
    with pytest.raises(ValueError):
        tm.drive_line(np.zeros((10, 3)), 5, 5)


# --- pull onset -------------------------------------------------------------

def hand_profile(fs=60.0):
    """Hold, slow drift, brief hesitation at frame 57, then explosive drive."""
    v = np.zeros(90)
    v[40:52] = np.linspace(0, 0.9, 12)          # drift out of the hold
    v[52:58] = np.linspace(0.9, 0.3, 6)         # hesitation, slowest at 57
    v[58:90] = np.linspace(0.6, 5.0, 32)        # drive to the pocket
    along = np.cumsum(v) / fs
    n = len(v)
    wrist = np.c_[along, np.full(n, 1.2), np.zeros(n)]
    pelvis = np.c_[np.zeros(n), np.full(n, 0.9), np.zeros(n)]
    return wrist, pelvis, fs


def test_pull_onset_is_the_hesitation_before_the_drive_not_the_drift():
    wrist, pelvis, fs = hand_profile()
    # Hesitation is built at frame 57; differentiating the integrated profile
    # can shift the discrete minimum by one frame. Anything in the drift
    # (frames 40-51) would be a failure.
    assert tm.pull_onset(wrist, pelvis, DRIVE, 89, fs) in (56, 57)


def test_pull_onset_raises_if_hand_never_slow():
    wrist, pelvis, fs = hand_profile()
    wrist[:, 0] = np.arange(90) * 2.0 / fs       # constant 2 m/s
    with pytest.raises(ValueError):
        tm.pull_onset(wrist, pelvis, DRIVE, 89, fs)


def test_pull_onset_ignores_a_one_frame_glitch_mid_drive():
    wrist, pelvis, fs = hand_profile()
    v = np.gradient(wrist[:, 0], 1 / fs)
    v[75] = 0.5                                  # single-frame dip during the drive
    wrist[:, 0] = np.cumsum(v) / fs
    assert tm.pull_onset(wrist, pelvis, DRIVE, 89, fs) in (56, 57)


# --- plant = full load onto the plant foot ----------------------------------

def _lower_foot(markers, drop):
    """Subtract `drop` (m, per frame) from the height of the whole plant foot."""
    for k in ("r_calc_study", "r_5meta_study", "r_toe_study"):
        markers[k][:, 1] -= drop


def _trimmed_trial(cut=132):
    """Synthetic throw with the quiet stance removed (starts mid run-up)."""
    fs, markers = synthetic_trial()
    return fs, {k: v[cut:] for k, v in markers.items()}


def test_plant_is_arrival_at_loaded_level_not_the_flat_minimum():
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    # after landing at frame 210 the foot keeps sinking 4 mm over 0.15 s
    _lower_foot(markers, 0.004 * np.clip((t - 3.5) / 0.15, 0, 1))
    p = te.plant_full_load(markers, fs, "r", pocket=228)
    assert abs(p.frame - 210) <= 1                  # arrival, not the minimum near 219
    assert p.method == "full load"


def test_plant_ignores_a_late_sink_during_the_brace():
    """The planted foot sinks a further 1.5 cm in the last 0.07 s before release.
    The plant is still the landing at frame 210, not that later low point."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    _lower_foot(markers, 0.015 * np.clip((t - 3.80) / 0.07, 0, 1))
    p = te.plant_full_load(markers, fs, "r", pocket=228, release=232)
    assert abs(p.frame - 210) <= 1
    assert p.method == "full load"


def test_plant_waits_for_the_heel_after_a_forefoot_first_landing():
    """The forefoot lands at frame 210 but the heel hovers 6 cm up and comes
    down over the next 0.1 s. The foot is loaded when the heel arrives."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    markers["r_calc_study"][:, 1] += 0.06 * (t >= 3.4) * np.clip((3.6 - t) / 0.1, 0, 1)
    p = te.plant_full_load(markers, fs, "r", pocket=228, release=232)
    assert 213 <= p.frame <= 216                    # heel reaches the ground at 3.6 s (216)


def test_plant_works_on_a_trimmed_recording():
    fs, markers = _trimmed_trial()
    p = te.plant_full_load(markers, fs, "r", pocket=228 - 132)
    assert abs(p.frame - (210 - 132)) <= 1
    assert p.method == "full load"


def test_plant_flags_foot_still_descending_at_window_end():
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    _lower_foot(markers, 0.6 * np.clip(t - 3.5, 0, None))   # keeps sinking fast after landing
    p = te.plant_full_load(markers, fs, "r", pocket=228)
    assert p.method.startswith("REVIEW VIDEO: the foot was still descending")


def test_plant_search_ends_at_release():
    """A foot that sinks further only after release (a pivot) must not move the
    plant past release."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    _lower_foot(markers, 0.05 * np.clip((t - 3.75) / 0.1, 0, 1))   # 5 cm drop from 3.75 s
    late = te.plant_full_load(markers, fs, "r", pocket=228)
    bounded = te.plant_full_load(markers, fs, "r", pocket=228, release=222)
    assert late.frame > 222                          # without the limit: in the pivot
    assert abs(bounded.frame - 210) <= 1             # with it: the real landing


# --- reach back = first sustained minimal elbow flexion ---------------------

def _arm_with_flexion(flex_deg, fs=60.0):
    """Markers whose 3-point elbow flexion equals flex_deg (degrees)."""
    n = len(flex_deg)
    f = np.radians(flex_deg)
    sh = np.c_[np.zeros(n), np.full(n, 1.4), np.full(n, 0.2)]
    el = sh + [0.3, 0, 0]
    wr = el + np.c_[np.cos(f), np.zeros(n), -np.sin(f)] * 0.28
    return {"r_shoulder_study": sh,
            "r_lelbow_study": el + [0, 0.02, 0], "r_melbow_study": el - [0, 0.02, 0],
            "r_lwrist_study": wr + [0, 0.01, 0], "r_mwrist_study": wr - [0, 0.01, 0]}


def test_reach_back_is_first_sustained_minimum_not_later_dip():
    fs = 60.0
    t = np.arange(300) / fs
    flex = np.interp(t, [0, 3.0, 3.2, 3.45, 3.55, 3.8, 4.0],
                        [90, 90, 22, 22, 19.5, 110, 30])   # holds 22, dips to 19.5 in the pull
    still = np.zeros(300)                           # hand not yet driving forward
    rb = te.min_elbow_flexion(_arm_with_flexion(flex), fs, "r", anchor=228, pocket=228,
                              forward=still)
    assert abs(rb.frame - 192) <= 2                 # start of the 22-deg hold (3.2 s)
    assert rb.frame < 205                           # not the 19.5-deg dip at 213


def test_reach_back_ignores_straightening_after_the_drive_starts():
    """The arm holds 17 deg for only 80 ms, then straightens to 13 deg while the
    hand is already driving forward. Measured against 13 deg the hold would be
    outside the 3-deg tolerance; the search stops where the drive starts."""
    fs = 60.0
    t = np.arange(300) / fs
    flex = np.interp(t, [0, 3.0, 3.2, 3.28, 3.5, 3.55, 3.8, 4.0],
                     [90, 90, 17, 17, 17, 13, 110, 30])
    forward = np.where(t >= 3.3, 3.0, 0.0)          # drive starts at 3.3 s (frame 198)
    rb = te.min_elbow_flexion(_arm_with_flexion(flex), fs, "r", anchor=228, pocket=228,
                              forward=forward)
    assert abs(rb.frame - 192) <= 2                 # start of the hold
    unbounded = te.min_elbow_flexion(_arm_with_flexion(flex), fs, "r", anchor=228, pocket=228,
                                     forward=np.zeros(300))
    assert unbounded.frame > 205                    # without the limit: the dip in the pull


def test_reach_back_falls_back_to_minimum_for_a_brief_v():
    fs = 60.0
    t = np.arange(300) / fs
    flex = np.interp(t, [0, 3.0, 3.3, 3.8, 4.0], [90, 90, 20, 110, 30])  # sharp V at 3.3 s
    rb = te.min_elbow_flexion(_arm_with_flexion(flex), fs, "r", anchor=228, pocket=228,
                              forward=np.zeros(300))
    assert abs(rb.frame - 198) <= 2


# --- elbow flexion from the .mot --------------------------------------------

def test_load_mot_reads_coordinates(tmp_path):
    p = tmp_path / "x.mot"
    p.write_text("Coordinates\nversion=1\nnRows=2\nnColumns=3\ninDegrees=yes\n"
                 "endheader\ntime\tpelvis_tilt\telbow_flex_r\n"
                 "0.0\t1.0\t10.0\n0.0166667\t2.0\t12.5\n")
    t, c = te.load_mot(p)
    assert t.tolist() == [0.0, 0.0166667]
    assert c["elbow_flex_r"].tolist() == [10.0, 12.5]


def test_elbow_flexion_reported_from_mot_at_trc_key_frames():
    fs, markers = synthetic_trial()
    n = len(markers["r_calc_study"])
    mot = {"elbow_flex_r": np.linspace(0.0, 150.0, n)}  # distinct value every frame
    per_frame, _, qa = tm.analyze_markers(markers, fs, "r", mot=mot)
    for row in per_frame.values():
        expected = mot["elbow_flex_r"][row["frame"]]
        assert row["Elbow Flexion (deg)"] == pytest.approx(expected, abs=0.05)
    assert qa["elbow flexion source"].startswith(".mot")


def test_mot_checks_flag_joint_limit_and_artifacts():
    fs = 60.0
    v = np.full(120, 40.0)
    v[30] = 0.0                                     # single-frame drop to the floor
    note = tm.elbow_flexion_checks(v, {"reach back": 30, "pocket": 90}, fs)
    assert "reach back: at joint limit" in note and "reach back: unstable" in note
    assert "pocket" not in note


def test_mot_must_match_trial_length():
    with pytest.raises(ValueError):
        tm.elbow_flexion_from_mot({"elbow_flex_r": np.zeros(10)}, 12)


def test_to_csv_requires_mot_for_all_trials_or_none():
    with pytest.raises(ValueError):
        tm.to_csv(["a.trc", "b.trc"], mots=["a.mot", None])


# --- elbow-based key frames detected from the .mot ---------------------------

def _mot_profile(n=360, fs=60.0):
    """A .mot elbow curve whose reach back and pocket differ from the markers':
    held straight (4-6 deg) from 3.10 s, pocket peak at 3.72 s (frame 223)."""
    t = np.arange(n) / fs
    flex = np.interp(t, [0, 2.9, 3.1, 3.4, 3.55, 3.72, 3.9, 6.0],
                        [80, 80, 6, 4, 2.5, 115, 30, 30])
    return {"elbow_flex_r": flex}


def test_reach_back_from_the_mot_but_pocket_from_markers(elbow_rule_only):
    fs, markers = synthetic_trial()
    per, _, _ = tm.analyze_markers(markers, fs, "r", mot=_mot_profile())
    per_markers, _, _ = tm.analyze_markers(markers, fs, "r")
    # pocket ignores the .mot's differently placed peak (3.72 s, frame 223)
    assert per["power pocket"]["frame"] == per_markers["power pocket"]["frame"]
    # reach back follows the .mot: first moment within 3 deg of its minimum
    # (2.5 deg) in the second before the marker pocket, i.e. <= 5.5 deg,
    # reached on the 6 -> 4 deg hold at 3.175 s (frame 190.5)
    assert abs(per["reach back"]["frame"] - 190.5) <= 1
    assert per["reach back"]["frame"] != per_markers["reach back"]["frame"]


def test_window_edge_check_flags_a_pocket_on_the_edge():
    # pocket window: 0.30 s before the anchor (frame 82) to two frames after it
    on_edge = tm.window_edge_check(100, 82, 30, 105, 40, 60.0, 300)
    assert on_edge == "REVIEW VIDEO: power pocket"
    assert tm.window_edge_check(100, 98, 70, 105, 80, 60.0, 300) == "ok"


def test_shoulder_width_qa_reported():
    fs, markers = synthetic_trial()
    _, _, qa = tm.analyze_markers(markers, fs, "r")
    assert qa["shoulder width change (mm)"].startswith("range 0 (400-400)")


# --- pull onset: reversal vs pause ------------------------------------------

def _hand_from_speed(v, fs=60.0):
    n = len(v)
    wrist = np.c_[np.cumsum(v) / fs, np.full(n, 1.2), np.zeros(n)]
    pelvis = np.c_[np.zeros(n), np.full(n, 0.9), np.zeros(n)]
    return wrist, pelvis


def test_pull_onset_is_the_reversal_when_there_is_no_pause():
    v = np.r_[np.full(40, -0.5), np.linspace(-0.5, 5.0, 50)]   # back, then straight into the drive
    crossing = 40 + int(np.argmin(np.abs(np.linspace(-0.5, 5.0, 50))))
    wrist, pelvis = _hand_from_speed(v)
    frame, kind = tm.pull_onset_detail(wrist, pelvis, DRIVE, 89, 60.0)
    assert kind == "reversal" and abs(frame - crossing) <= 1


def test_pull_onset_ignores_a_slowdown_while_already_moving():
    v = np.r_[np.full(30, -0.4), np.linspace(-0.4, 0.9, 15),   # reversal near frame 34
              np.linspace(0.9, 0.8, 6), np.linspace(0.8, 5.0, 39)]  # dip to 0.8 m/s: not a pause
    wrist, pelvis = _hand_from_speed(v)
    frame, kind = tm.pull_onset_detail(wrist, pelvis, DRIVE, 89, 60.0)
    assert kind == "reversal" and abs(frame - 34) <= 1


def test_pull_onset_type_reported_in_qa():
    fs, markers = synthetic_trial()
    _, _, qa = tm.analyze_markers(markers, fs, "r")
    kind = qa["pull onset type"]
    assert kind in ("reversal", "pause") or kind.startswith("REVIEW")


# --- throw anchor, power pocket window, and release --------------------------

def _hand_markers(n=240, fs=60.0, follow_through=True, stops=True):
    """Thrower walking down +x at 2 m/s. Relative to the pelvis the hand is
    pulled forward (fastest at frame 100) and, if `stops`, ends its forward
    travel soon after. With `follow_through` it then whips sideways at frame
    110, faster in the lab frame than the pull itself."""
    i = np.arange(n)
    pelvis = np.c_[2.0 * i / fs, np.full(n, 0.9), np.zeros(n)]
    forward = 0.6 * np.tanh((i - 100) / 6.0)
    if stops:
        forward = forward - 0.25 * (1 + np.tanh((i - 122) / 5.0))
    side = 1.0 * np.tanh((i - 110) / 3.0) if follow_through else np.zeros(n)
    wrist = pelvis + np.c_[forward, np.full(n, 0.5), side]
    m = {"r_lwrist_study": wrist + [0, 0.01, 0], "r_mwrist_study": wrist - [0, 0.01, 0]}
    for k, off in (("r.ASIS", [0.1, 0, 0.12]), ("L.ASIS", [0.1, 0, -0.12]),
                   ("r.PSIS", [-0.1, 0, 0.05]), ("L.PSIS", [-0.1, 0, -0.05])):
        m[f"{k}_study"] = pelvis + off
    return m, forward


def test_anchor_is_the_pull_through_not_a_faster_follow_through():
    m, _ = _hand_markers()
    assert abs(int(np.argmax(te.wrist_speed(m, 60.0, "r"))) - 110) <= 1   # the trap
    assert abs(te.throw_anchor(m, 60.0, "r").frame - 100) <= 1


def test_anchor_needs_room_before_the_throw_for_the_approach_direction():
    m, _ = _hand_markers(n=240)
    late_start = {k: v[103:] for k, v in m.items()}     # fastest frame 7 frames in
    with pytest.raises(ValueError):
        te.throw_anchor(late_start, 60.0, "r")


def test_pocket_ignores_a_larger_bend_after_the_anchor():
    i = np.arange(200)
    flex = 20 + 70 * np.exp(-((i - 98) / 5.0) ** 2) + 100 * np.exp(-((i - 110) / 4.0) ** 2)
    assert te.max_elbow_flexion({}, 60.0, "r", anchor=100, flex=flex).frame == 98
    assert int(np.argmax(flex)) == 110                  # the follow-through bend is larger


def test_pocket_is_a_peak_not_a_rising_window_edge():
    i = np.arange(200)
    flex = 20 + 30 * np.exp(-((i - 92) / 4.0) ** 2) + 100 * np.exp(-((i - 106) / 4.0) ** 2)
    assert flex[102] > flex[92]                         # the late edge is higher, but rising
    assert te.max_elbow_flexion({}, 60.0, "r", anchor=100, flex=flex).frame == 92


def test_pocket_may_fall_just_after_the_anchor():
    i = np.arange(200)
    flex = 20 + 70 * np.exp(-((i - 102) / 5.0) ** 2)
    assert te.max_elbow_flexion({}, 60.0, "r", anchor=100, flex=flex).frame == 102


def test_release_is_the_last_frame_the_hand_moves_forward():
    m, forward = _hand_markers()
    # last frame before the hand's position relative to the pelvis stops increasing
    after = np.flatnonzero(np.diff(forward)[100:] <= 0)[0] + 100
    release = te.release_frame(m, 60.0, "r").frame
    assert abs(release - after) <= 1


def test_release_without_a_stop_returns_the_window_end_and_is_flagged():
    m, _ = _hand_markers(follow_through=False, stops=False)
    anchor = te.throw_anchor(m, 60.0, "r").frame
    release = te.release_frame(m, 60.0, "r", anchor).frame
    assert release == anchor + 18                       # 0.30 s after the anchor
    assert "release" in tm.window_edge_check(anchor, anchor - 2, 40, release, 60, 60.0, 240)


def test_no_release_flag():
    fs, markers = synthetic_trial()
    per, _, qa = tm.analyze_markers(markers, fs, "r", released=False)
    assert all(v is None for v in per["release"].values())
    assert qa["release"].startswith("no release")
    unbounded = te.plant_full_load(markers, fs, "r", per["power pocket"]["frame"])
    assert per["plant"]["frame"] == unbounded.frame


def test_left_hander_reads_lowercase_mot_coordinate():
    """OpenSim names the left elbow elbow_flex_l, while markers use "L_"."""
    values = np.arange(5.0)
    out = tm.elbow_flexion_from_mot({"elbow_flex_l": values, "elbow_flex_r": -values}, 5, "L")
    assert out.tolist() == values.tolist()


# --- times from the file ------------------------------------------------------

def test_reported_times_come_from_the_time_column():
    fs, markers = synthetic_trial()
    n = len(markers["r_calc_study"])
    time = 10.0 + np.arange(n) / fs                  # a recording that starts at 10 s
    per, step, _ = tm.analyze_markers(markers, fs, "r", time=time)
    base_per, base_step, _ = tm.analyze_markers(markers, fs, "r")
    for event in per:
        assert per[event]["time (s)"] == pytest.approx(base_per[event]["time (s)"] + 10.0)
    assert step["Plant to Pull Timing (ms)"] == base_step["Plant to Pull Timing (ms)"]


# --- plant: final stride, step-through, plant after release -------------------

def test_plant_follows_the_last_descent_on_a_two_lift_approach():
    """Foot moves forward, pauses in the air without touching down, then lifts
    again and drives to the plant at 3.5 s (frame 210). The highest heel point
    is the first lift; the plant must still be the real landing."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    height = np.interp(t, [0, 2.6, 2.85, 3.1, 3.3, 3.5, 10],
                       [0.06, 0.06, 0.40, 0.22, 0.30, 0.06, 0.06])
    for k, below in (("r_calc_study", 0.0), ("r_5meta_study", 0.0), ("r_toe_study", 0.03)):
        markers[k][:, 1] = height - below
    p = te.plant_full_load(markers, fs, "r", pocket=228)
    assert abs(p.frame - 210) <= 1
    assert abs(p.stride_peak - round(3.3 * fs)) <= 2   # top of the LAST descent


def test_plant_finds_a_final_step_landed_on_the_ball_of_the_foot():
    """The final step lands on the forefoot with the heel staying 4.5 cm above
    its height on earlier steps. The heel alone never counts as "on the
    ground" there; the foot's lowest point (the toe) does."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    markers["r_calc_study"][:, 1] += 0.045 * (t >= 3.35)
    p = te.plant_full_load(markers, fs, "r", pocket=228, release=232)
    assert abs(p.stride_peak - round(3.2 * fs)) <= 2           # top of the final lift
    assert 205 <= p.frame <= 216                     # the final landing, not an earlier step


def test_reach_back_is_capped_at_pull_onset(monkeypatch, elbow_rule_only):
    """When the hand reverses (pull onset) before the elbow rule's reach back,
    the pipeline moves reach back to pull onset and rebuilds the drive line
    from it."""
    fs, markers = synthetic_trial()
    free, _, _ = tm.analyze_markers(markers, fs, "r")
    early = free["reach back"]["frame"] - 5                     # hand reverses 5 frames earlier
    monkeypatch.setattr(tm, "pull_onset_detail", lambda *a, **k: (early, "reversal"))
    per, _, qa = tm.analyze_markers(markers, fs, "r")
    assert per["reach back"]["frame"] == qa["pull onset frame"] == early
    assert qa["reach back source"].startswith("capped at pull onset")
    assert qa["drive line frames"][0] == early - 30             # window starts 0.5 s before it


def test_reach_back_left_alone_when_it_precedes_pull_onset(elbow_rule_only):
    fs, markers = synthetic_trial()
    per, _, qa = tm.analyze_markers(markers, fs, "r")
    assert per["reach back"]["frame"] <= qa["pull onset frame"]
    assert qa["reach back source"] == "elbow rule"


def test_plant_after_release_is_found_and_flagged():
    """The thrower releases while the plant foot is still in its final stride;
    it lands 0.25 s after release. The search goes past release to find it."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    warp = np.where(t < 2.9, t, np.where(t < 4.0, 2.9 + (t - 2.9) * 0.6 / 1.1, t - 0.5))
    for k in ("r_calc_study", "r_5meta_study", "r_toe_study"):   # landing moved from 3.5 s to 4.0 s
        markers[k][:, 1] = np.interp(warp, t, markers[k][:, 1])
    p = te.plant_full_load(markers, fs, "r", pocket=228, release=225)
    assert abs(p.frame - 240) <= 2                              # the landing, after release
    assert p.method.startswith("full load, after release")


def test_plant_search_still_ends_at_release_when_the_foot_has_settled():
    fs, markers = synthetic_trial()
    p = te.plant_full_load(markers, fs, "r", pocket=228, release=232)
    assert abs(p.frame - 210) <= 1 and p.method == "full load"


def test_ground_reference_ignores_a_run_up_lower_than_the_final_landing():
    """The vertical coordinate drifts: the whole run-up sits 5 cm below the
    final landing. The final landing still counts as on the ground."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    _lower_foot(markers, 0.05 * (t < 2.9))
    p = te.plant_full_load(markers, fs, "r", pocket=228, release=232)
    assert abs(p.frame - 210) <= 1


def test_plant_foot_check_flags_trail_foot_ahead():
    assert tm.plant_foot_check(0.6) == "ok"
    assert tm.plant_foot_check(-0.5).startswith("REVIEW VIDEO: the trail foot is ahead")
    fs, markers = synthetic_trial()
    _, _, qa = tm.analyze_markers(markers, fs, "r")
    assert qa["plant foot check"] == "ok"


def test_hand_farthest_back_is_the_minimum_along_the_drive_line():
    n = 50
    wrist = np.zeros((n, 3))
    wrist[:, 0] = (np.arange(n) - 30.0) ** 2 / 100 - 0.4
    assert tm.hand_farthest_back(wrist, np.zeros((n, 3)), np.array([1.0, 0, 0]), 5, 45) == 30
    assert tm.hand_farthest_back(wrist, np.zeros((n, 3)), np.array([1.0, 0, 0]), 5, 20) == 20


def test_bent_arm_fallback_triggers_on_a_folding_arm_or_a_recording_start_result():
    behind = np.full(70, -0.5)                                      # hand behind the pelvis
    flex = np.r_[np.linspace(50, 100, 60), np.full(10, 100.0)]  # bends as the hand comes back
    assert tm.bent_arm_reach_back(flex, behind, elbow_reach=2, back=58)    # 48 deg bend
    assert tm.bent_arm_reach_back(flex, behind, elbow_reach=0, back=1)     # starts mid-backswing
    held = np.full(70, 30.0)                                        # extended hold
    assert not tm.bent_arm_reach_back(held, behind, elbow_reach=20, back=40)


def test_bent_arm_fallback_triggers_when_the_hand_is_not_yet_behind_the_pelvis():
    """An extended arm with only a moderate bend still triggers the fallback when
    the hand is level with or ahead of the pelvis at the elbow rule's frame."""
    flex = np.r_[np.full(20, 30.0), np.linspace(30, 45, 50)]   # 15 deg bend: (b) alone misses it
    along = np.linspace(0.3, -0.5, 70)                          # hand moves from ahead to behind
    assert tm.bent_arm_reach_back(flex, along, elbow_reach=10, back=69)     # +0.19 m ahead
    level = along.copy()
    level[10] = 0.0
    assert tm.bent_arm_reach_back(flex, level, elbow_reach=10, back=69)     # level counts
    assert not tm.bent_arm_reach_back(flex, along, elbow_reach=40, back=69)  # already behind


def test_bent_arm_reach_back_is_the_hand_farthest_back(monkeypatch):
    """When the fallback applies, reach back moves to the hand's farthest-back
    point and QA says so."""
    fs, markers = synthetic_trial()
    monkeypatch.setattr(tm, "bent_arm_reach_back", lambda *a, **k: True)
    per, _, qa = tm.analyze_markers(markers, fs, "r")
    L = tm.landmarks(markers, fs, "r")
    s, plant = qa["drive line frames"]
    drive = tm.drive_line(L["pelvis"], s, plant)
    lo = max(0, per["power pocket"]["frame"] - 60)
    assert per["reach back"]["frame"] == tm.hand_farthest_back(
        L["wrist"], L["pelvis"], drive, lo, qa["pull onset frame"])
    assert qa["reach back source"].startswith("hand farthest back")


def test_plant_after_a_step_through_onto_the_trail_foot():
    """The right foot lands at 3.5 s, but the left foot then steps past it
    before release (3.75 s) and the right foot lands again at about 4.0 s.
    The 3.5 s landing was a run-up step; the plant is the later landing."""
    fs, markers = synthetic_trial()
    t = np.arange(len(markers["r_calc_study"])) / fs
    markers["L_calc_study"][:, 0] = 1.5 + 2.4 * np.clip((t - 3.3) / 0.35, 0, 1)   # passes x = 3.4
    lift = 0.15 * np.sin(np.pi * np.clip((t - 3.75) / 0.25, 0, 1))                 # 3.75-4.0 s step
    for k in ("r_calc_study", "r_5meta_study", "r_toe_study"):
        markers[k][:, 1] += lift
        markers[k][:, 0] += 1.0 * np.clip((t - 3.75) / 0.25, 0, 1)
    p = te.plant_full_load(markers, fs, "r", pocket=220, release=225)
    assert abs(p.frame - 240) <= 2
    assert p.method.startswith("full load, after release")
    held = te.plant_full_load(synthetic_trial()[1], fs, "r", pocket=220, release=225)
    assert abs(held.frame - 210) <= 1              # no step-through: the 3.5 s landing stands


def test_plant_after_release_is_reported_as_no_valid_plant(monkeypatch):
    fs, markers = synthetic_trial()
    rel = te.release_frame(markers, fs, "r", te.throw_anchor(markers, fs).frame).frame
    real = te.plant_full_load(markers, fs, "r", pocket=228, release=rel)
    late = real._replace(frame=rel + 5, method="full load, after release (...)")
    monkeypatch.setattr(tm, "plant_full_load", lambda *a, **k: late)
    per, step, qa = tm.analyze_markers(markers, fs, "r")
    assert per["plant"]["time (s)"] == tm.NO_VALID_PLANT
    assert all(v is None for k, v in per["plant"].items() if k != "time (s)")
    for name in tm.PLANT_HEEL_METRICS:
        assert all(per[k][name] is None for k in ("reach back", "power pocket", "release"))
    assert per["release"]["Elbow Flexion (deg)"] is not None      # other metrics stay
    assert all(v is None for v in step.values())
    assert qa["plant check"].startswith(tm.NO_VALID_PLANT)
    assert qa["drive line frames"][1] == per["power pocket"]["frame"]
    assert qa["power pocket relative to plant (ms)"] is None


def test_a_plant_before_release_is_kept():
    fs, markers = synthetic_trial()
    per, step, qa = tm.analyze_markers(markers, fs, "r")
    assert isinstance(per["plant"]["time (s)"], float)
    assert qa["drive line frames"][1] == per["plant"]["frame"]
    assert step["Plant Foot Stride Length (m)"] is not None


def test_plant_kept_when_the_recording_starts_partway_down_the_final_step():
    """The recording begins while the plant foot is still descending to its
    final landing. The landing lies inside the window and must stand; the
    stride peak simply sits on the recording's first frame."""
    fs, markers = synthetic_trial()
    cut = 195                                          # foot descending, landing at 210
    trimmed = {k: v[cut:] for k, v in markers.items()}
    i = np.arange(len(trimmed["r_calc_study"]))
    _lower_foot(trimmed, 0.025 * np.clip((i - 40) / 5, 0, 1))      # sink after release
    p = te.plant_full_load(trimmed, fs, "r", pocket=228 - cut, release=232 - cut)
    assert p.stride_peak == 0
    assert abs(p.frame - (210 - cut)) <= 1 and p.method == "full load"


# --- standstill drives -------------------------------------------------------

def standstill_trial():
    """The synthetic drive thrown without a run-up: the body stays where the
    walk began, the plant heel sits 0.8 m ahead of the trail heel along +x,
    and the arm does the same whip to a pocket near 3.8 s."""
    fs, m = synthetic_trial()
    t = np.arange(len(m["C7_study"])) / fs
    walk = np.clip(t - 2.0, 0, 2.5)
    for k in m:
        m[k][:, 0] -= walk
    n = len(t)
    m["r_calc_study"] = np.c_[np.full(n, 0.5), np.full(n, 0.06), np.full(n, 0.1)]
    m["r_5meta_study"] = m["r_calc_study"] + [0.15, 0, 0]
    m["r_toe_study"] = m["r_calc_study"] + [0.22, -0.03, 0]
    m["L_calc_study"] = np.c_[np.full(n, -0.3), np.full(n, 0.06), np.full(n, -0.1)]
    return fs, m


def test_standstill_detection_separates_the_two_kinds_of_drive():
    fs, run_up = synthetic_trial()
    _, standing = standstill_trial()
    assert not te.is_standstill(run_up, fs)
    assert te.is_standstill(standing, fs)


def test_standstill_drive_reports_only_what_needs_no_plant_or_drive_line():
    fs, markers = standstill_trial()
    per, step, qa = tm.analyze_markers(markers, fs, "r")
    assert qa["drive type"].startswith("standstill")
    assert all(v == tm.NA_STANDSTILL for v in per["plant"].values())
    assert all(v == tm.NA_STANDSTILL for v in step.values())
    shown = ("reach back", "power pocket", "release")
    for name in tm.DRIVE_LINE_METRICS + tm.PLANT_HEEL_METRICS:
        assert all(per[k][name] == tm.NA_STANDSTILL for k in shown)
    for name in ("X-Factor (deg)", "Elbow Flexion (deg)", "Wrist Height (m)"):
        assert all(isinstance(per[k][name], float) for k in shown)
    assert qa["pull onset frame"] == tm.NA_STANDSTILL
    assert qa["drive line frames"] == tm.NA_STANDSTILL
    assert abs(per["power pocket"]["frame"] - 228) <= 2
    assert per["reach back"]["frame"] < per["power pocket"]["frame"] < per["release"]["frame"]
    assert qa["key frames in order"]


def test_heel_line_points_from_trail_heel_to_plant_heel():
    fs, markers = standstill_trial()
    expected = np.array([0.8, 0.0, 0.2]) / np.hypot(0.8, 0.2)   # (0.5, 0.1) minus (-0.3, -0.1)
    np.testing.assert_allclose(te.heel_line(markers, fs, "r", 100), expected, atol=1e-6)


def test_anchor_is_the_pull_through_not_a_faster_fold_into_the_pocket():
    """The hand jumps forward (7 m/s relative to the pelvis) as the arm folds
    into the pocket at frame 92, pauses, then is pulled through more slowly
    (6 m/s) at frame 100. The anchor is the pull-through: the last forward
    peak that reaches 80% of the fastest."""
    m, _ = _hand_markers()
    i = np.arange(240)
    fold = 0.175 * np.tanh((i - 92) / 1.5)                  # peaks at 7 m/s at frame 92
    for k in ("r_lwrist_study", "r_mwrist_study"):
        m[k][:, 0] += fold
    forward, _ = te.hand_forward_speed(m, 60.0, "r")
    assert forward[90:95].max() > forward[98:103].max()     # the fold is faster
    assert abs(te.throw_anchor(m, 60.0, "r").frame - 100) <= 1
    assert abs(te.throw_anchor(m, 60.0, "r", frac=1.01).frame - 92) <= 1   # highest-peak rule


# ------------------------------------------------- IK skeleton (ANGLE SOURCE)

import os  # noqa: E402

import ik_model  # noqa: E402

FRAME = """<PhysicalOffsetFrame name="{name}"><socket_parent>{parent}</socket_parent>
<translation>{t}</translation><orientation>{o}</orientation></PhysicalOffsetFrame>"""


def _joint(kind, name, parent, child, inner, pt="0 0 0", po="0 0 0"):
    frames = (FRAME.format(name=f"{parent}_offset", parent=f"/bodyset/{parent}", t=pt, o=po)
              + FRAME.format(name=f"{child}_offset", parent=f"/bodyset/{child}", t="0 0 0",
                             o="0 0 0"))
    return (f'<{kind} name="{name}"><socket_parent_frame>{parent}_offset'
            f"</socket_parent_frame><socket_child_frame>{child}_offset</socket_child_frame>"
            f"<frames>{frames}</frames>{inner}</{kind}>")


def _axis(name, axis, coord):
    func = ("<LinearFunction><coefficients>1 0</coefficients></LinearFunction>" if coord
            else "<Constant><value>0</value></Constant>")
    return (f'<TransformAxis name="{name}"><coordinates>{coord}</coordinates>'
            f"<axis>{axis}</axis>{func}</TransformAxis>")


def _tiny_model(tmp_path):
    """ground -> pelvis (Z-X-Y rotations, translations) -> arm (pin at (0, 1, 0))."""
    spatial = (_axis("rotation1", "0 0 1", "tilt") + _axis("rotation2", "1 0 0", "list")
               + _axis("rotation3", "0 1 0", "rot") + _axis("translation1", "1 0 0", "pelvis_tx")
               + _axis("translation2", "0 1 0", "pelvis_ty")
               + _axis("translation3", "0 0 1", "pelvis_tz"))
    joints = (_joint("CustomJoint", "ground_pelvis", "ground", "pelvis",
                     f"<SpatialTransform>{spatial}</SpatialTransform>")
              + _joint("PinJoint", "shoulder", "pelvis", "arm",
                       '<coordinates><Coordinate name="flex"/></coordinates>', pt="0 1 0"))
    marker = ('<Marker name="hand"><socket_parent_frame>/bodyset/arm</socket_parent_frame>'
              "<location>1 0 0</location></Marker>")
    path = tmp_path / "tiny.osim"
    path.write_text(f"<OpenSimDocument><Model><JointSet><objects>{joints}</objects></JointSet>"
                    f"<MarkerSet><objects>{marker}</objects></MarkerSet></Model>"
                    "</OpenSimDocument>")
    return ik_model.Model(str(path))


def _q(**deg):
    base = dict(tilt=0.0, list=0.0, rot=0.0, flex=0.0, pelvis_tx=0.0, pelvis_ty=0.0,
                pelvis_tz=0.0)
    base.update(deg)
    return {k: np.array([v]) for k, v in base.items()}


def test_fk_pin_joint_turns_about_its_z_axis_at_the_joint_center(tmp_path):
    model = _tiny_model(tmp_path)
    bodies, centers = model.pose(_q(flex=90, pelvis_tx=2.0))
    assert np.allclose(centers["shoulder"][0], [2, 1, 0])
    assert np.allclose(model.marker(bodies, "hand")[0], [2, 2, 0])   # +x turned to +y


def test_fk_custom_joint_rotations_are_body_fixed_in_order(tmp_path):
    # Body-fixed: R = Rz(tilt) Rx(list). list 90 about the pelvis's own X axis
    # takes the shoulder offset (0, 1, 0) to (0, 0, 1), and tilt 90 about Z
    # leaves that in place. Space-fixed axes (Rx Rz) would give (-1, 0, 0).
    model = _tiny_model(tmp_path)
    _, centers = model.pose(_q(tilt=90, list=90))
    assert np.allclose(centers["shoulder"][0], [0, 0, 1], atol=1e-12)


def test_fk_skips_joints_with_a_missing_coordinate(tmp_path):
    model = _tiny_model(tmp_path)
    q = _q()
    del q["flex"]
    bodies, centers = model.pose(q)
    assert "pelvis" in bodies and "arm" not in bodies and "shoulder" not in centers


def test_angles_come_from_the_skeleton_and_distances_from_the_markers():
    L = pose()
    ik = pose(elbow=np.array([0.5, 1.1, 0.0]), wrist=np.array([0.5, 1.1, 0.3]),
              **{"plant heel": np.array([0.0, 0.05, -0.5])})
    out = tm.per_frame_metrics(L, DRIVE, tm.lateral_axis(DRIVE), 0, "r", ik)
    assert out["Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)"][0] == \
        pytest.approx(-45.0)                                       # skeleton elbow low
    assert out["Forearm Vertical Angle (deg)"][0] == pytest.approx(0.0)
    assert out["Plant Foot to Drive Line Angle (deg)"][0] == pytest.approx(90.0)
    assert out["Wrist Height (m)"][0] == pytest.approx(1.4)            # marker wrist
    assert out["Plant Foot Offset from Pelvis Center Along the Drive Line (m)"][0] == \
        pytest.approx(0.5)                                             # marker heel


def test_without_a_skeleton_every_angle_uses_the_markers():
    L = pose()
    a = tm.per_frame_metrics(L, DRIVE, tm.lateral_axis(DRIVE), 0, "r")
    b = tm.per_frame_metrics(L, DRIVE, tm.lateral_axis(DRIVE), 0, "r", L)
    for name in a:
        if a[name] is not None:
            assert np.allclose(a[name], b[name]), name


def test_pipeline_without_model_reports_marker_angle_source(elbow_rule_only):
    fs, markers = synthetic_trial()
    _, _, qa = tm.analyze_markers(markers, fs, "r")
    assert qa["angle source"].startswith("markers") and qa["IK model fit (mm)"] == "n/a"


def test_to_csv_requires_a_model_for_all_trials_or_none(tmp_path):
    with pytest.raises(ValueError, match="scaled .osim"):
        tm.to_csv(["a.trc", "b.trc"], out=str(tmp_path / "x.csv"), models=["m.osim", None])


REAL = "/path/to/project/data/T9/T9_Drive1"
REAL_MODEL = "/path/to/project/data/T9/LaiUhlrich2022_scaled.osim"


@pytest.mark.skipif(not os.path.exists(REAL_MODEL), reason="scaled model not available")
def test_skeleton_fits_the_trc_markers_on_a_real_trial():
    per_frame, _, qa = tm.analyze(REAL + ".trc", mot=REAL + ".mot", model=REAL_MODEL)
    assert qa["angle source"].startswith("OpenCap IK skeleton")
    assert int(qa["IK model fit (mm)"].split()[1].rstrip(",")) < 40
    markers_only, _, _ = tm.analyze(REAL + ".trc", mot=REAL + ".mot")
    for k in tm.KEY_FRAMES:                       # key frames do not depend on the source
        assert per_frame[k]["frame"] == markers_only[k]["frame"]
        assert per_frame[k]["Wrist Height (m)"] == markers_only[k]["Wrist Height (m)"]
        assert per_frame[k]["Elbow Flexion (deg)"] == markers_only[k]["Elbow Flexion (deg)"]

"""Tests for qa.py (run: python -m pytest test_qa.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qa  # noqa: E402


def _line(n, left, right, z=1.0):
    """Two markers on a horizontal line (Vicon Z up), n frames."""
    return (np.tile([*left, z], (n, 1)).astype(float), np.tile([*right, z], (n, 1)).astype(float))


def test_runs_reports_nexus_frame_numbers():
    mask = np.array([0, 1, 1, 0, 1], bool)
    assert qa.runs(mask, first_frame=10) == [(11, 12), (14, 14)]


def test_arm_reversal_detects_swapped_shoulders_and_uses_back_when_asis_missing():
    n = 10
    rasi, lasi = _line(n, (0.15, 0), (-0.15, 0))
    rsho, lsho = _line(n, (0.2, 0), (-0.2, 0))
    rsho[6:], lsho[6:] = lsho[6:].copy(), rsho[6:].copy()          # labels swap at frame 6
    pts = {"RASI": rasi, "LASI": lasi, "RSHO": rsho, "LSHO": lsho}
    share, judged, mask = qa.arm_reversal(pts)
    assert np.isclose(share, 0.4) and judged == 1.0 and mask[6:].all() and not mask[:6].any()
    pts["LASI"] = np.full((n, 3), np.nan)
    pts["RPSI"], pts["LPSI"] = _line(n, (0.1, -0.1), (-0.1, -0.1))
    share, judged, _ = qa.arm_reversal(pts)
    assert np.isclose(share, 0.4) and judged == 1.0


def test_arm_reversal_without_shoulders_is_not_judged():
    share, judged, mask = qa.arm_reversal({"RASI": np.zeros((3, 3))})
    assert share is None and judged == 0.0 and mask is None


def test_throw_window_centers_on_fastest_plausible_wrist_and_skips_jumps():
    rate, n = 100.0, 300
    t = np.arange(n) / rate
    x = np.zeros((n, 3))
    x[:, 0] = np.cumsum(10.0 * np.exp(-((t - 2.0) / 0.1) ** 2)) / rate   # 10 m/s peak at 2 s
    x[250, 0] += 5.0                                              # a 500 m/s jump
    jumps = np.zeros(n - 1, bool)
    jumps[249:251] = True
    gap = np.zeros((n, 3))
    gap[150:160] = np.nan
    out = qa.throw_window({"RWRA": x, "RSHO": gap}, rate, 1, jumps)
    assert out["throw_frames"] in ((100, 220), (101, 221))      # -1.0 s to +0.2 s around 2 s
    assert out["throw_coverage"]["RWRA"] == 1.0
    assert 0 < out["throw_coverage"]["RSHO"] < 1.0


def test_exclude_drops_listed_frames_in_nexus_numbering():
    import opensim_setup
    x = np.arange(30, dtype=float).reshape(10, 3)
    out = opensim_setup.exclude({"STRN": x, "C7": x}, {"STRN": [[13, 14]]}, first_frame=11)
    assert np.isnan(out["STRN"][2:4]).all() and np.isfinite(out["STRN"][[0, 1, 4]]).all()
    assert np.isfinite(out["C7"]).all() and np.isfinite(x).all()       # input untouched
    try:
        opensim_setup.exclude({"C7": x}, {"STRN": [[1, 2]]}, 1)
    except KeyError:
        pass
    else:
        raise AssertionError("unknown marker should be refused")


def test_harrington_matches_regression_in_a_known_pelvis():
    import opensim_setup as osu
    # pelvis frame = OpenSim axes: x anterior, y up, z right; PW 0.25 m, PD 0.15 m
    rasi, lasi = np.array([0.0, 0.0, 0.125]), np.array([0.0, 0.0, -0.125])
    rpsi, lpsi = np.array([-0.15, 0.0, 0.05]), np.array([-0.15, 0.0, -0.05])
    r, left = osu.harrington(rasi, lasi, rpsi, lpsi)
    want = np.array([-0.24 * 0.15 - 0.0099, -0.30 * 0.25 - 0.0109, 0.33 * 0.25 + 0.0073])
    assert np.allclose(r, want) and np.allclose(left, want * [1, 1, -1])


def test_hip_centers_follow_the_pelvis_and_need_three_markers():
    import opensim_setup as osu
    rng = np.random.default_rng(1)
    tmpl = {m: rng.normal(size=3) * 0.1 for m in osu.PELVIS}
    tmpl["RHJC"], tmpl["LHJC"] = osu.harrington(*(tmpl[m] for m in osu.PELVIS))
    a = np.radians(40)
    rot = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    shift = np.array([1.0, 0.9, -2.0])
    markers = {m: np.tile(tmpl[m] @ rot.T + shift, (3, 1)) for m in osu.PELVIS}
    markers["LASI"][1] = np.nan                                     # three left: still found
    markers["LASI"][2] = markers["RPSI"][2] = np.nan                # two left: not found
    out = osu.hip_centers(markers, tmpl)
    assert np.allclose(out["RHJC"][:2], tmpl["RHJC"] @ rot.T + shift)
    assert np.allclose(out["LHJC"][:2], tmpl["LHJC"] @ rot.T + shift)
    assert np.isnan(out["RHJC"][2]).all()


def test_video_recipe_uses_opencaps_video_ik_and_scaling_weights():
    import xml.etree.ElementTree as ET

    import pytest

    import opensim_setup as osu
    if not (osu.CORE / "IK" / "Setup_IK.xml").exists():
        pytest.skip("needs an opencap-core checkout (OPENCAP_CORE)")
    same = {"C7": "C7_study", "RSHO": "r_shoulder_study", "LSHO": "L_shoulder_study",
            "RASI": "r.ASIS_study", "LASI": "L.ASIS_study", "RPSI": "r.PSIS_study",
            "LPSI": "L.PSIS_study", "RHJC": "RHJC_study", "LHJC": "LHJC_study",
            "RKNE": "r_knee_study", "LKNE": "L_knee_study", "RANK": "r_ankle_study",
            "LANK": "L_ankle_study", "RTOE": "r_toe_study", "LTOE": "L_toe_study",
            "RHEE": "r_calc_study", "LHEE": "L_calc_study", "RELB": "r_lelbow_study",
            "LELB": "L_lelbow_study", "RWRA": "r_lwrist_study", "LWRA": "L_lwrist_study",
            "RWRB": "r_mwrist_study", "LWRB": "L_mwrist_study", "RTHI": "r_thigh1_study",
            "LTHI": "L_thigh1_study", "RTIB": "r_sh1_study", "LTIB": "L_sh1_study"}
    ik = {t.get("name"): float(t.findtext("weight"))
          for t in ET.parse(osu.core_file("Setup_IK.xml")).iter("IKMarkerTask")
          if t.findtext("apply").strip() == "true"}
    assert {m: float(osu.VIDEO_IK[m]) for m in same} == {m: ik[o] for m, o in same.items()}
    assert set(osu.VIDEO_IK) == set(same)                  # nothing OpenCap lacks is tracked
    placer = ET.parse(osu.core_file("Setup_scaling_LaiUhlrich2022.xml")).find(".//MarkerPlacer")
    pw = {t.get("name"): float(t.findtext("weight")) for t in placer.iter("IKMarkerTask")
          if t.findtext("apply").strip() == "true"}
    assert all(float(osu.VIDEO_PLACER[m]) == pw[o] for m, o in same.items() if o in pw)
    assert set(osu.VIDEO_PLACER) == {m for m, o in same.items() if o in pw}


def test_mocap_recipe_reproduces_the_first_run():
    import opensim_setup as osu
    old = {"C7": 5, "RSHO": 5, "LSHO": 5, "CLAV": 5, "STRN": 5, "T10": 5, "RASI": 25,
           "LASI": 25, "RPSI": 25, "LPSI": 25, "RTHI": 4, "LTHI": 4, "RKNE": 20, "LKNE": 20,
           "RTIB": 4, "LTIB": 4, "RANK": 20, "LANK": 20, "RHEE": 7, "LHEE": 7, "RTOE": 7,
           "LTOE": 7, "RUPA": 4, "LUPA": 4, "RELB": 5, "LELB": 5, "RFRM": 4, "LFRM": 4,
           "RWRA": 5, "RWRB": 5, "LWRA": 5, "LWRB": 5}
    assert osu.MOCAP_IK == old and osu.RECIPES["mocap"]["fc"] == 12.0


def test_prepare_ends_the_trial_at_last_frame(tmp_path, monkeypatch):
    import opensim_setup as osu
    n, first = 40, 11
    markers = {"RASI": np.arange(n * 3, dtype=float).reshape(n, 3) / 1000}
    monkeypatch.setattr(osu, "vicon_to_opensim",
                        lambda path: (np.arange(n) / 200.0, 200.0, markers, first))
    t, rate, m = osu.prepare("x.c3d", 30.0, {}, last_frame=30)
    assert len(t) == 20 and len(m["RASI"]) == 20                  # Nexus frames 11-30
    t, rate, m = osu.prepare("x.c3d", 30.0, {})
    assert len(t) == n

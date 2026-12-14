"""Tests for compare.py (run: python -m pytest test_compare.py)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare  # noqa: E402


def test_resample_vectors_and_scalars():
    t = np.array([0.0, 1.0, 2.0])
    out = compare.resample({"x": np.array([[0, 0, 0], [2, 4, 6], [4, 8, 12.0]]),
                            "s": np.array([0.0, 10.0, 20.0])}, t, np.array([0.5, 1.5, 3.0]))
    assert np.allclose(out["x"][:2], [[1, 2, 3], [3, 6, 9]])
    assert np.allclose(out["s"][:2], [5, 15])
    assert np.isnan(out["x"][2]).all() and np.isnan(out["s"][2])


def test_transform_moves_points_but_only_rotates_directions():
    R = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1.0]])
    p = np.array([10.0, 0, 0])
    out = compare.transform({"pelvis": np.array([[1.0, 0, 0]]),
                             "pelvis line": np.array([[1.0, 0, 0]])}, R, p)
    assert np.allclose(out["pelvis"], [[10, 1, 0]])
    assert np.allclose(out["pelvis line"], [[0, 1, 0]])


def test_vicon_to_opensim_axes_are_a_proper_rotation():
    assert np.isclose(np.linalg.det(compare.C), 1.0)
    assert np.allclose(compare.C @ [0, 0, 1], [0, 1, 0])      # Vicon up -> OpenSim up


class _Model:
    """Stand-in for ik_model.Model: one body at the origin, markers at fixed points."""
    markers = {"A": ("b", np.array([1.0, 0, 0])), "B": ("b", np.array([0, 1.0, 0]))}

    def pose(self, coordinates):
        n = len(coordinates["q"])
        return {"b": (np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3)))}, {}

    def marker(self, bodies, name):
        R, p = bodies[self.markers[name][0]]
        return p + R @ self.markers[name][1]


def test_ik_fit_ignores_untracked_and_missing_markers():
    model = _Model()
    q = {"q": np.zeros(3)}
    markers = {"A": np.array([[1.0, 0, 0], [1.0, 0, 0.3], [np.nan] * 3]),
               "B": np.array([[0, 1.0, 0], [0, 1.0, 0], [0, 1.0, 0.4]])}
    rms = compare.ik_fit(model, q, markers, {"A": 10, "B": 0})
    assert np.allclose(rms[:2], [0.0, 0.3]) and np.isnan(rms[2])
    rms = compare.ik_fit(model, q, markers, {"A": 10, "B": 5})
    assert np.isclose(rms[2], 0.4)                           # A missing at frame 2


def test_compare_on_real_drive_reproduces_reported_opencap_values():
    root = Path("/path/to/project/data/T3")
    up = Path("/path/to/project/source_data/Vicon Masters Thesis")
    trc = Path("/path/to/project/outputs/OpenSim/T3/T3_Vicon_Drive1.trc")
    if not (root / "T3_Drive1.trc").exists() or not trc.exists():
        return
    res = compare.compare(root / "T3_Drive1.trc", root / "T3_Drive1.mot",
                          root / "LaiUhlrich2022_scaled.osim",
                          up / "T3/T3/T3 Drive 01.c3d", trc,
                          up / "OpenSim/T3/T3_Vicon_Drive1.mot",
                          up / "OpenSim/T3/T3_vicon_scaled.osim")
    assert abs(res["lag"] - 4.219) < 0.005
    flex = [r for r in res["rows"] if r["metric"] == "Elbow Flexion (deg)"]
    assert all(r["vicon_own"] == r["vicon_aligned"] for r in flex)   # joint angle: no frame
    assert all(np.isfinite(r["vicon_own"]) for r in res["rows"])


def test_vicon_markers_stop_at_last_frame(monkeypatch):
    import sync
    pts = np.arange(10 * 2 * 3, dtype=float).reshape(10, 2, 3)
    monkeypatch.setattr(sync, "read", lambda path: {"points": pts, "rate": 100.0, "units": "mm",
                                                    "labels": ["RASI", "*1"], "first_frame": 5})
    t, m = sync.vicon_markers("x.c3d", last_frame=9)                 # Nexus frames 5-9
    assert len(t) == 5 and m["RASI"].shape == (5, 3) and "*1" not in m
    t, m = sync.vicon_markers("x.c3d")
    assert len(t) == 10


def test_vicon_landmarks_marker_never_recorded():
    """A wrist marker absent from the trial is taken whole from the skeleton."""
    n = 4

    class Model:
        def pose(self, coords):
            c = {k: np.zeros((n, 3)) for k in ("acromial_r", "acromial_l", "elbow_r",
                                                "radius_hand_r")}
            return None, c

        def marker(self, bodies, name):
            return np.full((n, 3), 7.0)

    names = ("RWRB", "RASI", "LASI", "RPSI", "LPSI", "RHEE", "LHEE")
    markers = {m: np.ones((n, 3)) for m in names}
    L, _, filled = compare.vicon_landmarks(Model(), None, markers)
    assert filled["RWRA"].all() and "RWRB" not in filled
    assert np.allclose(L["wrist"], 4.0)

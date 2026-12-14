"""Spot checks, part 2: marker geometry behind the marker-based vs IK elbow flexion difference,
and the plant foot's perpendicular offset measured at the heel vs the toe."""
import pickle
import sys

import numpy as np

sys.path.insert(0, "/path/to/project/work")
import throw_events as te  # noqa: E402
import throw_metrics as tm  # noqa: E402

R = pickle.load(open("/path/to/project/work/all_trials.pkl", "rb"))
FOLDER = {"T9": "T9", "T12": "T12", "T6": "T6", "T13": "T13", "T1": "T1", "T2": "T2",
          "T4": "T4", "T5": "T5", "T7": "T7", "T3": "T3", "T8": "T8",
          "T10": "T10", "T11": "T11"}


def ang(a, b):
    c = np.sum(a * b, -1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    return np.degrees(np.arccos(np.clip(c, -1, 1)))


gap_ik, perp = [], {}
for code, r in R.items():
    for d, t in r["trials"].items():
        if isinstance(t, str):
            continue
        p = f"/path/to/project/data/{FOLDER[code]}/{code}_Drive{d}.trc"
        try:
            _, fs, M = te.load_trc(p)
        except Exception as e:  # noqa: BLE001
            print("skip", p, e)
            continue
        L = tm.landmarks(M, fs)
        for key in ("reach back", "release"):
            f = t["per_frame"][key]["frame"]
            marker = ang(L["shoulder"][f] - L["elbow"][f], L["wrist"][f] - L["elbow"][f])
            gap_ik.append((key, 180 - marker, t["per_frame"][key]["Elbow Flexion (deg)"]))
        f = t["per_frame"]["plant"]["frame"]
        if isinstance(f, int):
            s, e = t["qa"]["drive line frames"]
            drive = tm.drive_line(L["pelvis"], s, e)
            lat = np.array([drive[2], 0.0, -drive[0]])
            lat = lat if np.cross(drive, lat)[1] > 0 else -lat
            heel = (L["plant heel"][f] - L["pelvis"][f]) @ lat
            toe_name = next((n for n in ("r_toe_study", "r_5meta_study") if n in M), None)
            toe = (tm.lowpass(M[toe_name], fs, 12.0)[f] - L["pelvis"][f]) @ lat if toe_name else np.nan
            ref = t["per_frame"]["plant"]["Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)"]
            perp.setdefault(code, []).append((heel, toe, ref))
for key in ("reach back", "release"):
    a = np.array([(m, k) for kk, m, k in gap_ik if kk == key])
    print(key, "marker-based flexion - IK flexion: median %.1f deg, IQR %.1f to %.1f, n %d" % (
        np.median(a[:, 0] - a[:, 1]), *np.percentile(a[:, 0] - a[:, 1], [25, 75]), len(a)))
print("perpendicular offset (heel, toe/5meta, sheet value), medians by thrower:")
for code, rows in perp.items():
    x = np.array(rows, float)
    print(f"  {code}: heel {np.median(x[:, 0]):+.3f} (sheet {np.median(x[:, 2]):+.3f}), "
          f"toe {np.nanmedian(x[:, 1]):+.3f}")

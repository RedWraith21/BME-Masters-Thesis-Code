"""TEST ONLY: compare candidate signed Top-Down scales by where they wrap."""
import pickle
import numpy as np
R = pickle.load(open("/path/to/project/work/all_trials.pkl", "rb"))
TD = "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)"
KF = ("reach back", "power pocket", "release")
def run(wrap):
    zero = (wrap + 180) % 360
    sgn = lambda v: (zero - np.asarray(v, float) + 180) % 360 - 180   # + toward the front
    jumps = win = 0; spans = []
    for code, r in R.items():
        kv = {k: [] for k in KF}
        for t in r["trials"].values():
            if isinstance(t, str): continue
            y = sgn(t["series"][TD]); rt = t["time"] - t["time"][t["per_frame"]["release"]["frame"]]
            j = np.abs(np.diff(y)) > 180; jumps += j.sum(); win += j[(rt[:-1] >= -1) & (rt[:-1] <= 0.5)].sum()
            for k in KF: kv[k].append(float(sgn(t["per_frame"][k][TD])))
        for k in KF:
            v = np.array(kv[k])
            if (v > 90).any() and (v < -90).any() and (v.max() - v.min()) > 180: spans.append(f"{code} {k}")
    return zero, jumps, win, spans
for wrap in (0, 300, 315, 330, 270):
    zero, j, w, s = run(wrap)
    print(f"wrap at current {wrap:3d} (0 = current {zero:3d}): jumps {j:3d}, in throw window {w:3d}; "
          f"key-frame sets split by the wrap: {s}")

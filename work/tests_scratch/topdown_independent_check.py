"""TEST ONLY: recompute the Top-Down angle independently of the pipeline's sign conventions.

"Front" is taken from anatomy, not from coordinate-system handedness: the horizontal direction
from C7 (back of the neck) to the midpoint of the shoulders. The angle is measured at the
throwing shoulder from the direction toward the other shoulder, turning toward that front side.
"""
import sys
import numpy as np
sys.path.insert(0, "/path/to/project/work")
import throw_events as te  # noqa: E402
import throw_metrics as tm  # noqa: E402

def flat(v):
    v = np.array(v, float); v[..., 1] = 0; return v

worst, n, wrong_side = 0.0, 0, 0
for folder, code, drives in [("T9", "T9", range(1, 16)), ("T13", "T13", range(1, 19)),
                             ("T11", "T11", [1, 2, 3, 4, 5]), ("T10", "T10", [1, 2, 3, 4])]:
    for d in drives:
        p = f"/path/to/project/data/{folder}/{code}_Drive{d}.trc"
        per, _, qa = tm.analyze(p, mot=p[:-4] + ".mot")
        t, fs, M = te.load_trc(p); L = tm.landmarks(M, fs)
        ref = flat(L["other shoulder"] - L["shoulder"])               # 0 deg direction
        mid = (L["shoulder"] + L["other shoulder"]) / 2
        front = flat(mid - L["C7"])                                    # chest-facing side
        arm = flat(L["elbow"] - L["shoulder"])
        ref /= np.linalg.norm(ref, axis=1, keepdims=True)
        front -= (front * ref).sum(1, keepdims=True) * ref             # make it perpendicular
        front /= np.linalg.norm(front, axis=1, keepdims=True)
        mine = np.degrees(np.arctan2((arm * front).sum(1), (arm * ref).sum(1))) % 360
        elev = np.degrees(np.arctan2(L["elbow"][:, 1] - L["shoulder"][:, 1],
                                     np.linalg.norm(arm, axis=1)))
        for k in ("reach back", "power pocket", "release"):
            f = per[k]["frame"]
            if elev[f] < -75:                                          # direction undefined
                continue
            pipe = per[k]["Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)"]
            diff = abs((mine[f] - pipe + 180) % 360 - 180)
            worst = max(worst, diff); n += 1
            if diff > 90: wrong_side += 1
print(f"key frames compared: {n}; largest difference from the pipeline: {worst:.2f} deg; "
      f"cases on the opposite side: {wrong_side}")

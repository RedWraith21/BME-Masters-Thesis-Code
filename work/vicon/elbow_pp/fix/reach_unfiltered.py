"""Test only: is the short OpenCap shoulder-wrist distance at the power pocket already in the
unfiltered 2D keypoints? Re-triangulates RShoulder and RWrist from OpenCap's 2D detections
(corrected calibration, no filtering) over PP +- 6 frames (0.1 s) and compares the minimum
distance with OpenCap's filtered .trc keypoints and Vicon's RSHO to wrist-bar midpoint.
Usage (from elbow_pp/): python fix/reach_unfiltered.py"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from fixcal import corrected  # noqa: E402
from kp_match import BODY25, detections, match, trc_keypoints  # noqa: E402
from retri import WHO, U  # noqa: E402
from sync import vicon_markers  # noqa: E402
from tri import cams, triangulate  # noqa: E402

N = list(BODY25)
W = 6

orig, fixed = cams("T3"), corrected(1)
cfg = {(d["thrower"], d["drive"]): d
       for d in json.load(open("config_both_rescale.json"))["drives"]}
rows = []
for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
    if not r["include"]:
        continue
    x = next((x for x in r["rows"] if x["metric"] == "Elbow Flexion (deg)"
              and x["key_frame"] == "power pocket"), None)
    if x is None or x["vicon_time"] is None:
        continue
    d = cfg[(r["thrower"], r["drive"])]
    _, raw = vicon_markers(d["vicon_c3d"])
    if "RWRA" not in raw:
        continue
    tag = f"{r['thrower']}_Drive{r['drive']}"
    X = trc_keypoints(f"{U}/{WHO[r['thrower']]}/{tag}.trc")
    m = [match(orig[c], X, detections(f"{U}/{WHO[r['thrower']]}/Cam{c}/OutputPkl/"
                                       f"{tag}_keypoints.pkl"),
               shifts=np.arange(-0.5, 2.51, 0.05)) for c in (0, 1)]
    i, k = x["frame"], int(round(x["vicon_time"] * 200))
    raw_d, trc_d = [], []
    for f in range(i - W, i + W + 1):
        P = {}
        for n in ("RShoulder", "RWrist"):
            a, b = m[0]["kp"][f, BODY25[n]], m[1]["kp"][f, BODY25[n]]
            if np.isfinite(a).all() and np.isfinite(b).all():
                P[n], _ = triangulate(fixed, a[:2], b[:2])
        if len(P) == 2:
            raw_d.append(np.linalg.norm(P["RShoulder"] - P["RWrist"]) * 1000)
        trc_d.append(np.linalg.norm(X[f][N.index("RShoulder")] - X[f][N.index("RWrist")]) * 1000)
    v = [np.linalg.norm(raw["RSHO"][kk] - (raw["RWRA"][kk] + raw["RWRB"][kk]) / 2) * 1000
         for kk in range(k - 20, k + 21)]
    rows.append(dict(thrower=r["thrower"], drive=r["drive"], raw_min=float(min(raw_d)),
                     trc_min=float(min(trc_d)), vicon_min=float(np.nanmin(v))))
json.dump(rows, open("fix/reach_unfiltered.json", "w"), indent=1)
for t in ("T6", "T3"):
    a = [o for o in rows if o["thrower"] == t]
    for k1, k2 in (("raw_min", "vicon_min"), ("trc_min", "vicon_min"), ("raw_min", "trc_min")):
        dd = np.array([o[k1] - o[k2] for o in a])
        print(f"{t} {k1} - {k2}: {dd.mean():+5.0f} mm (SD {dd.std(ddof=1):3.0f}, n {len(dd)})")

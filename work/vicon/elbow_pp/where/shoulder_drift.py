"""Test: is it the shoulder keypoint that moves? Change from reach back to the power pocket of
the right shoulder's distance to trunk points, OpenCap keypoints vs Vicon markers (frame-free).
Pairs: RShoulder-LShoulder vs RSHO-LSHO; RShoulder-Neck vs RSHO-C7 (different landmark,
change only); RShoulder-RHip vs RSHO-RASI (change only). Also RElbow-LShoulder vs RELB-LSHO.
Usage: python shoulder_drift.py"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from kp_match import BODY25, trc_keypoints  # noqa: E402
from sync import vicon_markers  # noqa: E402

N = list(BODY25)
PAIRS = {"R shoulder - L shoulder": (("RShoulder", "LShoulder"), ("RSHO", "LSHO")),
         "R shoulder - neck/C7": (("RShoulder", "Neck"), ("RSHO", "C7")),
         "R shoulder - R hip/ASIS": (("RShoulder", "RHip"), ("RSHO", "RASI")),
         "R elbow - L shoulder": (("RElbow", "LShoulder"), ("RELB", "LSHO")),
         "R wrist - L shoulder": (("RWrist", "LShoulder"), (None, "LSHO"))}


def dist_oc(K, a, b, idx):
    return float(np.median([np.linalg.norm(K[j][N.index(a)] - K[j][N.index(b)])
                            for j in idx]) * 1000)


def dist_v(raw, a, b, idx):
    pa = (raw["RWRA"] + raw["RWRB"]) / 2 if a is None else raw[a]
    v = [np.linalg.norm(pa[k] - raw[b][k]) for k in idx]
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v) * 1000) if v else np.nan


cfg = {(d["thrower"], d["drive"]): d for d in
       json.load(open("../config_both_rescale.json"))["drives"]}
res = {}
for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
    if not r["include"]:
        continue
    d = cfg[(r["thrower"], r["drive"])]
    _, raw = vicon_markers(d["vicon_c3d"])
    if "RWRA" not in raw:
        continue
    K = trc_keypoints(d["opencap_trc"])
    fr = {}
    for kf in ("reach back", "power pocket"):
        x = next((x for x in r["rows"] if x["key_frame"] == kf
                  and x["metric"] == "Elbow Flexion (deg)"), None)
        if x is None or x["vicon_time"] is None:
            break
        k = int(round(x["vicon_time"] * 200))
        fr[kf] = (range(x["frame"] - 1, x["frame"] + 2), range(k - 3, k + 4))
    if len(fr) < 2:
        continue
    for name, ((oa, ob), (va, vb)) in PAIRS.items():
        oc = [dist_oc(K, oa, ob, fr[kf][0]) for kf in fr]
        vc = [dist_v(raw, va, vb, fr[kf][1]) for kf in fr]
        res.setdefault((r["thrower"], name), []).append(
            (oc[1] - oc[0], vc[1] - vc[0], oc[1], vc[1]))
for (t, name), v in sorted(res.items()):
    v = np.array(v, float)
    print(f"{t} {name:26s} RB->PP change: OpenCap {np.nanmean(v[:, 0]):+5.0f}  "
          f"Vicon {np.nanmean(v[:, 1]):+5.0f}  difference {np.nanmean(v[:, 0] - v[:, 1]):+5.0f} "
          f"(SD {np.nanstd(v[:, 0] - v[:, 1], ddof=1):3.0f})")

"""Test: how strongly does a 2D keypoint error change the triangulated upper-arm length?
At reach back and at the power pocket (OpenCap's 2D detections matched to each .trc frame,
corrected calibration): angle between the shoulder-to-elbow line and each camera's line of
sight to the elbow (near 0 = the upper arm points at that camera), and the change in the
triangulated shoulder-to-elbow distance per pixel of elbow error in each camera (largest over
image directions). Usage (from elbow_pp/): python where/tri_sensitivity.py OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from camproj import TRC_FROM_CHECKER  # noqa: E402
from fixcal import corrected  # noqa: E402
from kp_match import BODY25, detections, match, trc_keypoints  # noqa: E402
from retri import WHO, U  # noqa: E402
from tri import _ray, cams, triangulate  # noqa: E402

orig, fixed = cams("T3"), corrected(1)


def arm(kp0, kp1):
    P = {n: triangulate(fixed, kp0[BODY25[n]][:2], kp1[BODY25[n]][:2]) for n in
         ("RShoulder", "RElbow", "RWrist")}
    return {n: v[0] for n, v in P.items()}, P["RElbow"][1]


def analyse(kp0, kp1):
    if not all(np.isfinite(k[BODY25[n]]).all() for k in (kp0, kp1)
               for n in ("RShoulder", "RElbow", "RWrist")):
        return None
    P, gap = arm(kp0, kp1)
    L = np.linalg.norm(P["RElbow"] - P["RShoulder"]) * 1000
    u = (P["RElbow"] - P["RShoulder"]) / np.linalg.norm(P["RElbow"] - P["RShoulder"])
    out = dict(upper_mm=float(L), elbow_ray_miss_mm=gap)
    for c, kp in enumerate((kp0, kp1)):
        cc, _ = _ray(fixed[c], kp[BODY25["RElbow"]][:2])
        e_chk = TRC_FROM_CHECKER.T @ P["RElbow"] * 1000
        sight = TRC_FROM_CHECKER @ (e_chk - cc)
        sight /= np.linalg.norm(sight)
        out[f"cam{c}_angle_deg"] = float(np.degrees(np.arccos(abs(u @ sight))))
        grads = []
        for dpx in ((1, 0), (0, 1)):
            k0, k1 = kp0.copy(), kp1.copy()
            (k0 if c == 0 else k1)[BODY25["RElbow"], :2] += dpx
            Q, _ = arm(k0, k1)
            grads.append(np.linalg.norm(Q["RElbow"] - Q["RShoulder"]) * 1000 - L)
        out[f"cam{c}_mm_per_px"] = float(np.hypot(*grads))
    return out


def main(out_path):
    rows = []
    for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
        if not r["include"]:
            continue
        tag = f"{r['thrower']}_Drive{r['drive']}"
        X = trc_keypoints(f"{U}/{WHO[r['thrower']]}/{tag}.trc")
        m = [match(orig[c], X, detections(f"{U}/{WHO[r['thrower']]}/Cam{c}/OutputPkl/"
                                           f"{tag}_keypoints.pkl"),
                   shifts=np.arange(-0.5, 2.51, 0.05)) for c in (0, 1)]
        for kf in ("reach back", "power pocket"):
            x = next((x for x in r["rows"] if x["key_frame"] == kf), None)
            if x is None:
                continue
            res = analyse(m[0]["kp"][x["frame"]], m[1]["kp"][x["frame"]])
            if res:
                res.update(thrower=r["thrower"], drive=r["drive"], key_frame=kf)
                rows.append(res)
        print(tag, flush=True)
    json.dump(rows, open(out_path, "w"), indent=1)
    for kf in ("reach back", "power pocket"):
        for t in ("T6", "T3"):
            a = [x for x in rows if x["thrower"] == t and x["key_frame"] == kf]
            print(kf, t, len(a), " ".join(
                f"{k} {np.median([x[k] for x in a]):.1f}" for k in a[0]
                if k not in ("thrower", "drive", "key_frame")))


main(*sys.argv[1:])

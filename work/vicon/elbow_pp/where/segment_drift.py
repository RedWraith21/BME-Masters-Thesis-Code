"""Test: does each observed segment keep its length from reach back to the power pocket?
Frame-free (distances within each system). OpenCap: .trc keypoints RShoulder-RElbow,
RElbow-RWrist, RShoulder-RWrist. Vicon: RSHO-RELB, RELB-wrist-bar midpoint, RSHO-wrist bar.
A real arm keeps its bone lengths, so a change from reach back to the pocket within a system
is measurement (marker or keypoint) movement. Usage: python segment_drift.py OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from kp_match import BODY25, trc_keypoints  # noqa: E402
from sync import vicon_markers  # noqa: E402

N = list(BODY25)


def med(f, idx):
    v = [f(j) for j in idx]
    v = [x for x in v if np.isfinite(x)]
    return float(np.median(v)) if v else np.nan


def main(out_path):
    cfg = {(d["thrower"], d["drive"]): d for d in
           json.load(open("../config_both_rescale.json"))["drives"]}
    rows = []
    for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
        if not r["include"]:
            continue
        d = cfg[(r["thrower"], r["drive"])]
        _, raw = vicon_markers(d["vicon_c3d"])
        if "RWRA" not in raw:
            continue
        K = trc_keypoints(d["opencap_trc"])
        S, E, W = (K[:, N.index(n)] for n in ("RShoulder", "RElbow", "RWrist"))
        wb = (raw["RWRA"] + raw["RWRB"]) / 2
        pts_oc = {"upper": (S, E), "fore": (E, W), "reach": (S, W)}
        pts_v = {"upper": (raw["RSHO"], raw["RELB"]), "fore": (raw["RELB"], wb),
                 "reach": (raw["RSHO"], wb)}
        rec = dict(thrower=r["thrower"], drive=r["drive"])
        for kf, tag in (("reach back", "rb"), ("power pocket", "pp")):
            x = next((x for x in r["rows"] if x["key_frame"] == kf
                      and x["metric"] == "Elbow Flexion (deg)"), None)
            if x is None or x["vicon_time"] is None:
                continue
            i, k = x["frame"], int(round(x["vicon_time"] * 200))
            for seg, (a, b) in pts_oc.items():   # +-1 OpenCap frame, +-3 Vicon frames
                va, vb = pts_v[seg]
                rec[f"oc_{seg}_{tag}"] = med(lambda j, a=a, b=b: np.linalg.norm(a[j] - b[j]),
                                             range(i - 1, i + 2)) * 1000
                rec[f"v_{seg}_{tag}"] = med(lambda j, a=va, b=vb: np.linalg.norm(a[j] - b[j]),
                                            range(k - 3, k + 4)) * 1000
        rows.append(rec)
    json.dump(rows, open(out_path, "w"), indent=1)
    for t in ("T6", "T3"):
        a = [x for x in rows if x["thrower"] == t and "oc_upper_rb" in x and "oc_upper_pp" in x]
        print(f"{t} n={len(a)}")
        for seg in ("upper", "fore", "reach"):
            def m(k, a=a):
                v = np.array([x[k] for x in a], float)
                return np.nanmean(v), np.nanstd(v, ddof=1)
            o_rb, o_pp, v_rb, v_pp = (m(f"{s}_{seg}_{tg}") for s, tg in
                                      (("oc", "rb"), ("oc", "pp"), ("v", "rb"), ("v", "pp")))
            dd = np.array([(x[f"oc_{seg}_pp"] - x[f"oc_{seg}_rb"]) - (x[f"v_{seg}_pp"]
                           - x[f"v_{seg}_rb"]) for x in a], float)
            print(f"  {seg:6s} OpenCap RB {o_rb[0]:4.0f} PP {o_pp[0]:4.0f}"
                  f" | Vicon RB {v_rb[0]:4.0f} PP {v_pp[0]:4.0f}"
                  f" | OpenCap change - Vicon change {np.nanmean(dd):+4.0f}"
                  f" (SD {np.nanstd(dd, ddof=1):.0f})")


main(*sys.argv[1:])

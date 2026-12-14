"""Test: elbow height relative to the shoulder at the power pocket, per source (vertical
distances need no alignment between systems). Negative = elbow below the shoulder.
OpenCap: HRNet keypoints (RElbow - RShoulder), augmented markers (lateral/medial elbow
midpoint - r_shoulder_study), IK skeleton (elbow joint center - shoulder joint center).
Vicon: raw markers (RELB - RSHO) and IK skeleton. Vertical: .trc Y, Vicon Z.
Wrist the same way (w_*: keypoint RWrist, wrist-marker midpoint, wrist joint center, Vicon
wrist-bar midpoint). Usage: python elbow_height.py OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from compare import vicon_landmarks  # noqa: E402
from ik_model import Model  # noqa: E402
from kp_match import BODY25, trc_keypoints  # noqa: E402
from sync import vicon_markers  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402

N = list(BODY25)


def main(out_path):
    cfg = {(d["thrower"], d["drive"]): d for d in
           json.load(open("../config_both_rescale.json"))["drives"]}
    rows = []
    for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
        x = next((x for x in r["rows"] if x["key_frame"] == "power pocket"
                  and x["metric"] == "Elbow Flexion (deg)"), None)
        if not r["include"] or x is None or x["vicon_time"] is None:
            continue
        d, i, tv = cfg[(r["thrower"], r["drive"])], x["frame"], x["vicon_time"]
        _, _, oc = load_trc(d["opencap_trc"])
        K = trc_keypoints(d["opencap_trc"])[i]
        _, q = load_mot(d["opencap_mot"])
        jc, _ = ik_landmarks(Model(d["opencap_osim"]), q, len(oc["r_shoulder_study"]), "r")
        me = (oc["r_lelbow_study"][i] + oc["r_melbow_study"][i]) / 2
        mw = (oc["r_lwrist_study"][i] + oc["r_mwrist_study"][i]) / 2
        rec = dict(thrower=r["thrower"], drive=r["drive"],
                   kp=float((K[N.index("RElbow")][1] - K[N.index("RShoulder")][1]) * 1000),
                   aug=float((me[1] - oc["r_shoulder_study"][i][1]) * 1000),
                   oc_ik=float((jc["elbow"][i][1] - jc["shoulder"][i][1]) * 1000),
                   w_kp=float((K[N.index("RWrist")][1] - K[N.index("RShoulder")][1]) * 1000),
                   w_aug=float((mw[1] - oc["r_shoulder_study"][i][1]) * 1000),
                   w_oc_ik=float((jc["wrist"][i][1] - jc["shoulder"][i][1]) * 1000))
        _, raw = vicon_markers(d["vicon_c3d"])
        k = int(round(tv * 200))
        rec["v_mk"] = float(np.nanmedian(raw["RELB"][k - 3:k + 4, 2]
                                         - raw["RSHO"][k - 3:k + 4, 2]) * 1000)
        rec["w_v_mk"] = np.nan
        if "RWRA" in raw:
            wb = (raw["RWRA"] + raw["RWRB"]) / 2
            rec["w_v_mk"] = float(np.nanmedian(wb[k - 3:k + 4, 2]
                                               - raw["RSHO"][k - 3:k + 4, 2]) * 1000)
        tm, qv = load_mot(d["vicon_mot"])
        j = int(np.argmin(abs(tm - tm[0] - tv)))
        t_trc, _, vmk = load_trc(d["vicon_trc"])
        vmk = {kk: np.array([np.interp(tm - tm[0], t_trc - t_trc[0], v[:, c])
                             for c in range(3)]).T for kk, v in vmk.items()}
        _, jv, _ = vicon_landmarks(Model(d["vicon_osim"]), qv, vmk)
        up = np.array([0, 1, 0])                         # Vicon IK skeleton is in OpenSim Y-up
        rec["v_ik"] = float((jv["elbow"][j] - jv["shoulder"][j]) @ up * 1000)
        rec["w_v_ik"] = float((jv["wrist"][j] - jv["shoulder"][j]) @ up * 1000)
        rows.append(rec)
    json.dump(rows, open(out_path, "w"), indent=1)
    keys = ("kp", "aug", "oc_ik", "v_mk", "v_ik", "w_kp", "w_aug", "w_oc_ik", "w_v_mk", "w_v_ik")
    for t in ("T6", "T3"):
        a = [x for x in rows if x["thrower"] == t]
        print(t, len(a), " ".join(f"{k} {np.nanmean([x[k] for x in a]):+.0f}"
                                  f"({np.nanstd([x[k] for x in a], ddof=1):.0f})" for k in keys))
        b5 = [x for x in a if x["drive"] == 5]
        if b5:
            print("  drive 5:", {k: round(b5[0][k]) for k in keys if np.isfinite(b5[0][k])})


main(*sys.argv[1:])

"""Test only (not adopted): re-solve the right-arm coordinates of OpenCap's IK at the power
pocket with different arm targets, keeping pelvis, legs and lumbar from OpenCap's .mot.

Weighted least squares like OpenSim IK, over arm_flex_r, arm_add_r, arm_rot_r, elbow_flex_r,
pro_sup_r. Arm weights follow OpenCap's Setup_IK.xml (5 per arm marker).
  opencap   : r_lelbow, r_melbow, r_lwrist, r_mwrist study markers (replicates OpenCap)
  no_elbow  : wrist markers only
  kp_elbow  : wrist markers + elbow joint center to OpenCap's elbow keypoint (weight 10)
  kp_arm    : elbow and wrist joint centers to OpenCap's keypoints (weight 10 each),
              wrist markers at weight 1 (forearm rotation)
Usage: python arm_ik_test.py IKVM_DIR OUT.json"""
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

IKVM, OUT = sys.argv[1:3]
sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/elbow_pp", IKVM]
from ik_model import Model  # noqa: E402
from kp_match import BODY25, trc_keypoints  # noqa: E402
from prep import DATA, SESSION, VID  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402

ARM = ("arm_flex_r", "arm_add_r", "arm_rot_r", "elbow_flex_r", "pro_sup_r")
MK = ("r_lelbow_study", "r_melbow_study", "r_lwrist_study", "r_mwrist_study")
NAMES = list(BODY25)
VARIANTS = {
    "opencap": {"r_lelbow_study": 5, "r_melbow_study": 5, "r_lwrist_study": 5,
                "r_mwrist_study": 5},
    "no_elbow": {"r_lwrist_study": 5, "r_mwrist_study": 5},
    "kp_elbow": {"r_lwrist_study": 5, "r_mwrist_study": 5, "JC:elbow_r": 10},
    "kp_arm": {"r_lwrist_study": 1, "r_mwrist_study": 1, "JC:elbow_r": 10,
               "JC:radius_hand_r": 10},
}


def solve(model, q_frame, targets, weights):
    q = {k: np.array([v]) for k, v in q_frame.items()}

    def resid(x):
        for k, v in zip(ARM, x, strict=True):
            q[k] = np.array([v])
        bodies, centers = model.pose(q)
        r = []
        for name, w in weights.items():
            p = centers[name[3:]][0] if name.startswith("JC:") else model.marker(bodies, name)[0]
            r.append(np.sqrt(w) * (p - targets[name]))
        return np.concatenate(r)

    x0 = np.array([q_frame[k] for k in ARM], float)
    return dict(zip(ARM, least_squares(resid, x0, x_scale=10.0).x, strict=True))


def drive(trc, mot, model, i):
    _, _, M = load_trc(trc)
    _, Q = load_mot(mot)
    K = trc_keypoints(trc)[i]
    targets = {n: M[n][i] for n in MK}
    targets["JC:elbow_r"] = K[NAMES.index("RElbow")]
    targets["JC:radius_hand_r"] = K[NAMES.index("RWrist")]
    q_frame = {k: float(np.asarray(v, float)[i]) for k, v in Q.items() if k != "time"}
    out = {"mot": q_frame["elbow_flex_r"]}
    for v, w in VARIANTS.items():
        out[v] = solve(model, q_frame, targets, w)["elbow_flex_r"]
    return out


def main():
    rows, models = [], {}
    cfg = json.load(open("../config_both_rescale.json"))["drives"]
    dec = {(o["thrower"], o["drive"]): o for o in json.load(open("../decompose_rescale.json"))}
    res = json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json"))
    for r in res:
        key = (r["thrower"], r["drive"])
        if not r["include"] or key not in dec:
            continue
        x = next(x for x in r["rows"] if x["metric"] == "Elbow Flexion (deg)"
                 and x["key_frame"] == "power pocket")
        d = next(d for d in cfg if (d["thrower"], d["drive"]) == key)
        m = models.setdefault(d["opencap_osim"], Model(d["opencap_osim"]))
        rec = drive(d["opencap_trc"], d["opencap_mot"], m, x["frame"])
        rec.update(thrower=key[0], drive=key[1], vicon=dec[key]["ik_v"])
        rows.append(rec)
    ref = {r["trial"]: r["ref"] for r in json.load(open(f"{IKVM}/results_all.json"))["rows"]
           if r["kf"] == "PP" and r["angle"] == "Elbow Flexion (deg)"}
    for dd in ("digit", "digit2"):
        for fn in sorted(f for f in os.listdir(f"{IKVM}/{dd}") if f.endswith("_info.json")):
            info = json.load(open(f"{IKVM}/{dd}/{fn}"))
            trial = info["trial"]
            sess, ddir = SESSION[trial.split("_")[0]]
            osim = f"{VID}/{sess}/OpenSimData/Model/LaiUhlrich2022_scaled.osim"
            m = models.setdefault(osim, Model(osim))
            rec = drive(f"{DATA}/{ddir}/{trial}.trc", f"{DATA}/{ddir}/{trial}.mot", m,
                        info["key_frames"]["PP"])
            rec.update(thrower="T9", drive=trial, video_ref=ref.get(trial))
            rows.append(rec)
    json.dump(rows, open(OUT, "w"), indent=1)


main()

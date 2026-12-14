"""Test: which OpenCap point makes the shoulder-to-wrist reach short at the power pocket.

At OpenCap's pocket frame, Vicon is brought onto OpenCap's trunk by a rigid fit (C7, LSHO,
RASI, LASI to C7_study, L_shoulder_study, r.ASIS_study, L.ASIS_study; PSIS left out, Vicon's
are misplaced; the right shoulder is left out because it is under test). Each Vicon frame
within +-0.1 s is fitted the same way, and the frame whose wrist lies closest to OpenCap's
wrist keypoint is used, so a timing error cannot create the difference. Reported per drive:
OpenCap keypoint (RShoulder, RElbow, RWrist) minus Vicon (RSHO, RELB, wrist-bar midpoint),
split into the part along OpenCap's shoulder-to-wrist line (negative = toward the shoulder)
and the rest. Same at reach back as a control.
Usage: python which_point.py OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from kp_match import BODY25, trc_keypoints  # noqa: E402
from sync import vicon_markers  # noqa: E402
from throw_events import load_trc  # noqa: E402

N = list(BODY25)
TRUNK = (("C7", "C7_study"), ("LSHO", "L_shoulder_study"), ("RASI", "r.ASIS_study"),
         ("LASI", "L.ASIS_study"))


def kabsch(A, B):
    """R, p with R a + p ~ b; returns R, p, rms (m)."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    p = cb - R @ ca
    return R, p, float(np.sqrt(np.mean(np.sum((A @ R.T + p - B) ** 2, 1))))


def one(oc, K, raw, i, k0):
    S, E, W = (K[i][N.index(n)] for n in ("RShoulder", "RElbow", "RWrist"))
    B = np.array([oc[o][i] for _, o in TRUNK])
    best = None
    for k in range(max(k0 - 20, 0), min(k0 + 21, len(raw["C7"]))):
        A = np.array([raw[v][k] for v, _ in TRUNK])
        wb = (raw["RWRA"][k] + raw["RWRB"][k]) / 2
        if not (np.isfinite(A).all() and np.isfinite(wb).all()):
            continue
        R, p, rms = kabsch(A, B)
        wv = R @ wb + p
        dist = np.linalg.norm(W - wv)
        if best is None or dist < best[0]:
            best = (dist, k, R, p, rms)
    if best is None:
        return None
    _, k, R, p, rms = best
    v = {"shoulder": R @ raw["RSHO"][k] + p, "elbow": R @ raw["RELB"][k] + p,
         "wrist": R @ ((raw["RWRA"][k] + raw["RWRB"][k]) / 2) + p}
    o = {"shoulder": S, "elbow": E, "wrist": W}
    u = (W - S) / np.linalg.norm(W - S)
    out = dict(dt_ms=(k - k0) * 5, trunk_rms_mm=rms * 1000,
               reach_oc=float(np.linalg.norm(W - S) * 1000),
               reach_v=float(np.linalg.norm(v["wrist"] - v["shoulder"]) * 1000))
    for n in o:
        d = (o[n] - v[n]) * 1000
        out[f"{n}_along"] = float(d @ u)
        out[f"{n}_across"] = float(np.linalg.norm(d - (d @ u) * u))
        out[f"{n}_dist"] = float(np.linalg.norm(d))
    return out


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
        _, _, oc = load_trc(d["opencap_trc"])
        K = trc_keypoints(d["opencap_trc"])
        for kf in ("power pocket", "reach back"):
            x = next((x for x in r["rows"] if x["key_frame"] == kf
                      and x["metric"] == "Elbow Flexion (deg)"), None)
            if x is None or x["vicon_time"] is None:
                continue
            rec = one(oc, K, raw, x["frame"], int(round(x["vicon_time"] * 200)))
            if rec is None:
                print("no usable Vicon frames:", r["thrower"], r["drive"], kf)
                continue
            rec.update(thrower=r["thrower"], drive=r["drive"], key_frame=kf)
            rows.append(rec)
    json.dump(rows, open(out_path, "w"), indent=1)
    for kf in ("power pocket", "reach back"):
        for t in ("T6", "T3"):
            a = [x for x in rows if x["thrower"] == t and x["key_frame"] == kf]
            m = {k: (np.mean([x[k] for x in a]), np.std([x[k] for x in a], ddof=1))
                 for k in a[0] if k not in ("thrower", "drive", "key_frame")}
            print(f"{kf:12s} {t} n={len(a)} " + " ".join(f"{k} {v[0]:+.0f}({v[1]:.0f})"
                                                         for k, v in m.items()))


main(*sys.argv[1:])

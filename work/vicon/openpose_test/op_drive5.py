"""OpenPose vs HRNet (both OpenCap pipelines) vs Vicon for T6 Drive 5 at the power pocket.
Each OpenCap run gets its own key frames (pipeline) and its own sync to Vicon (sync.align).
Usage: python op_drive5.py OP_RESULTS_DIR"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
import throw_metrics as tm  # noqa: E402
from compare import vicon_landmarks  # noqa: E402
from decompose import angle  # noqa: E402
from ik_model import Model  # noqa: E402
from kp_match import BODY25, trc_keypoints  # noqa: E402
from sync import align, vicon_markers  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402

OP = sys.argv[1]
TID = "212e836b-63fd-4c21-a572-b5a20b6f651a"
cfg = next(d for d in json.load(open("/path/to/project/work/vicon/elbow_pp/config_both_rescale.json"))
           ["drives"] if d["thrower"] == "T6" and d["drive"] == 5)
runs = {"HRNet": (cfg["opencap_trc"], cfg["opencap_mot"], cfg["opencap_osim"]),
        "OpenPose": (f"{OP}/MarkerData/PostAugmentation/{TID}.trc",
                     f"{OP}/OpenSimData/Kinematics/{TID}.mot",
                     f"{OP}/OpenSimData/Model/LaiUhlrich2022_scaled.osim")}
N = list(BODY25)
tv_all, raw = vicon_markers(cfg["vicon_c3d"])
tmv, qv = load_mot(cfg["vicon_mot"])
tmv = tmv - tmv[0]
t_trc, _, vmk = load_trc(cfg["vicon_trc"])
vmk = {k: np.array([np.interp(tmv, t_trc - t_trc[0], v[:, c]) for c in range(3)]).T
       for k, v in vmk.items()}
_, jv, _ = vicon_landmarks(Model(cfg["vicon_osim"]), qv, vmk)
wb = (raw["RWRA"] + raw["RWRB"]) / 2
out = {}
for name, (trc, mot, osim) in runs.items():
    pf, _, _ = tm.analyze(trc, mot=mot, model=osim)
    t, fs, oc = load_trc(trc)
    i = pf["power pocket"]["frame"]
    s = align(cfg["vicon_c3d"], trc)
    tvp = (t[i] - t[0]) + s["lag"]               # Vicon time, as in the comparison workbook
    k, j = int(round(tvp * 200)), int(np.argmin(abs(tmv - tvp)))
    K = trc_keypoints(trc)
    _, q = load_mot(mot)
    jc, _ = ik_landmarks(Model(osim), q, len(t), "r")
    S, E, W = (K[:, N.index(n)] for n in ("RShoulder", "RElbow", "RWrist"))
    w = int(0.1 * fs)
    rb = pf["reach back"]["frame"]
    out[name] = dict(
        pp_time=float(t[i] - t[0]), sync_rms_mm=s["rms"] * 1000, lag=s["lag"],
        elbow_ik=float(q["elbow_flex_r"][i]), vicon_ik=float(qv["elbow_flex_r"][j]),
        elbow_sk=float(angle(jc["shoulder"][i], jc["elbow"][i], jc["wrist"][i])),
        vicon_sk=float(angle(jv["shoulder"][j], jv["elbow"][j], jv["wrist"][j])),
        kp_angle=float(angle(S[i], E[i], W[i])),
        kp_upper_pp=float(np.linalg.norm(S[i] - E[i]) * 1000),
        kp_upper_rb=float(np.linalg.norm(S[rb] - E[rb]) * 1000),
        kp_fore_pp=float(np.linalg.norm(E[i] - W[i]) * 1000),
        kp_reach_min=float(min(np.linalg.norm(S[ii] - W[ii]) for ii in range(i - w, i + w + 1))
                           * 1000),
        vicon_reach_min=float(np.nanmin([np.linalg.norm(raw["RSHO"][kk] - wb[kk])
                                         for kk in range(k - 20, k + 21)]) * 1000),
        vicon_upper_pp=float(np.linalg.norm(raw["RSHO"][k] - raw["RELB"][k]) * 1000),
        model_reach=float(np.linalg.norm(jc["shoulder"][i] - jc["wrist"][i]) * 1000),
        vicon_model_reach=float(np.linalg.norm(jv["shoulder"][j] - jv["wrist"][j]) * 1000),
        kp_elbow_height=float((E[i][1] - S[i][1]) * 1000),
        oc_elbow_height=float((jc["elbow"][i][1] - jc["shoulder"][i][1]) * 1000),
        vicon_elbow_height=float((jv["elbow"][j] - jv["shoulder"][j])[1] * 1000),
        metrics_pp={m: v for m, v in pf["power pocket"].items() if m not in ("frame",)})
for k_ in out["HRNet"]:
    if k_ != "metrics_pp":
        print(f"{k_:20s} HRNet {out['HRNet'][k_]:9.2f}   OpenPose {out['OpenPose'][k_]:9.2f}")
json.dump(out, open("op_drive5.json", "w"), indent=1)

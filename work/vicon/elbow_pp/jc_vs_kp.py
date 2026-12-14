"""OpenCap at the power pocket: model joint centers vs OpenCap's own triangulated keypoints."""
import json
import sys

import numpy as np

sys.path.insert(0, "/path/to/project/work/vicon/elbow_pp")
sys.path.insert(0, "/path/to/project/work/vicon")
sys.path.insert(0, "/path/to/project/work")
from decompose import angle  # noqa: E402
from ik_model import Model  # noqa: E402
from kp_match import BODY25, trc_keypoints  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402

cfg = {(d["thrower"], d["drive"]): d for d in json.load(open("config_both_rescale.json"))["drives"]}
res = json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json"))
names = list(BODY25)
rows = []
for r in res:
    if not r["include"]:
        continue
    x = next((x for x in r["rows"] if x["metric"] == "Elbow Flexion (deg)"
              and x["key_frame"] == "power pocket"), None)
    if x is None or x["opencap"] is None:
        continue
    d, i = cfg[(r["thrower"], r["drive"])], x["frame"]
    _, _, oc = load_trc(d["opencap_trc"])
    _, q = load_mot(d["opencap_mot"])
    jc, _ = ik_landmarks(Model(d["opencap_osim"]), q, len(oc["r_shoulder_study"]), "r")
    K = trc_keypoints(d["opencap_trc"])[i]
    kp = {n: K[names.index(m)] for n, m in (("shoulder", "RShoulder"), ("elbow", "RElbow"),
                                            ("wrist", "RWrist"))}
    s, e, w = (kp[n] for n in ("shoulder", "elbow", "wrist"))
    u = (s + w) / 2 - e                       # from elbow toward the S-W midpoint (in arm plane)
    n_plane = np.cross(s - e, w - e)
    n_plane /= np.linalg.norm(n_plane)
    u -= n_plane * (u @ n_plane)
    u /= np.linalg.norm(u)
    rec = dict(t=r["thrower"], d=r["drive"])
    for n in ("shoulder", "elbow", "wrist"):
        dv = (jc[n][i] - kp[n]) * 1000
        rec[n] = float(np.linalg.norm(dv))
        if n == "elbow":
            rec["e_out"] = float(-dv @ u)            # + = away from the S-W line (more folded)
            rec["e_norm"] = float(dv @ n_plane)
    me = (oc["r_lelbow_study"][i] + oc["r_melbow_study"][i]) / 2
    rec["mkE"] = float(np.linalg.norm(me - kp["elbow"]) * 1000)
    rec["mkE_out"] = float(-(me - kp["elbow"]) * 1000 @ u)
    rec["kp_angle"] = float(angle(s, e, w))
    rec["kp_JCelbow"] = float(angle(s, jc["elbow"][i], w))
    rec["sk"] = float(angle(jc["shoulder"][i], jc["elbow"][i], jc["wrist"][i]))
    rec["ua_kp"] = float(np.linalg.norm(s - e) * 1000)
    rec["ua_jc"] = float(np.linalg.norm(jc["shoulder"][i] - jc["elbow"][i]) * 1000)
    rec["fa_kp"] = float(np.linalg.norm(w - e) * 1000)
    rec["fa_jc"] = float(np.linalg.norm(jc["wrist"][i] - jc["elbow"][i]) * 1000)
    rows.append(rec)
    print(" ".join(f"{k}={v:.0f}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()))
for t in ("T6", "T3"):
    A = [x for x in rows if x["t"] == t]
    stats = {k: (np.mean([x[k] for x in A]), np.std([x[k] for x in A], ddof=1))
             for k in A[0] if k not in ("t", "d")}
    print(t, len(A), " ".join(f"{k}={m:.1f}±{s:.1f}" for k, (m, s) in stats.items()))
json.dump(rows, open("jc_vs_kp.json", "w"), indent=1)

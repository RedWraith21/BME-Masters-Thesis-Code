"""Throwers 9 and 12 (no Vicon), power pocket: OpenCap model elbow vs OpenCap's own triangulated keypoints,
and both vs the manual video reference; projected model and keypoint elbows in both views.
Usage: python jc_vs_kp_t9_t12.py IKVM_DIR OUT.json"""
import json
import os
import sys

import numpy as np

IKVM, OUT = sys.argv[1:3]
sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/elbow_pp", IKVM]
from camproj import camera  # noqa: E402
from decompose import angle  # noqa: E402
from ik_model import Model  # noqa: E402
from kp_match import BODY25, trc_keypoints  # noqa: E402
from prep import DATA, SESSION, VID, project, to_checker  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402

ref = {}
for name in ("results_all", "results_raw"):
    for r in json.load(open(f"{IKVM}/{name}.json"))["rows"]:
        if r["kf"] == "PP" and r["angle"] == "Elbow Flexion (deg)":
            ref.setdefault(r["trial"], {})[name] = r["ref"]
names = list(BODY25)
infos = sorted(f"{d}/{f}" for d in ("digit", "digit2") for f in os.listdir(f"{IKVM}/{d}")
               if f.endswith("_info.json"))
rows, models, cams = [], {}, {}
for fn in infos:
    info = json.load(open(f"{IKVM}/{fn}"))
    trial, i = info["trial"], info["key_frames"]["PP"]
    code = trial.split("_")[0]
    sess, ddir = SESSION[code]
    if sess not in models:
        models[sess] = Model(f"{VID}/{sess}/OpenSimData/Model/LaiUhlrich2022_scaled.osim")
        cams[sess] = {c: camera(f"{VID}/{sess}/Videos/{c}/cameraIntrinsicsExtrinsics.pickle")
                      for c in ("Cam0", "Cam1")}
    _, _, oc = load_trc(f"{DATA}/{ddir}/{trial}.trc")
    _, q = load_mot(f"{DATA}/{ddir}/{trial}.mot")
    jc, _ = ik_landmarks(models[sess], q, len(oc["r_shoulder_study"]), "r")
    K = trc_keypoints(f"{DATA}/{ddir}/{trial}.trc")[i]
    kp = {n: K[names.index(m)] for n, m in (("shoulder", "RShoulder"), ("elbow", "RElbow"),
                                            ("wrist", "RWrist"))}
    s, e, w = (kp[n] for n in ("shoulder", "elbow", "wrist"))
    nrm = np.cross(s - e, w - e)
    nrm /= np.linalg.norm(nrm)
    u = (s + w) / 2 - e
    u -= nrm * (u @ nrm)
    u /= np.linalg.norm(u)
    dv = (jc["elbow"][i] - e) * 1000
    me = (oc["r_lelbow_study"][i] + oc["r_melbow_study"][i]) / 2
    rec = dict(trial=trial, frame=int(i),
               ik=float(np.asarray(q["elbow_flex_r"], float)[i]),
               sk=float(angle(jc["shoulder"][i], jc["elbow"][i], jc["wrist"][i])),
               kp=float(angle(s, e, w)),
               kp_JCelbow=float(angle(s, jc["elbow"][i], w)),
               elbow=float(np.linalg.norm(dv)), e_out=float(-dv @ u),
               mkE_out=float(-((me - e) * 1000) @ u),
               shoulder=float(np.linalg.norm(jc["shoulder"][i] - s) * 1000),
               wrist=float(np.linalg.norm(jc["wrist"][i] - w) * 1000),
               ua_jc=float(np.linalg.norm(jc["shoulder"][i] - jc["elbow"][i]) * 1000),
               fa_jc=float(np.linalg.norm(jc["wrist"][i] - jc["elbow"][i]) * 1000),
               ua_kp=float(np.linalg.norm(s - e) * 1000),
               fa_kp=float(np.linalg.norm(w - e) * 1000))
    rec["ref"] = ref.get(trial, {}).get("results_all")
    rec["ref_raw"] = ref.get(trial, {}).get("results_raw")
    shift = np.array(info["shift"])
    rec["px"] = {}
    for c in ("Cam0", "Cam1"):
        P = project(cams[sess][c], to_checker(np.array([e, jc["elbow"][i]]), shift))
        rec["px"][c] = {"kp_elbow": P[0].tolist(), "jc_elbow": P[1].tolist(),
                        "d": float(np.linalg.norm(P[1] - P[0]))}
    rows.append(rec)
json.dump(rows, open(OUT, "w"), indent=1)

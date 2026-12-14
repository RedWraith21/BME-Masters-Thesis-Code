"""Power pocket: split (model skeleton angle - keypoint angle) into the parts from swapping each
keypoint for the model joint center in turn (elbow, then shoulder, then wrist).
Usage: python swap_parts.py IKVM_DIR"""
import json
import os
import sys

import numpy as np

IKVM = sys.argv[1]
sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/elbow_pp", IKVM]
from decompose import angle  # noqa: E402
from ik_model import Model  # noqa: E402
from kp_match import BODY25, trc_keypoints  # noqa: E402
from prep import DATA, SESSION, VID  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402

NAMES = list(BODY25)
KP = (("shoulder", "RShoulder"), ("elbow", "RElbow"), ("wrist", "RWrist"))


def parts(trc, mot, model, i):
    _, _, oc = load_trc(trc)
    _, q = load_mot(mot)
    jc, _ = ik_landmarks(model, q, len(oc["r_shoulder_study"]), "r")
    K = trc_keypoints(trc)[i]
    p = {n: K[NAMES.index(m)] for n, m in KP}
    a0 = angle(p["shoulder"], p["elbow"], p["wrist"])
    out = []
    for n in ("elbow", "shoulder", "wrist"):
        p[n] = jc[n][i]
        a1 = angle(p["shoulder"], p["elbow"], p["wrist"])
        out.append(a1 - a0)
        a0 = a1
    return out


rows = {"T6": [], "T3": [], "T9": []}
cfg = json.load(open("/path/to/project/work/vicon/elbow_pp/config_both_rescale.json"))["drives"]
dec = {(o["thrower"], o["drive"]): o for o in
       json.load(open("/path/to/project/work/vicon/elbow_pp/decompose_rescale.json"))}
res = json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json"))
models = {}
for r in res:
    if not r["include"] or (r["thrower"], r["drive"]) not in dec:
        continue
    x = next(x for x in r["rows"] if x["metric"] == "Elbow Flexion (deg)"
             and x["key_frame"] == "power pocket")
    d = next(d for d in cfg if d["thrower"] == r["thrower"] and d["drive"] == r["drive"])
    m = models.setdefault(d["opencap_osim"], Model(d["opencap_osim"]))
    rows[r["thrower"]].append(parts(d["opencap_trc"], d["opencap_mot"], m, x["frame"]))
for dd in ("digit", "digit2"):
    for fn in sorted(f for f in os.listdir(f"{IKVM}/{dd}") if f.endswith("_info.json")):
        info = json.load(open(f"{IKVM}/{dd}/{fn}"))
        trial = info["trial"]
        sess, ddir = SESSION[trial.split("_")[0]]
        osim = f"{VID}/{sess}/OpenSimData/Model/LaiUhlrich2022_scaled.osim"
        m = models.setdefault(osim, Model(osim))
        rows["T9"].append(parts(f"{DATA}/{ddir}/{trial}.trc", f"{DATA}/{ddir}/{trial}.mot", m,
                                info["key_frames"]["PP"]))
for t, v in rows.items():
    v = np.array(v)
    print(t, len(v), " ".join(f"{n} {m:+.1f} (SD {s:.1f})" for n, m, s in
                              zip(("elbow", "shoulder", "wrist"), v.mean(0), v.std(0, ddof=1), strict=True)),
          f"total {v.sum(1).mean():+.1f}")

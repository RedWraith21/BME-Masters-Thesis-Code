"""Test only: gap-fill the shoulder-to-wrist reach across the pocket, then recompute elbow
flexion from the reach and the segment lengths (law of cosines).
Reach: OpenCap IK skeleton shoulder (GH) to wrist joint-center distance per frame. Filled over
pocket +-HALF frames by a cubic through frames pocket-(HALF+1..HALF+4) and pocket+(HALF+1..
HALF+4). Lengths: OpenCap model, or Vicon rescaled model (Throwers 3 and 6 only). Compared with the
Vicon skeleton angle at the pocket.
Usage: python reach_fill.py"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from ik_model import Model  # noqa: E402
from throw_events import load_mot  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402

VLEN = {"T6": (328, 309), "T3": (310, 292)}


def flex(a, b, d):
    return 180 - np.degrees(np.arccos(np.clip((a * a + b * b - d * d) / (2 * a * b), -1, 1)))


def seg(model):
    coords = {c: np.zeros(1) for jt in model.joints for c in
              ([x[2] for x in jt["axes"] if x[2]] if jt["kind"] == "CustomJoint"
               else jt["axes"] if jt["kind"] == "PinJoint" else [])}
    _, c = model.pose(coords)
    return (float(np.linalg.norm(c["acromial_r"] - c["elbow_r"]) * 1000),
            float(np.linalg.norm(c["elbow_r"] - c["radius_hand_r"]) * 1000))


cfg = {(d["thrower"], d["drive"]): d for d in
       json.load(open("/path/to/project/work/vicon/elbow_pp/config_both_rescale.json"))["drives"]}
dec = {(o["thrower"], o["drive"]): o for o in
       json.load(open("/path/to/project/work/vicon/elbow_pp/decompose_rescale.json"))}
models, rows = {}, []
for key, o in sorted(dec.items()):
    d = cfg[key]
    m = models.setdefault(d["opencap_osim"], Model(d["opencap_osim"]))
    t, q = load_mot(d["opencap_mot"])
    jc, _ = ik_landmarks(m, q, len(t), "r")
    reach = np.linalg.norm(jc["shoulder"] - jc["wrist"], axis=1) * 1000
    r = next(x for x in json.load(open(
        "/path/to/project/work/vicon/comparison_results_both_rescale.json"))
        if (x["thrower"], x["drive"]) == key)
    i = next(x["frame"] for x in r["rows"] if x["key_frame"] == "power pocket")
    a, b = seg(m)
    rec = dict(thrower=key[0], drive=key[1], vicon=o["sk_v"], check=flex(a, b, reach[i]),
               sk_oc=o["sk_oc"])
    for half in (1, 2, 3):
        idx = np.r_[i - half - 4:i - half, i + half + 1:i + half + 5]
        fill = np.polyval(np.polyfit(idx - i, reach[idx], 3), 0.0)
        rec[f"model_{half}"] = flex(a, b, fill)
        rec[f"vlen_{half}"] = flex(*VLEN[key[0]], fill)
    rows.append(rec)
for t in ("T6", "T3"):
    a = [r for r in rows if r["thrower"] == t]
    chk = max(abs(r["check"] - r["sk_oc"]) for r in a)
    s = f"{t} n={len(a)} (law-of-cosines check vs skeleton angle: max |diff| {chk:.2f})"
    for k in ("check", "model_1", "model_2", "model_3", "vlen_1", "vlen_2", "vlen_3"):
        v = np.array([r[k] - r["vicon"] for r in a])
        s += f"\n   {k:8s} vs Vicon skeleton {v.mean():+6.1f} (SD {v.std(ddof=1):4.1f})"
    print(s)
json.dump(rows, open("reach_fill.json", "w"), indent=1)

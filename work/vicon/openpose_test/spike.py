"""Test: is the power-pocket elbow value a brief spike in OpenCap but not in Vicon?
For each drive: OpenCap IK elbow flexion and Vicon IK elbow flexion (at the synced instants)
from 6 frames (0.1 s) before to 6 frames after OpenCap's power pocket.
Usage: python spike.py"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon"]
from throw_events import load_mot  # noqa: E402

cfg = {(d["thrower"], d["drive"]): d for d in
       json.load(open("/path/to/project/work/vicon/elbow_pp/config_both_rescale.json"))["drives"]}
rows = {}
for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
    x = next((x for x in r["rows"] if x["key_frame"] == "power pocket"
              and x["metric"] == "Elbow Flexion (deg)"), None)
    if not r["include"] or x is None or x["vicon_time"] is None:
        continue
    d = cfg[(r["thrower"], r["drive"])]
    to, qo = load_mot(d["opencap_mot"])
    tv, qv = load_mot(d["vicon_mot"])
    to, tv = to - to[0], tv - tv[0]
    i, lag = x["frame"], x["vicon_time"] - x["time"]
    idx = np.arange(i - 6, i + 7)
    oc = np.asarray(qo["elbow_flex_r"], float)[idx]
    vi = np.interp(to[idx] + lag, tv, np.asarray(qv["elbow_flex_r"], float))
    rows[(r["thrower"], r["drive"])] = (oc, vi)
for t in ("T6", "T3"):
    a = [v for k, v in rows.items() if k[0] == t]
    oc = np.array([v[0] for v in a])
    vi = np.array([v[1] for v in a])
    print(f"{t} n={len(a)}  frame offset from PP: " + " ".join(f"{k:+4d}" for k in range(-6, 7, 2)))
    print("   OpenCap   " + " ".join(f"{v:4.0f}" for v in oc.mean(0)[::2]))
    print("   Vicon     " + " ".join(f"{v:4.0f}" for v in vi.mean(0)[::2]))
    print("   gap       " + " ".join(f"{v:+4.0f}" for v in (oc - vi).mean(0)[::2]))
    print("   max over +-0.1 s: OpenCap %.1f, Vicon %.1f, gap %+.1f" %
          (oc.max(1).mean(), vi.max(1).mean(), (oc.max(1) - vi.max(1)).mean()))
b5 = rows[("T6", 5)]
print("Thrower 6 drive 5 OpenCap", np.round(b5[0][::2]), "Vicon", np.round(b5[1][::2]))

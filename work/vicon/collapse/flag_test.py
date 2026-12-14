"""Test only: can bone-length consistency flag the collapse frames without using Vicon?
Per drive, keypoint upper-arm (RShoulder-RElbow) and forearm (RElbow-RWrist) lengths from the
.trc, relative to that drive's median over the whole trial. A frame is flagged when either
deviates by more than THR. Reports flagged frames near the pocket (+-6) and elsewhere.
Usage: python flag_test.py"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/elbow_pp"]
from kp_match import BODY25, trc_keypoints  # noqa: E402

N = list(BODY25)
cfg = {(d["thrower"], d["drive"]): d for d in
       json.load(open("/path/to/project/work/vicon/elbow_pp/config_both_rescale.json"))["drives"]}
res = json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json"))
for thr in (0.15, 0.20, 0.25):
    out = {}
    for r in res:
        if not r["include"]:
            continue
        x = next(x for x in r["rows"] if x["key_frame"] == "power pocket")
        K = trc_keypoints(cfg[(r["thrower"], r["drive"])]["opencap_trc"])
        S, E, W = (K[:, N.index(n)] for n in ("RShoulder", "RElbow", "RWrist"))
        up, fo = np.linalg.norm(S - E, axis=1), np.linalg.norm(E - W, axis=1)
        bad = (np.abs(up / np.median(up) - 1) > thr) | (np.abs(fo / np.median(fo) - 1) > thr)
        i = x["frame"]
        near = bad[max(i - 6, 0):i + 7]
        out.setdefault(r["thrower"], []).append(
            (bool(bad[i]), int(near.sum()), int(bad.sum() - near.sum()), len(bad)))
    for t, v in out.items():
        v = np.array(v)
        print(f"thr {thr:.2f} {t}: pocket frame flagged in {v[:, 0].sum()}/{len(v)} drives;"
              f" flagged within +-6 frames {v[:, 1].mean():.1f}/13;"
              f" elsewhere {v[:, 2].mean():.1f} of {v[:, 3].mean() - 13:.0f} frames")

"""Per-angle error summary of marker and IK angles against the video reference.
Paired difference = |marker error| - |IK error| (positive favors IK); its 95% CI comes from a
bootstrap that resamples whole drives, since the key frames of one drive share a recording.

Usage: python -I stats2.py RESULTS.json"""
import json
import sys
from collections import defaultdict

import numpy as np

SEED, N_BOOT = 20261119, 5000
SHORT = {"Elbow Flexion (deg)": "Elbow Flexion",
         "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)": "Elbow-Shoulder Side View",
         "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)": "Elbow-Shoulder Top-Down",
         "Forearm Vertical Angle (deg)": "Forearm Vertical",
         "X-Factor (deg)": "X-Factor",
         "Shoulder Line to Drive Line Angle (deg)": "Shoulder Line to Drive Line",
         "Spine Tilt from Vertical Along the Drive Line (deg)": "Spine Tilt",
         "Plant Foot to Drive Line Angle (deg)": "Plant Foot to Drive Line"}


def wrap(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def summarize(rows):
    trials = np.array([r["trial"] for r in rows])
    ref = np.array([r["ref"] for r in rows], float)
    em, ei = wrap(np.array([r["marker"] for r in rows], float) - ref), \
        wrap(np.array([r["ik"] for r in rows], float) - ref)
    gap = wrap(np.array([r["marker"] for r in rows], float) - np.array([r["ik"] for r in rows], float))
    diff = np.abs(em) - np.abs(ei)
    groups = [np.flatnonzero(trials == t) for t in np.unique(trials)]
    rng = np.random.default_rng(SEED)
    boot = [np.mean(np.concatenate([diff[groups[i]] for i in rng.integers(len(groups), size=len(groups))]))
            for _ in range(N_BOOT)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n=len(rows), drives=len(groups),
                mk=(em.mean(), em.std(ddof=1), np.abs(em).mean()),
                ik=(ei.mean(), ei.std(ddof=1), np.abs(ei).mean()),
                diff=(diff.mean(), lo, hi), win=np.mean(np.abs(ei) < np.abs(em)),
                gap=np.median(np.abs(gap)))


def main():
    data = json.load(open(sys.argv[1]))
    by = defaultdict(list)
    for r in data["rows"]:
        if r["ref"] is not None and r["marker"] is not None and r["ik"] is not None:
            by[r["angle"]].append(r)
            by[(r["angle"], r["kf"])].append(r)
    print(f"{'angle':30s} {'n':>4s} {'dr':>3s} | {'marker bias/SD/|err|':>21s} | "
          f"{'IK bias/SD/|err|':>21s} | {'|mk|-|ik| [95% CI]':>22s} | IK closer | med |mk-ik|")
    for a, name in SHORT.items():
        for key, lab in ((a, name), *(((a, kf), f"  {kf}") for kf in ("RB", "PP", "REL"))):
            if len(by[key]) < 3:
                continue
            s = summarize(by[key])
            print(f"{lab:30s} {s['n']:4d} {s['drives']:3d} | "
                  f"{s['mk'][0]:+6.1f} {s['mk'][1]:6.1f} {s['mk'][2]:6.1f} | "
                  f"{s['ik'][0]:+6.1f} {s['ik'][1]:6.1f} {s['ik'][2]:6.1f} | "
                  f"{s['diff'][0]:+5.1f} [{s['diff'][1]:+5.1f}, {s['diff'][2]:+5.1f}] | "
                  f"{s['win']:8.0%} | {s['gap']:6.1f}")


if __name__ == "__main__":
    main()

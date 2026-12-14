"""The video reference (Throwers 9 and 12): IK error (IK - reference) per variant for the arm angles, by key frame,
and the paired change in |error| against the unchanged recipe (positive = variant closer), with
a 95% CI from resampling whole drives. Usage: python videoref_summary.py base.json V=FILE ..."""
import json
import sys

import numpy as np

ANGLES = {"Elbow Flexion (deg)": "Elbow Flexion",
          "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)": "Side View",
          "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)": "Top-Down",
          "Forearm Vertical Angle (deg)": "Forearm Vertical",
          "X-Factor (deg)": "X-Factor",
          "Shoulder Line to Drive Line Angle (deg)": "Shoulder Line"}
SEED, N_BOOT = 20261130, 3000


def wrap(x):
    return (np.asarray(x, float) + 180) % 360 - 180


def load(path):
    out = {}
    for r in json.load(open(path))["rows"]:
        if r["ref"] is not None and r["ik"] is not None and r["angle"] in ANGLES:
            out[(r["trial"], r["kf"], r["angle"])] = float(wrap(r["ik"] - r["ref"]))
    return out


def main():
    base = load(sys.argv[1])
    runs = {"base": base, **{a.split("=")[0]: load(a.split("=")[1]) for a in sys.argv[2:]}}
    rng = np.random.default_rng(SEED)
    print(f"{'angle':18s} {'kf':4s}" + "".join(f"{n:>24s}" for n in runs))
    print(f"{'':23s}" + "".join(f"{'bias  |err|  chg[CI]':>24s}" for _ in runs))
    for a, short in ANGLES.items():
        for kf in ("RB", "PP", "REL"):
            keys = sorted(k for k in base if k[1] == kf and k[2] == a
                          and all(k in r for r in runs.values()))
            if len(keys) < 5:
                continue
            trials = np.array([k[0] for k in keys])
            groups = [np.flatnonzero(trials == t) for t in np.unique(trials)]
            cells = []
            for name, r in runs.items():
                e = np.array([r[k] for k in keys])
                cell = f"{e.mean():+6.1f} {np.abs(e).mean():5.1f}"
                if name != "base":
                    d = np.abs([base[k] for k in keys]) - np.abs(e)
                    boot = [d[np.concatenate([groups[i] for i in
                                              rng.integers(len(groups), size=len(groups))])].mean()
                            for _ in range(N_BOOT)]
                    lo, hi = np.percentile(boot, [2.5, 97.5])
                    cell += f" {d.mean():+4.1f}[{lo:+.0f},{hi:+.0f}]"
                cells.append(f"{cell:>24s}")
            print(f"{short:18s} {kf:4s}" + "".join(cells) + f"  n={len(keys)}")


if __name__ == "__main__":
    main()

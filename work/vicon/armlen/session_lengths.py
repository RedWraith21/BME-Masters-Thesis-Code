"""Arm segment lengths per session from the drives (adopted 2026-11-30 as the length source for
candidates 1 and 2).
Keypoint distances GH-elbow and elbow-wrist (right arm, triangulated keypoints) per frame;
standing-hold frames left out: right wrist keypoint (12 Hz) slower than 0.25 m/s and at or above
the right elbow keypoint. Median over the remaining frames of each valid drive, then over the
drives. Total arm = 0.332 x height (Winter), split by those proportions.
Check: a session whose upper-arm/forearm ratio lies more than 3 scaled MADs from the median of
the sessions is flagged.
Usage: python session_lengths.py OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work"]
from metrics_export_analyze import THROWERS  # noqa: E402
from throw_events import load_trc, lowpass  # noqa: E402

DATA = "/path/to/project/data"
# height_m from each session's OpenCap sessionMetadata
HEIGHT = {"T9": 1.83, "T12": 1.83, "T6": 1.88, "T13": 1.60, "T1": 1.75, "T2": 1.70, "T4": 1.73,
          "T5": 1.63, "T7": 1.75, "T3": 1.83, "T8": 1.63, "T10": 1.90, "T11": 1.78}
WINTER_ARM = 0.332
HOLD_SPEED = 0.25                                   # m/s


def fill(x):
    x = x.copy()
    for j in range(3):
        bad = ~np.isfinite(x[:, j])
        if bad.any() and (~bad).any():
            x[bad, j] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad, j])
    return x


def drive_lengths(path):
    """(upper arm, forearm) medians in mm and the fraction of hold frames left out."""
    _, fs, m = load_trc(path)
    ua = np.linalg.norm(m["RShoulder"] - m["RElbow"], axis=1) * 1000
    fa = np.linalg.norm(m["RElbow"] - m["RWrist"], axis=1) * 1000
    w, e = lowpass(fill(m["RWrist"]), fs), lowpass(fill(m["RElbow"]), fs)
    speed = np.linalg.norm(np.gradient(w, 1 / fs, axis=0), axis=1)
    keep = ~((speed < HOLD_SPEED) & (w[:, 1] >= e[:, 1]))
    return np.nanmedian(ua[keep]), np.nanmedian(fa[keep]), 1 - keep.mean()


def main(out):
    res = {}
    for code, folder, _, n, bad, _ in THROWERS:
        per = [drive_lengths(f"{DATA}/{folder}/{code}_Drive{d}.trc")
               for d in range(1, n + 1) if d not in bad]
        a, b = np.median([p[:2] for p in per], axis=0)
        total = WINTER_ARM * HEIGHT[code] * 1000
        res[code] = dict(upper_arm_mm=total * a / (a + b), forearm_mm=total * b / (a + b),
                         ratio=a / b, hold_left_out=float(np.mean([p[2] for p in per])))
    ratios = [r["ratio"] for r in res.values()]
    mid = np.median(ratios)
    mad = 1.4826 * np.median([abs(x - mid) for x in ratios])
    for code, r in res.items():
        r["flag"] = bool(abs(r["ratio"] - mid) / mad > 3)
        print(f"{code:4s} {r['upper_arm_mm']:5.0f} / {r['forearm_mm']:5.0f}  ratio "
              f"{r['ratio']:.2f}  hold left out {100 * r['hold_left_out']:3.0f}%"
              f"{'  FLAG' if r['flag'] else ''}")
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

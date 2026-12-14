"""Candidate right-arm lengths (GH-elbow / elbow-wrist, mm) for Throwers 3 and 6 vs Vicon's model:
height ratios (Winter: 0.186 H, 0.146 H); keypoints at the neutral scaling window; keypoint
medians over every frame of every drive; and the drive-median split rescaled to Winter's total
(0.332 H). Usage: python length_sources.py"""
import glob
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/shoulder"]
from make_shoulder_test import scale_time_range  # noqa: E402
from throw_events import load_trc  # noqa: E402

U = "/path/to/project/source_data/Corrected Drive Data"
VICON = {"T6": (327.6, 308.9), "T3": (309.8, 292.2)}
OPENCAP = {"T6": (341.3, 315.3), "T3": (366.6, 263.8)}


def dist(m, a, b):
    return np.linalg.norm(m[a] - m[b], axis=-1) * 1000


def height(th):
    for line in open(f"{U}/{th}/sessionMetadata.yaml"):
        key, _, val = line.partition(":")
        if key.strip() == "height_m":
            return float(val)


for th, pre in (("T6", "T6"), ("T3", "T3")):
    h = height(th)
    (t0, t1), _ = scale_time_range(f"{U}/{th}/neutral.trc")
    t, _, m = load_trc(f"{U}/{th}/neutral.trc")
    k = (t >= t0 - 1e-6) & (t <= t1 + 1e-6)
    neutral = (np.median(dist(m, "RShoulder", "RElbow")[k]),
               np.median(dist(m, "RElbow", "RWrist")[k]))
    ua, fa = [], []
    for f in sorted(glob.glob(f"{U}/{th}/{pre}_Drive*.trc")):
        _, _, m = load_trc(f)
        ua.append(np.nanmedian(dist(m, "RShoulder", "RElbow")))
        fa.append(np.nanmedian(dist(m, "RElbow", "RWrist")))
    drives = (np.median(ua), np.median(fa))
    total = 332 * h
    rows = {"OpenCap now": OPENCAP[th], "height only": (186 * h, 146 * h),
            "neutral keypoints": neutral, "drive keypoints": drives,
            "drive split x height total": tuple(total * x / sum(drives) for x in drives)}
    v = VICON[th]
    print(f"{th}: Vicon {v[0]:.0f} / {v[1]:.0f}")
    for name, (a, b) in rows.items():
        print(f"  {name:27s} {a:5.0f} / {b:5.0f}   minus Vicon {a - v[0]:+5.0f} / {b - v[1]:+5.0f}"
              f"   ratio {a / b:.2f}")

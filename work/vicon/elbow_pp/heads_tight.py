"""Add tight head boxes to overlay point files: per detected person, a box over the head only
(nose, eyes, ears), from 1.5 d above the head center to 0.65 d below it (just above the chin),
half-width max(0.75 d, 1.2 x keypoint spread / 2, 45 px); d = head center to neck distance
(70 px when the neck is missing).
Usage: python heads_tight.py OV.json ..."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kp_match import detections  # noqa: E402

U = "/path/to/project/source_data/Corrected Drive Data"
HEAD = (0, 15, 16, 17, 18)


def boxes(det):
    out = []
    for p in det:
        pts = p[list(HEAD), :2]
        pts = pts[np.isfinite(pts).all(1)]
        neck = p[1, :2]
        if len(pts) == 0:
            if not np.isfinite(neck).all():
                continue
            c, d, spread = neck - [0, 70], 70.0, 0.0     # no face points: box above the neck
        else:
            c = pts.mean(0)
            d = float(np.linalg.norm(c - neck)) if np.isfinite(neck).all() else 70.0
            spread = float(np.ptp(pts, axis=0).max()) if len(pts) > 1 else 0.0
        d = max(d, 35.0)
        hw = max(0.75 * d, 0.6 * spread, 45.0)
        out.append([float(c[0] - hw), float(c[1] - 1.5 * d), float(c[0] + hw), float(c[1] + 0.65 * d)])
    return out


for path in sys.argv[1:]:
    ov = json.load(open(path))
    who = {"T6": "T6", "T3": "T3"}[ov["thrower"]]
    D = [detections(f"{U}/{who}/Cam{c}/OutputPkl/{ov['thrower']}_Drive{ov['drive']}_keypoints.pkl") for c in (0, 1)]
    for r in ov["frames"]:
        for c, cam in enumerate(r["cams"]):
            cam["heads_tight"] = boxes(D[c][cam["video_frame"]])
    json.dump(ov, open(path, "w"), indent=1)
print("done", len(sys.argv) - 1)

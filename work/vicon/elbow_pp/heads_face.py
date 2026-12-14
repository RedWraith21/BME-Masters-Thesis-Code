"""Add face-only mask boxes to overlay point files: per detected person, a box covering the eyes,
nose, ears and mouth. e = eye-midpoint-to-nose distance (at least 0.15 x head-to-neck distance and
8 px): x from the outermost face keypoint - 1.2 e to the other + 1.2 e; y from the highest face
keypoint - 1.4 e (eyebrows) to max(nose + 2.4 e (mouth), ear + 1.2 e (lobes)), each side padded
4 px. A person with no face keypoints gets a box above the neck as before.
Usage: python heads_face.py OV.json ..."""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from kp_match import detections  # noqa: E402

U = "/path/to/project/source_data/Corrected Drive Data"
NOSE, EYES, EARS, NECK = 0, (15, 16), (17, 18), 1


def ok(p):
    return np.isfinite(p).all()


def boxes(det):
    out = []
    for p in det:
        P = p[:, :2]
        face = [P[i] for i in (NOSE,) + EYES + EARS if ok(P[i])]
        neck = P[NECK]
        if not face:
            if ok(neck):
                out.append([float(neck[0] - 50), float(neck[1] - 150), float(neck[0] + 50), float(neck[1] - 10)])
            continue
        face = np.array(face)
        c = face.mean(0)
        d = float(np.linalg.norm(c - neck)) if ok(neck) else 70.0
        eyes = [P[i] for i in EYES if ok(P[i])]
        e = float(np.linalg.norm(np.mean(eyes, 0) - P[NOSE])) if eyes and ok(P[NOSE]) else 0.0
        e = max(e, 0.15 * d, 8.0)
        x0, x1 = face[:, 0].min() - 1.2 * e - 4, face[:, 0].max() + 1.2 * e + 4
        y0 = face[:, 1].min() - 1.4 * e - 4
        bottoms = [P[NOSE][1] + 2.4 * e] if ok(P[NOSE]) else [face[:, 1].max() + 2.8 * e]
        bottoms += [P[i][1] + 1.2 * e for i in EARS if ok(P[i])]
        out.append([float(x0), float(y0), float(x1), float(max(bottoms) + 4)])
    return out


for path in sys.argv[1:]:
    ov = json.load(open(path))
    who = {"T6": "T6", "T3": "T3"}[ov["thrower"]]
    D = [detections(f"{U}/{who}/Cam{c}/OutputPkl/{ov['thrower']}_Drive{ov['drive']}_keypoints.pkl") for c in (0, 1)]
    for r in ov["frames"]:
        for c, cam in enumerate(r["cams"]):
            cam["heads_face"] = boxes(D[c][cam["video_frame"]])
    json.dump(ov, open(path, "w"), indent=1)
print("done", len(sys.argv) - 1)

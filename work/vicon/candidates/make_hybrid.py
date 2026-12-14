"""Combination v3.1 (test only): per-frame blend of two IK solutions on the same arm-scaled
model. Folded arm: Combination v1 (c3_combo, elbow keypoint). Extended arm: Candidate 1 v1.1
(c1_w050, augmented arm markers x0.5, no keypoints). Weight on v1 per frame
w = clip((F - 45) / 30, 0, 1), F = mean elbow_flex_r of the two solutions (deg): v1 alone above
75 deg, the extended-arm solution alone below 45 deg, linear between. Every coordinate is blended
with the same weight. Settings fixed before any result.
v3.2 (added after seeing v3.1, whose in-between frames gave forearm angles outside both
solutions' range): hard switch, the whole coordinate set from v1 when F >= 60 deg, else from the
extended-arm solution.
Usage: python make_hybrid.py OUT_DIR"""
import sys
from pathlib import Path

import numpy as np

K = Path("/path/to/project/source_data/Vicon Masters Thesis/OpenSim Candidates")
FOLDED, EXTENDED, LO, HI = "c3_combo", "c1_w050", 45.0, 75.0


def read(path):
    lines = path.read_text().splitlines()
    end = next(i for i, x in enumerate(lines) if x.strip() == "endheader")
    cols = lines[end + 1].split("\t")
    data = np.array([[float(v) for v in x.split()] for x in lines[end + 2:] if x.strip()])
    return lines[:end + 2], cols, data


def main(out):
    out = Path(out)
    n = 0
    for f in sorted((K / FOLDED).glob("*/Kinematics/*.mot")):
        head, cols, a = read(f)
        _, cols_b, b = read(K / EXTENDED / f.relative_to(K / FOLDED))
        assert cols == cols_b and a.shape == b.shape and np.allclose(a[:, 0], b[:, 0])
        j = cols.index("elbow_flex_r")
        w = np.clip(((a[:, j] + b[:, j]) / 2 - LO) / (HI - LO), 0, 1)[:, None]
        hard = ((a[:, j] + b[:, j]) / 2 >= (LO + HI) / 2)[:, None]
        for name, wt in (("v3_1", w), ("v3_2", hard.astype(float))):
            mix = a.copy()
            mix[:, 1:] = wt * a[:, 1:] + (1 - wt) * b[:, 1:]
            dst = out / name / f.relative_to(K / FOLDED)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("\n".join(head) + "\n" + "\n".join(
                "\t".join(f"{v:16.8f}" for v in row) for row in mix) + "\n")
        n += 1
    print(n, "files")


if __name__ == "__main__":
    main(sys.argv[1])

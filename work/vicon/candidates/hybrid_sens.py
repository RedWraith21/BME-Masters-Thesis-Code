"""Sensitivity of Combination v3.2 to its switch angle: hard switch at 50 and 70 deg (v3.2 uses 60).
Usage: python hybrid_sens.py OUT_DIR"""
import sys
from pathlib import Path


from make_hybrid import EXTENDED, FOLDED, K, read

out = Path(sys.argv[1])
for f in sorted((K / FOLDED).glob("*/Kinematics/*.mot")):
    head, cols, a = read(f)
    _, _, b = read(K / EXTENDED / f.relative_to(K / FOLDED))
    j = cols.index("elbow_flex_r")
    for cut in (50, 70):
        hard = ((a[:, j] + b[:, j]) / 2 >= cut)[:, None].astype(float)
        mix = a.copy()
        mix[:, 1:] = hard * a[:, 1:] + (1 - hard) * b[:, 1:]
        dst = out / f"v3_2_s{cut}" / f.relative_to(K / FOLDED)
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text("\n".join(head) + "\n" + "\n".join(
            "\t".join(f"{v:16.8f}" for v in row) for row in mix) + "\n")

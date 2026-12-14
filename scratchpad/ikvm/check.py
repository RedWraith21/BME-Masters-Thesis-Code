"""Triangulate one image's marks (original px, both views): ray gap per point and segment
lengths, as a consistency check on the marking."""
import sys

import os

import numpy as np

marks_path, image = sys.argv[1:3]
sys.argv = [sys.argv[0], "digit2"]
sys.path.insert(0, "/path/to/project/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare import SESSION, VID, camera, triangulate  # noqa: E402

code = image.split("_")[0]
cams = {v: camera(f"{VID}/{SESSION[code][0]}/Videos/{v}/cameraIntrinsicsExtrinsics.pickle")
        for v in ("Cam0", "Cam1")}
uv = {}
for line in open(marks_path):
    p = line.split()
    if len(p) == 5 and p[0] == image:
        uv.setdefault(p[2], {})[p[1]] = (float(p[3]), float(p[4]))
P = {}
for pt, views in uv.items():
    if len(views) == 2:
        P[pt], gap = triangulate(cams, views)
        print(f"{pt:6s} gap {gap:5.0f} mm")
for a, b in (("RS", "LS"), ("RS", "RE"), ("RE", "RW"), ("RH", "LH"), ("RS", "RH"), ("LS", "LH")):
    if a in P and b in P:
        print(f"{a}-{b} {np.linalg.norm(P[a] - P[b]):5.0f} mm")

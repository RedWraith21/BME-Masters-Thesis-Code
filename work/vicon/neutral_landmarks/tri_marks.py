"""Triangulate the hand-marked joint centers (final_marks.py) with the corrected calibration and
write them to joints3d.json (mm, OpenCap .trc frame), with the ray gap of each point. Run from
this folder."""
import json, sys
sys.path.insert(0, '.')
import numpy as np
from fixcal import corrected
from tri import triangulate
from final_marks import MARKS
cs = corrected(1)
out = {}
for p, d in MARKS.items():
    out[p] = {}
    for n, (a, b) in d.items():
        X, g = triangulate(cs, a, b)
        out[p][n] = (X * 1000).tolist()
        print(p, n, np.round(X * 1000), f'gap {g:.1f}')
json.dump(out, open('joints3d.json', 'w'), indent=1)

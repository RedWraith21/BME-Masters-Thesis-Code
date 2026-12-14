"""Figure: Thrower 6's left leg (Cam0 side view) with joint heights above the floor from each source."""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.'); sys.path.insert(0, '../ikvm')
from camproj import TRC_FROM_CHECKER  # noqa: E402
from fixcal import corrected  # noqa: E402

cs = corrected(1)
J = json.load(open('joints3d.json'))['T6']
H = json.load(open('heights2.json'))['T6']['L']
C0 = -cs[0]['rotation'].T @ cs[0]['translation'].ravel()
mmpx = np.linalg.norm(TRC_FROM_CHECKER.T @ np.array(J['LKnee']) - C0) / cs[0]['intrinsicMat'][0, 0]
im = cv2.imread('T6_Cam0.png')
x0, y0, x1, y1, f = 300, 700, 430, 895, 4
c = cv2.resize(im[y0:y1, x0:x1], None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
rows = []
for j, (mx, my) in {'knee': (355.2, 742.6), 'ankle': (377.8, 848.7)}.items():
    vid, vic, oc, mh = H[j]
    for lab, val, col in ((f'Vicon marker L{j[:3].upper()} ({mh:.0f} mm)', mh, (255, 255, 255)),
                          (f'Vicon model {j} center ({vic:.0f} mm)', vic, (0, 0, 255)),
                          (f'OpenCap model {j} center ({oc:.0f} mm)', oc, (255, 160, 0)),
                          (f'OpenPose {j} ({vid:.0f} mm)', vid, (0, 220, 0))):
        Y = int((my + (mh - val) / mmpx - y0) * f)
        cv2.line(c, (int((mx - 30 - x0) * f), Y), (int((mx + 25 - x0) * f), Y), col, 2)
        rows.append((Y, lab, col))
pad = np.full((c.shape[0], 330, 3), 40, np.uint8)
for Y, lab, col in sorted(rows):
    cv2.putText(pad, lab, (8, Y + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1)
out = np.hstack([c, pad])
cv2.putText(out, f'Thrower 6, left leg, Cam0 (side view). Heights above floor; {mmpx:.2f} mm/px', (8, 22),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
cv2.imwrite(sys.argv[1] if len(sys.argv) > 1 else 't6_left_leg_heights.png', out)

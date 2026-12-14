"""Zoom on a region of a face-masked neutral frame: original-pixel grid every 5 px (labels every
20). Reads the crop PNG (2x, offset by its box in the info JSON).
Usage: python zoom.py SESSION CROP_NAME X0 Y0 X1 Y1 [SCALE] OUT.png"""
import json
import sys

import cv2

D = "/path/to/project/source_data/Videos to Blur/Neutral crops (face mask)/selected"
sess, name, x0, y0, x1, y1 = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:7])
s = float(sys.argv[7]) if len(sys.argv) > 8 else 6.0
out = sys.argv[-1]
info = json.load(open(f"{D}/{sess}_info.json"))["crops"][name]
bx, by, S = info["box"][0], info["box"][1], info["scale"]
src = cv2.imread(f"{D}/{name}")
# rebuild from the 2x crop without its grid is impossible; sample the 2x pixels directly
sub = src[int((y0 - by) * S):int((y1 - by) * S), int((x0 - bx) * S):int((x1 - bx) * S)]
z = cv2.resize(sub, None, fx=s / S, fy=s / S, interpolation=cv2.INTER_CUBIC)
for g in range((x0 // 5 + 1) * 5, x1, 5):
    X = int((g - x0) * s)
    cv2.line(z, (X, 0), (X, z.shape[0]), (255, 0, 255) if g % 20 == 0 else (120, 120, 120), 1)
    if g % 20 == 0:
        cv2.putText(z, str(g), (X + 2, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
for g in range((y0 // 5 + 1) * 5, y1, 5):
    Y = int((g - y0) * s)
    cv2.line(z, (0, Y), (z.shape[1], Y), (255, 0, 255) if g % 20 == 0 else (120, 120, 120), 1)
    if g % 20 == 0:
        cv2.putText(z, str(g), (2, Y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 255), 1)
cv2.imwrite(out, z)
print(z.shape)

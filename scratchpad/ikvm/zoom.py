"""Upper-body zoom of a composite: Cam0 | Cam1 crops above a given original y, upscaled."""
import json
import sys

import cv2
import numpy as np

d, trial, label, ymax = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
f = float(sys.argv[5]) if len(sys.argv) > 5 else 1.8
info = json.load(open(f"{d}/{trial}_info.json"))
parts = []
for v in ("Cam0", "Cam1"):
    im = cv2.imread(f"{d}/{trial}_{label}_{v}.png")
    y0 = info["crops"][f"{trial}_{label}_{v}.png"][1]
    im = im[: max(ymax - y0, 50)]
    parts.append(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC))
h = max(p.shape[0] for p in parts)
parts = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 16, cv2.BORDER_CONSTANT, value=(255, 255, 255))
         for p in parts]
cv2.imwrite(f"{d}/{trial}_{label}_zoom.png", np.hstack(parts))

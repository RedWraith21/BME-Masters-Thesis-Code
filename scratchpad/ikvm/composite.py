"""Side-by-side Cam0 | Cam1 image per key frame (grid labels are original pixel coordinates)."""
import glob, json, os, sys
import cv2, numpy as np
d = sys.argv[1]
for f in sorted(glob.glob(f"{d}/*_info.json")):
    info = json.load(open(f)); tr = info["trial"]
    for label in info["key_frames"]:
        a, b = (cv2.imread(f"{d}/{tr}_{label}_{v}.png") for v in ("Cam0", "Cam1"))
        h = max(a.shape[0], b.shape[0])
        pad = lambda im: cv2.copyMakeBorder(im, 30, h - im.shape[0], 0, 12, cv2.BORDER_CONSTANT, value=(255, 255, 255))
        a, b = pad(a), pad(b)
        cv2.putText(a, f"{tr} {label} Cam0", (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.putText(b, "Cam1", (5, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
        cv2.imwrite(f"{d}/{tr}_{label}_both.png", np.hstack([a, b]))

"""Elbow-region tiles at the power pocket for the drives of Throwers 9 and 12, Cam0 | Cam1, from the clean
key-frame crops (ikvm/digit*). cyan = OpenCap triangulated elbow keypoint (.trc RElbow),
red = OpenCap model elbow joint center (IK), magenta = manual elbow mark.
Usage: python montage_t9_t12.py IKVM_DIR T9_T12_PP.json OUT_PREFIX"""
import json
import os
import sys
from collections import defaultdict

import cv2
import numpy as np

IKVM, PP, OUT = sys.argv[1:4]
R, Z = 70, 2
COL = {"kp_elbow": (255, 255, 0), "jc_elbow": (0, 0, 255), "mark": (255, 0, 255)}


def marks():
    m = defaultdict(dict)
    for line in open(f"{IKVM}/digit/marks.txt"):
        if line.startswith("#") or not line.strip():
            continue
        img, pt, X, Y = line.split()
        trial, label, view = img.rsplit("_", 2)
        x0, y0, _, _, s = json.load(open(f"{IKVM}/digit/{trial}_info.json"))["crops"][img + ".png"]
        if label == "PP" and pt == "RE":
            m[trial][view] = (x0 + float(X) / s, y0 + float(Y) / s)
    for line in open(f"{IKVM}/digit2/marks_orig.txt"):
        if line.startswith("#") or not line.strip():
            continue
        img, view, pt, x, y = line.split()
        trial, label = img.rsplit("_", 1)
        if label == "PP" and pt == "RE":
            m[trial][view] = (float(x), float(y))
    return m


def tile(trial, view, pts):
    d = "digit" if os.path.exists(f"{IKVM}/digit/{trial}_info.json") else "digit2"
    x0, y0, _, _, s = json.load(open(f"{IKVM}/{d}/{trial}_info.json"))["crops"][
        f"{trial}_PP_{view}.png"]
    im = cv2.imread(f"{IKVM}/{d}/{trial}_PP_{view}.png")
    im = cv2.resize(im, None, fx=Z / s, fy=Z / s, interpolation=cv2.INTER_CUBIC)
    P = {k: ((v[0] - x0) * Z, (v[1] - y0) * Z) for k, v in pts.items()}
    cx, cy = (int(v) for v in P["kp_elbow"])
    for k, (x, y) in P.items():
        cv2.circle(im, (int(x), int(y)), 9, COL[k], 2, cv2.LINE_AA)
        cv2.circle(im, (int(x), int(y)), 1, COL[k], -1)
    pad = cv2.copyMakeBorder(im, R * Z, R * Z, R * Z, R * Z, cv2.BORDER_CONSTANT,
                             value=(255, 255, 255))
    t = pad[cy:cy + 2 * R * Z, cx:cx + 2 * R * Z].copy()
    for c, w in (((255, 255, 255), 3), ((0, 0, 0), 1)):
        cv2.putText(t, f"{trial} PP {view}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, w)
    return t


def main():
    rows = json.load(open(PP))
    mk = marks()
    rows.sort(key=lambda r: (r["trial"].split("_")[0], int(r["trial"].split("Drive")[1])))
    tiles = []
    for r in rows:
        pair = []
        for view in ("Cam0", "Cam1"):
            pts = dict(r["px"][view])
            pts.pop("d")
            if view in mk.get(r["trial"], {}):
                pts["mark"] = mk[r["trial"]][view]
            pair.append(tile(r["trial"], view, pts))
        tiles.append(np.hstack(pair + [np.full((2 * R * Z, 8, 3), 255, np.uint8)]))
    per = 3
    for k in range(0, len(tiles), per * 3):
        chunk = tiles[k:k + per * 3]
        chunk += [np.full_like(tiles[0], 255)] * (-len(chunk) % per)
        grid = np.vstack([np.hstack(chunk[i:i + per]) for i in range(0, len(chunk), per)])
        cv2.imwrite(f"{OUT}_{k // (per * 3)}.png", grid)


main()

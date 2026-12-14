"""Elbow-region tiles from the annotated sheets: one row per drive, Cam0 | Cam1, centered on the
OpenPose elbow, +-R original px. Usage: python montage.py THROWER OUT.png DRIVE..."""
import json
import sys

import cv2
import numpy as np

from annotate import G, PAD_L, PAD_T, crop_box

R = 45


def main(t, out, *drives):
    rows = []
    for d in drives:
        im = cv2.imread(f"ann_{t}{d}.png")
        frame = next(f for f in json.load(open(f"../ov_{t}{d}.json"))["frames"] if f["rel"] == 0)
        left, tiles = 0, []
        for cam in frame["cams"]:
            x0, y0, x1, _ = crop_box(cam)
            ex, ey = cam["openpose"]["RElbow"][:2]
            cx, cy = int(left + PAD_L + (ex - x0) * G), int(PAD_T + (ey - y0) * G)
            pad = cv2.copyMakeBorder(im, R * G, R * G, R * G, R * G, cv2.BORDER_CONSTANT,
                                     value=(255, 255, 255))
            tile = pad[cy:cy + 2 * R * G, cx:cx + 2 * R * G]
            tile = cv2.resize(tile, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
            cv2.putText(tile, f"{t}{d} Cam{cam['cam']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 2)
            cv2.putText(tile, f"{t}{d} Cam{cam['cam']}", (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 0), 1)
            tiles.append(tile)
            left += (x1 - x0) * G + 2 * PAD_L
        rows.append(np.hstack(tiles + [np.full((tiles[0].shape[0], 6, 3), 255, np.uint8)]))
    pairs = [np.hstack(rows[i:i + 2]) if i + 1 < len(rows) else
             np.hstack([rows[i], np.full_like(rows[i], 255)]) for i in range(0, len(rows), 2)]
    cv2.imwrite(out, np.vstack(pairs))


if __name__ == "__main__":
    main(*sys.argv[1:])

"""Mark candidate elbow centers on the approved gridded PP sheets (no new video access).

Markers (original image coordinates, drawn at the sheet's 5x scale):
  cyan  = OpenPose RElbow keypoint
  red   = OpenCap skeleton elbow joint center (projected .trc-time IK pose)
  green = Vicon skeleton elbow, shifted so its shoulder sits on OpenCap's projected shoulder
          (removes the Vicon-OpenCap sync offset; keeps Vicon's arm shape)
Usage: python annotate.py OV.json GRID.png OUT.png
"""
import json
import sys

import cv2
import numpy as np

G, PAD_T, PAD_L = 5, 22, 4
COL = {"op": (255, 255, 0), "oc": (0, 0, 255), "v": (0, 200, 0)}


def crop_box(cam):
    pts = [v[:2] for k in ("openpose", "opencap_joints", "vicon_joints", "vicon_markers",
                           "opencap_markers")
           for n, v in cam[k].items()
           if v is not None and n not in ("Neck", "LShoulder") and np.isfinite(v[:2]).all()]
    pts = np.array(pts)
    (x0, y0), (x1, y1) = pts.min(0) - 45, pts.max(0) + 45
    return int(max(x0, 0)), int(max(y0, 0)), int(x1), int(y1)


def candidates(cam):
    oc, vj = cam["opencap_joints"], cam["vicon_joints"]
    shift = np.subtract(oc["shoulder"], vj["shoulder"])
    return {"op": cam["openpose"]["RElbow"][:2], "oc": oc["elbow"],
            "v": list(np.add(vj["elbow"], shift))}


def main(ov_path, grid_path, out_path):
    frame = next(f for f in json.load(open(ov_path))["frames"] if f["rel"] == 0)
    im = cv2.imread(grid_path)
    left = 0
    for cam in frame["cams"]:
        x0, y0, x1, _ = crop_box(cam)
        for k, (x, y) in candidates(cam).items():
            p = (int(left + PAD_L + (x - x0) * G), int(PAD_T + (y - y0) * G))
            cv2.circle(im, p, 9, COL[k], 2, cv2.LINE_AA)
            cv2.circle(im, p, 1, COL[k], -1)
        left += (x1 - x0) * G + 2 * PAD_L
    cv2.imwrite(out_path, im)


if __name__ == "__main__":
    main(*sys.argv[1:])

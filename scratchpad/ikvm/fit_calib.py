"""Which calibration goes with which synced view, and the .trc -> checkerboard transform,
fitted on OpenCap's own 2D keypoints vs the .trc's triangulated keypoints."""
import os
import sys
sys.path.insert(0, "/path/to/project/work"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import throw_events as te
from safe_pickle import load
from camproj import camera, TRC_FROM_CHECKER

R0, trial = sys.argv[1], sys.argv[2]
offsets = {"Cam0": int(sys.argv[3]), "Cam1": int(sys.argv[4])}   # pkl index of sync frame 0
U = R0 + "/Videos"
t, fs, M = te.load_trc(f"{R0}/MarkerData/{trial}.trc")
body25 = {"Neck": 1, "RShoulder": 2, "RElbow": 3, "RWrist": 4, "LShoulder": 5, "LElbow": 6,
          "LWrist": 7, "RHip": 9, "RKnee": 10, "RAnkle": 11, "LHip": 12, "LKnee": 13, "LAnkle": 14,
          "RHeel": 24, "LHeel": 21}
for view in ("Cam0", "Cam1"):
    kp = load(f"{U}/{view}/OutputPkl/{trial}_keypoints.pkl")
    P3, P2 = [], []
    for k in range(0, len(t), 2):
        i = offsets[view] + k
        if i >= len(kp) or not kp[i]:
            continue
        a = np.array(kp[i][0]["pose_keypoints_2d"]).reshape(-1, 3)
        for n, j in body25.items():
            if a[j, 2] > 0.6:
                P3.append(M[n][k]); P2.append(a[j, :2])
    P3, P2 = np.array(P3), np.array(P2)
    for calib in ("Cam0", "Cam1"):
        cam = camera(f"{U}/{calib}/cameraIntrinsicsExtrinsics.pickle")
        rvec, _ = cv2.Rodrigues(cam["rotation"])

        def res(p, Rm):
            X = (Rm.T @ (P3 + p).T).T * 1000
            px, _ = cv2.projectPoints(X.reshape(-1, 1, 3), rvec, cam["translation"],
                                      cam["intrinsicMat"], cam["distortion"])
            return (px.reshape(-1, 2) - P2).ravel()
        r0 = least_squares(res, np.zeros(3), args=(TRC_FROM_CHECKER,))
        e0 = np.median(np.linalg.norm(r0.fun.reshape(-1, 2), axis=1))
        best = min(((np.median(np.linalg.norm(least_squares(res, np.zeros(3), args=(R.as_matrix(),)).fun.reshape(-1, 2), axis=1)), R) for R in Rotation.create_group("O")), key=lambda b: b[0])
        print(f"view {view} ({len(P3)} pts) with calibration {calib}: documented rotation -> "
              f"median {e0:.1f} px, offset {r0.x.round(3)}; best of 24 rotations {best[0]:.1f} px")

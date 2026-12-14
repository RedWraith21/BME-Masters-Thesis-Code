"""Project OpenCap .trc-frame 3D points (m) into a camera image (pixels of the portrait frame)."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from safe_pickle import load

# .trc frame = Rz(180) Ry(90) applied to the checkerboard frame (OpenCap writeTRCfrom3DKeypoints,
# placement Perpendicular, checkerboard upright)
TRC_FROM_CHECKER = (Rotation.from_euler("z", 180, degrees=True)
                    * Rotation.from_euler("y", 90, degrees=True)).as_matrix()


def camera(path):
    c = load(path)
    return {k: np.asarray(v, float) for k, v in c.items()}


def project(cam, pts_trc, scale=1.0):
    """pts_trc (n, 3) in m -> (n, 2) pixels in the portrait image, times scale."""
    chk = (TRC_FROM_CHECKER.T @ np.asarray(pts_trc, float).T).T * 1000.0
    rvec, _ = cv2.Rodrigues(cam["rotation"])
    px, _ = cv2.projectPoints(chk.reshape(-1, 1, 3), rvec, cam["translation"],
                              cam["intrinsicMat"], cam["distortion"])
    return px.reshape(-1, 2) * scale


def camera_center_trc(cam):
    """Camera position in the .trc frame (m)."""
    c_chk = -cam["rotation"].T @ cam["translation"].ravel() / 1000.0
    return TRC_FROM_CHECKER @ c_chk

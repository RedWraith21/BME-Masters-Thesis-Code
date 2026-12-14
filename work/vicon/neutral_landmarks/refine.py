"""Refine Cam1's pose relative to Cam0 from two-view correspondences (bundle adjustment).

Cam0 is held fixed; Cam1's rotation and translation direction are free; the baseline length
(camera-center distance) is held at its checkerboard value, so the calibration keeps its scale.
Intrinsics and distortion are held fixed.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


def _norm(cam, px):
    return cv2.undistortPoints(np.asarray(px, float).reshape(-1, 1, 2), cam["intrinsicMat"],
                               cam["distortion"]).reshape(-1, 2)


def _center(cam):
    return -cam["rotation"].T @ cam["translation"].ravel()


def refine(c0, c1, pa, pb, loss="huber", f_scale=1.5):
    """Return a refined copy of c1 and per-point reprojection residuals (px) before/after."""
    na, nb = _norm(c0, pa), _norm(c1, pb)
    R0, t0 = c0["rotation"], c0["translation"].ravel()
    C0, C1 = _center(c0), _center(c1)
    base = np.linalg.norm(C1 - C0)
    f = c0["intrinsicMat"][0, 0]

    def cam1(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix() @ c1["rotation"]
        u = (C1 - C0) / base + np.array([x[3], x[4], 0.0]) @ np.eye(3) * 0  # placeholder
        return R, u

    # parametrize the baseline direction by two angles about the original direction
    d0 = (C1 - C0) / base
    e1 = np.cross(d0, [0, 1, 0]); e1 /= np.linalg.norm(e1)
    e2 = np.cross(d0, e1)

    def pose(x):
        R = Rotation.from_rotvec(x[:3]).as_matrix() @ c1["rotation"]
        d = d0 + x[3] * e1 + x[4] * e2
        C = C0 + base * d / np.linalg.norm(d)
        return R, -R @ C

    def tri(R1, t1):
        P0 = np.hstack([R0, t0[:, None]])
        P1 = np.hstack([R1, t1[:, None]])
        X = cv2.triangulatePoints(P0, P1, na.T, nb.T)
        return (X[:3] / X[3]).T

    def resid(x):
        R1, t1 = pose(x)
        X = tri(R1, t1)
        out = []
        for R, t, n in ((R0, t0, na), (R1, t1, nb)):
            Y = X @ R.T + t
            out.append((Y[:, :2] / Y[:, 2:3] - n) * f)
        return np.concatenate(out, axis=1).ravel()

    x0 = np.zeros(5)
    r0 = resid(x0).reshape(-1, 4)
    sol = least_squares(resid, x0, loss=loss, f_scale=f_scale)
    r1 = sol.fun.reshape(-1, 4)
    R1, t1 = pose(sol.x)
    out = dict(c1)
    out["rotation"], out["translation"] = R1, t1.reshape(3, 1)
    rot_deg = np.degrees(np.linalg.norm(sol.x[:3]))
    dir_deg = np.degrees(np.arctan(np.hypot(sol.x[3], sol.x[4])))
    return out, r0, r1, rot_deg, dir_deg

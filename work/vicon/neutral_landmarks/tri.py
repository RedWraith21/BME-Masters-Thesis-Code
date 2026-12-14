"""Two-view triangulation in the OpenCap .trc frame (m), with ray-miss distance.

Cameras: OpenCap cameraIntrinsicsExtrinsics.pickle (checkerboard frame, mm), loaded with the
restricted unpickler.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ikvm"))
from camproj import TRC_FROM_CHECKER, camera  # noqa: E402

ROOT = "/path/to/project/source_data/Corrected Drive Data"


def cams(person):
    return [camera(f"{ROOT}/{person}/Cam{i}/cameraIntrinsicsExtrinsics.pickle") for i in (0, 1)]


def _ray(cam, px):
    """Camera center and unit ray direction (checkerboard frame, mm) through an image point."""
    n = cv2.undistortPoints(np.asarray(px, float).reshape(1, 1, 2), cam["intrinsicMat"],
                            cam["distortion"]).ravel()
    R, t = cam["rotation"], cam["translation"].ravel()
    c = -R.T @ t
    d = R.T @ np.array([n[0], n[1], 1.0])
    return c, d / np.linalg.norm(d)


def triangulate(cs, p0, p1):
    """Midpoint of closest approach of the two rays: (point in .trc frame m, ray miss mm)."""
    (c0, d0), (c1, d1) = _ray(cs[0], p0), _ray(cs[1], p1)
    w = c0 - c1
    a, b, c, d, e = d0 @ d0, d0 @ d1, d1 @ d1, d0 @ w, d1 @ w
    s = (b * e - c * d) / (a * c - b * b)
    u = (a * e - b * d) / (a * c - b * b)
    q0, q1 = c0 + s * d0, c1 + u * d1
    return TRC_FROM_CHECKER @ ((q0 + q1) / 2) / 1000.0, float(np.linalg.norm(q0 - q1))


def epipolar_snap(cs, pa, ia, axis_b):
    """Point on the image-b line axis_b=(p, q) that lies on the epipolar line of image point pa
    in camera ia (b = 1 - ia)."""
    ca, da = _ray(cs[ia], pa)
    cb = cs[1 - ia]
    pts = np.array([ca + 500 * da, ca + 8000 * da]) / 1.0   # two points on the ray, mm
    rvec, _ = cv2.Rodrigues(cb["rotation"])
    e, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, cb["translation"], cb["intrinsicMat"],
                             cb["distortion"])
    e = e.reshape(-1, 2)
    p, q = np.asarray(axis_b[0], float), np.asarray(axis_b[1], float)
    # intersect line e0-e1 with line p-q
    A = np.array([e[1] - e[0], p - q]).T
    s = np.linalg.solve(A, p - e[0])
    return e[0] + s[0] * (e[1] - e[0])

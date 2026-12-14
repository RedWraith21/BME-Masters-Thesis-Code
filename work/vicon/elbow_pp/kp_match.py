"""Line up each camera's OpenCap 2D keypoints (OutputPkl) with the drive's .trc keypoints.

OpenCap trims and synchronizes the two videos before triangulating, so .trc frame i is video
frame i + offset in each camera. For each camera, the offset (and the .trc frame's vertical
shift) is the one whose .trc keypoints, projected with OpenCap's calibration, land closest to
that camera's detections. The person nearest the projection is taken in each frame.
Returns per camera: offset, shift, median reprojection error, and per-.trc-frame 2D keypoints
(x, y, confidence) of the matched person.
"""
import numpy as np

from camproj import project
from safe_pickle import load

BODY25 = {"Neck": 1, "RShoulder": 2, "RElbow": 3, "RWrist": 4, "LShoulder": 5, "LElbow": 6,
          "LWrist": 7, "midHip": 8, "RHip": 9, "RKnee": 10, "RAnkle": 11, "LHip": 12, "LKnee": 13,
          "LAnkle": 14, "LBigToe": 19, "LSmallToe": 20, "LHeel": 21, "RBigToe": 22,
          "RSmallToe": 23, "RHeel": 24}


def trc_keypoints(path):
    lines = open(path).read().splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n]
    data = np.array([[float(v) if v else np.nan for v in ln.split("\t")[2:2 + 3 * len(names)]]
                     for ln in lines[5:] if ln.strip()])
    X = data.reshape(len(data), -1, 3)
    idx = [names.index(k) for k in BODY25]
    return X[:, idx, :]                                      # (frames, 20, 3) m


def detections(path):
    """(frames, persons_max, 25, 3) array, NaN-padded."""
    k = load(path)
    P = max(len(f) for f in k)
    out = np.full((len(k), max(P, 1), 25, 3), np.nan)
    for i, f in enumerate(k):
        for j, p in enumerate(f):
            out[i, j] = np.asarray(p["pose_keypoints_2d"], float).reshape(25, 3)
    out[out[..., 2] <= 0] = np.nan
    return out


def match(cam, X, D, shifts=np.arange(-2.0, 0.51, 0.05), step=2):
    """Best (offset, shift) for one camera; returns dict with per-trc-frame 2D keypoints."""
    ids = list(BODY25.values())
    n, m = len(X), len(D)
    sub = np.arange(0, n, step)
    best = (np.inf, None, None)

    def err_for(s, offsets):
        Y = X[sub].copy(); Y[..., 1] -= s
        px = project(cam, Y.reshape(-1, 3)).reshape(len(sub), -1, 2)
        res = []
        for o in offsets:
            j = sub + o
            ok = (j >= 0) & (j < m)
            if ok.sum() < 0.6 * len(sub):
                res.append(np.inf); continue
            det = D[j[ok]][:, :, ids, :2]                  # (k, persons, 20, 2)
            e = np.linalg.norm(det - px[ok][:, None], axis=-1)
            e = np.nanmedian(e, axis=-1)                   # per person
            e = np.nanmin(np.where(np.isnan(e), np.inf, e), axis=1)
            res.append(np.median(e[np.isfinite(e)]) if np.isfinite(e).any() else np.inf)
        return np.array(res)

    offsets = np.arange(-60, m - n + 61)
    for s in shifts:
        e = err_for(s, offsets)
        i = int(np.argmin(e))
        if e[i] < best[0]:
            best = (e[i], int(offsets[i]), s)
    _, o, s = best
    for s2 in np.arange(s - 0.05, s + 0.051, 0.005):        # refine the shift
        e = err_for(s2, [o])[0]
        if e < best[0]:
            best = (e, o, s2)
    err, o, s = best
    # matched person per trc frame
    Y = X.copy(); Y[..., 1] -= s
    px = project(cam, Y.reshape(-1, 3)).reshape(n, -1, 2)
    kp = np.full((n, 25, 3), np.nan)
    for i in range(n):
        j = i + o
        if 0 <= j < m:
            e = np.nanmedian(np.linalg.norm(D[j][:, ids, :2] - px[i][None], axis=-1), axis=-1)
            if np.isfinite(e).any():
                kp[i] = D[j][int(np.nanargmin(np.where(np.isnan(e), np.inf, e)))]
    return dict(offset=o, shift=float(s), err=float(err), kp=kp)

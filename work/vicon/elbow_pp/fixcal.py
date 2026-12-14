"""Corrected cameras: rotate one camera about its own center to make the two views consistent
(fit on scene + marker matches). Returns [cam0, cam1] dicts like tri.cams()."""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, '.')
from tri import cams  # noqa: E402


def corrected(which=1, extra_marks=("mk_t3.json", "mk_t6.json"), ret_resid=False):
    cs = cams('T3')
    pa, pb = [np.load('sift_pa_T3.npy')], [np.load('sift_pb_T3.npy')]
    for f in extra_marks:
        both = [v for v in json.load(open(f)).values() if v[0] and v[1]]
        pa.append(np.array([v[0] for v in both], float)); pb.append(np.array([v[1] for v in both], float))
    pa, pb = np.vstack(pa), np.vstack(pb)
    D = cs[0]['distortion']; K = cs[0]['intrinsicMat']
    n = [cv2.undistortPoints(q.reshape(-1, 1, 2), K, D).reshape(-1, 2) for q in (pa, pb)]
    C = [-c['rotation'].T @ c['translation'].ravel() for c in cs]

    def make(x):
        out = [dict(c) for c in cs]
        R = Rotation.from_rotvec(x).as_matrix() @ cs[which]['rotation']
        out[which]['rotation'] = R
        out[which]['translation'] = (-R @ C[which]).reshape(3, 1)
        return out

    def res(x):
        cc = make(x)
        P = [np.hstack([c['rotation'], c['translation']]) for c in cc]
        X = cv2.triangulatePoints(P[0], P[1], n[0].T, n[1].T); X = (X[:3] / X[3]).T
        r = []
        for c, nn in zip(cc, n):
            Y = X @ c['rotation'].T + c['translation'].ravel()
            r.append((Y[:, :2] / Y[:, 2:] - nn) * K[0, 0])
        return np.hstack(r).ravel()
    s = least_squares(res, np.zeros(3), loss='huber', f_scale=1.5)
    out = make(s.x)
    if ret_resid:
        return out, s.x, s.fun
    return out


if __name__ == '__main__':
    for w in (0, 1):
        _, x, r = corrected(w, ret_resid=True)
        e = np.linalg.norm(r.reshape(-1, 2), axis=1)
        print(f'rotate cam{w}: {np.degrees(np.linalg.norm(x)):.2f} deg about axis '
              f'{np.round(x / np.linalg.norm(x), 2)}, median residual {np.median(e):.2f} px')

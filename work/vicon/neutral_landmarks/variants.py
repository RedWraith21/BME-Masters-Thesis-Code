"""Which calibration parameters explain the ray misses? Fit parameter subsets on scene matches
plus marker correspondences. Parameters: focal scale per camera, Cam1 rotation, Cam1 center."""
import json
import sys

import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

sys.path.insert(0, '.')
from tri import cams  # noqa: E402

cs = cams('T3')
sa, sb = np.load('sift_pa_T3.npy'), np.load('sift_pb_T3.npy')
pa, pb = [sa], [sb]
for f in ('mk_t3.json', 'mk_t6.json'):
    both = [v for v in json.load(open(f)).values() if v[0] and v[1]]
    pa.append(np.array([v[0] for v in both])); pb.append(np.array([v[1] for v in both]))
pa, pb = np.vstack(pa), np.vstack(pb)
nsc = len(sa)
D = cs[0]['distortion']
C = [-c['rotation'].T @ c['translation'].ravel() for c in cs]
NAMES = ['f0', 'f1', 'r1x', 'r1y', 'r1z', 'c1x', 'c1y', 'c1z', 'cx0', 'cy0', 'cx1', 'cy1']


def cams_from(p):
    out = []
    for k, c in enumerate(cs):
        K = c['intrinsicMat'].copy()
        K[0, 0] *= 1 + p[k]; K[1, 1] *= 1 + p[k]
        K[0, 2] += p[8 + 2 * k]; K[1, 2] += p[9 + 2 * k]
        R, Cc = c['rotation'], C[k]
        if k == 1:
            R = Rotation.from_rotvec(p[2:5]).as_matrix() @ R
            Cc = Cc + p[5:8] * 1000
        out.append((K, R, -R @ Cc))
    return out


def resid_full(p):
    cam = cams_from(p)
    n = [cv2.undistortPoints(q.reshape(-1, 1, 2).astype(float), K, D).reshape(-1, 2)
         for q, (K, _, _) in zip((pa, pb), cam)]
    P = [np.hstack([R, t[:, None]]) for _, R, t in cam]
    X = cv2.triangulatePoints(P[0], P[1], n[0].T, n[1].T); X = (X[:3] / X[3]).T
    r = [((X @ R.T + t)[:, :2] / (X @ R.T + t)[:, 2:] - nn) * K[0, 0] for (K, R, t), nn in zip(cam, n)]
    return np.hstack(r)


def fit(free):
    idx = [NAMES.index(f) for f in free]

    def res(x):
        p = np.zeros(len(NAMES)); p[idx] = x
        return resid_full(p).ravel()
    if not idx:
        return np.zeros(len(NAMES)), resid_full(np.zeros(len(NAMES)))
    s = least_squares(res, np.zeros(len(idx)), loss='huber', f_scale=1.5)
    p = np.zeros(len(NAMES)); p[idx] = s.x
    return p, resid_full(p)


if __name__ == '__main__':
    for name, free in (('none', []), ('focal each', ['f0', 'f1']),
                       ('principal points', ['cx0', 'cy0', 'cx1', 'cy1']),
                       ('cam1 rotation', ['r1x', 'r1y', 'r1z']),
                       ('cam1 rotation+focal', ['r1x', 'r1y', 'r1z', 'f0', 'f1']),
                       ('cam1 rot+center', ['r1x', 'r1y', 'r1z', 'c1x', 'c1y', 'c1z'])):
        p, r = fit(free)
        e = np.linalg.norm(r.reshape(-1, 2), axis=1).reshape(-1, 2).max(axis=1)
        print(f'{name:22s} scene med {np.median(e[:nsc]):6.2f}px p90 {np.percentile(e[:nsc],90):6.2f}'
              f'  markers {np.round(e[nsc:],1)}  rot {np.degrees(np.linalg.norm(p[2:5])):.2f}deg '
              f'f {np.round(p[:2]*100,2)}% c1 {np.round(p[5:8]*1000)}mm pp {np.round(p[8:],1)}')

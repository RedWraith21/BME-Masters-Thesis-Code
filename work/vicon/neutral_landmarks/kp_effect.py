"""Segment lengths from OpenCap's own neutral 2D keypoints, triangulated with the original
calibration and with the corrected one (Cam1 rotated 2.4 deg)."""
import sys

import numpy as np

sys.path.insert(0, '.'); sys.path.insert(0, '../ikvm')
from fixcal import corrected  # noqa: E402
from safe_pickle import load  # noqa: E402
from tri import ROOT, cams, triangulate  # noqa: E402

# OpenPose BODY_25
KP = {'Neck': 1, 'RShoulder': 2, 'RElbow': 3, 'RWrist': 4, 'LShoulder': 5, 'LElbow': 6, 'LWrist': 7,
      'MidHip': 8, 'RHip': 9, 'RKnee': 10, 'RAnkle': 11, 'LHip': 12, 'LKnee': 13, 'LAnkle': 14,
      'LBigToe': 19, 'LHeel': 21, 'RBigToe': 22, 'RHeel': 24}
SEG = [('shoulder width', 'RShoulder', 'LShoulder'), ('hip width', 'RHip', 'LHip'),
       ('upper arm R', 'RShoulder', 'RElbow'), ('upper arm L', 'LShoulder', 'LElbow'),
       ('forearm R', 'RElbow', 'RWrist'), ('forearm L', 'LElbow', 'LWrist'),
       ('thigh R', 'RHip', 'RKnee'), ('thigh L', 'LHip', 'LKnee'),
       ('shank R', 'RKnee', 'RAnkle'), ('shank L', 'LKnee', 'LAnkle'),
       ('foot R (heel-toe)', 'RHeel', 'RBigToe'), ('foot L', 'LHeel', 'LBigToe'),
       ('neck to mid-hip', 'Neck', 'MidHip')]

for person in ('T3', 'T6'):
    raw = [load(f'{ROOT}/{person}/Cam{i}/neutral_keypoints.pkl') for i in (0, 1)]
    frames = [[np.array(f[0]['pose_keypoints_2d']).reshape(-1, 3) for f in r] for r in raw]
    if person == 'T6':      # raised-forearm phase only (keypoint frames are each still)
        pass
    out = {}
    for lab, C in (('orig', cams('T3')), ('fixed', corrected(1))):
        L = {s[0]: [] for s in SEG}; G = []
        for a, b in zip(*frames):
            P = {}
            for k, j in KP.items():
                if min(a[j, 2], b[j, 2]) < 0.5:
                    continue
                P[k], g = triangulate(C, a[j, :2], b[j, :2]); G.append(g)
            for name, p, q in SEG:
                if p in P and q in P:
                    L[name].append(np.linalg.norm(P[p] - P[q]) * 1000)
        out[lab] = {k: np.median(v) for k, v in L.items() if v}
        out[lab + '_gap'] = np.median(G)
    print(f"{person}: median ray gap orig {out['orig_gap']:.0f} mm, fixed {out['fixed_gap']:.0f} mm "
          f"({len(frames[0])} frames)")
    for name, *_ in SEG:
        a, b = out['orig'][name], out['fixed'][name]
        print(f'  {name:18s} orig {a:6.0f}  fixed {b:6.0f}  change {100*(b/a-1):+5.1f}%')

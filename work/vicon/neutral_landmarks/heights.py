"""Joint heights above the floor in standing: video (OpenPose keypoints triangulated with the
corrected calibration), Vicon static markers, Vicon model joint centers (static pose), and the
OpenCap model joint centers (OpenCap neutral markers mapped into the video frame)."""
import json
import sys

import numpy as np

sys.path.insert(0, '.'); sys.path.insert(0, '../ikvm')
from fixcal import corrected  # noqa: E402
from models import joint_centers, static_pose  # noqa: E402
from safe_pickle import load  # noqa: E402
from static import static_markers  # noqa: E402
from tri import ROOT, triangulate  # noqa: E402

VI = {'T3': ('/path/to/project/source_data/Vicon Masters Thesis/OpenSim Matched/T3/T3_vicon_scaled.osim',
               '/path/to/project/source_data/Vicon Masters Thesis/OpenSim Matched/T3/T3_static_pose.mot',
               '/path/to/project/outputs/osim_matched/T3/T3_static.trc'),
      'T6': ('/path/to/project/source_data/Vicon Masters Thesis/OpenSim Matched T6/T6/T6_vicon_scaled.osim',
              '/path/to/project/source_data/Vicon Masters Thesis/OpenSim Matched T6/T6/T6_static_pose.mot',
              '/path/to/project/outputs/osim_matched/T6/T6/T6_static.trc')}
KP = {'RShoulder': 2, 'LShoulder': 5, 'RElbow': 3, 'LElbow': 6, 'RHip': 9, 'LHip': 12, 'RKnee': 10,
      'LKnee': 13, 'RAnkle': 11, 'LAnkle': 14}


def trc(path):
    lines = open(path).read().splitlines()
    names = [n for n in lines[3].split('\t')[2:] if n]
    data = np.array([[float(v) for v in ln.split('\t')[2:2 + 3 * len(names)]] for ln in lines[6:] if ln.strip()])
    return dict(zip(names, np.nanmedian(data, axis=0).reshape(-1, 3) * 1000))


def kabsch(A, B):
    """R, t with R @ A_i + t ~ B_i."""
    ca, cb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - ca).T @ (B - cb))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cb - R @ ca


cs = corrected(1)
res = {}
for p in ('T3', 'T6'):
    mk = json.load(open(f'mk_{p.lower()}.json'))
    V = static_markers(VI[p][2]); V = {k: v * 1000 for k, v in V.items()}
    floor = np.mean([triangulate(cs, *mk[n])[0][1] * 1000 - V[n][1] for n in ('LTOE', 'RTOE') if n in mk])
    raw = [load(f'{ROOT}/{p}/Cam{i}/neutral_keypoints.pkl') for i in (0, 1)]
    fr = [[np.array(f[0]['pose_keypoints_2d']).reshape(-1, 3) for f in r] for r in raw]
    vid = {}
    for n, j in KP.items():
        pts = [triangulate(cs, a[j, :2], b[j, :2])[0] * 1000 for a, b in zip(*fr) if min(a[j, 2], b[j, 2]) > .5]
        vid[n] = np.median(pts, axis=0)
    # OpenCap neutral (.trc): map into the video frame by its own raw keypoints
    oc = trc(f'{ROOT}/{p}/neutral.trc')
    common = [n for n in KP if n in oc]
    R, t = kabsch(np.array([oc[n] for n in common]), np.array([vid[n] for n in common]))
    ocv = {k: R @ v + t for k, v in oc.items()}
    J = joint_centers(VI[p][0], static_pose(VI[p][1])); J = {k: v * 1000 for k, v in J.items()}
    h = lambda v: round(float(v[1] - floor))
    rows = {}
    for side in 'RL':
        S = {'R': 'r', 'L': 'L'}[side]
        rows[f'{side} acromion marker'] = (h(ocv[f'{S}_shoulder_study']), V[f'{side}SHO'][1])
        rows[f'{side} shoulder joint'] = (h(vid[f'{side}Shoulder']), J[f'{side}GH'][1])
        rows[f'{side} hip joint'] = (h(ocv[f'{side}HJC_study']), J[f'{side}Hip'][1])
        rows[f'{side} knee lateral marker'] = (h(ocv[f'{S}_knee_study']), V[f'{side}KNE'][1])
        rows[f'{side} knee joint (OpenPose)'] = (h(vid[f'{side}Knee']), J[f'{side}Knee'][1])
        rows[f'{side} ankle lateral marker'] = (h(ocv[f'{S}_ankle_study']), V[f'{side}ANK'][1])
        rows[f'{side} ankle joint (OpenPose)'] = (h(vid[f'{side}Ankle']), J[f'{side}Ankle'][1])
    res[p] = {k: [round(float(a)), round(float(b))] for k, (a, b) in rows.items()}
    print(p, f'(floor from toe markers; OpenCap->video fit RMS '
             f'{np.sqrt(np.mean([np.sum((R @ oc[n] + t - vid[n])**2) for n in common])):.0f} mm)')
    for k, (a, b) in rows.items():
        print(f'  {k:26s} video/OpenCap {a:6.0f}   Vicon {b:6.0f}   diff {b - a:+5.0f}')
json.dump(res, open('heights.json', 'w'), indent=1)

"""Standing joint-center heights above the floor (mm) by source, and the chains between them."""
import json
import sys

import numpy as np

sys.path.insert(0, '.')
import heights as H  # noqa: E402  (reuses its computed frames)
from models import joint_centers  # noqa: E402

OC = '/path/to/project/source_data/Corrected Drive Data/{}/Model/LaiUhlrich2022_scaled.osim'
out = {}
for p in ('T3', 'T6'):
    Jo = joint_centers(OC.format(p)); Jo = {k: v * 1000 for k, v in Jo.items()}
    h = json.load(open('heights.json'))[p]
    row = {}
    for s, S in (('R', 'r'), ('L', 'L')):
        # OpenCap model joint = its own marker height (mapped OpenCap neutral) minus the model's
        # marker-to-joint vertical offset (zero pose)
        oc_gh = h[f'{s} acromion marker'][0] - (Jo[f'{S}_shoulder_study'] - Jo[f'{s}GH'])[1]
        oc_kn = h[f'{s} knee lateral marker'][0] - (Jo[f'{S}_knee_study'] - Jo[f'{s}Knee'])[1]
        oc_an = h[f'{s} ankle lateral marker'][0] - (Jo[f'{S}_ankle_study'] - Jo[f'{s}Ankle'])[1]
        row[s] = {'GH': (h[f'{s} shoulder joint'][0], h[f'{s} shoulder joint'][1], oc_gh, h[f'{s} acromion marker'][1]),
                  'knee': (h[f'{s} knee joint (OpenPose)'][0], h[f'{s} knee joint (OpenPose)'][1], oc_kn, h[f'{s} knee lateral marker'][1]),
                  'ankle': (h[f'{s} ankle joint (OpenPose)'][0], h[f'{s} ankle joint (OpenPose)'][1], oc_an, h[f'{s} ankle lateral marker'][1])}
    out[p] = row
    print(f'{p}: heights above floor (mm)     video(OpenPose)  Vicon model  OpenCap model   Vicon marker')
    for s in 'RL':
        for j in ('GH', 'knee', 'ankle'):
            v = row[s][j]
            print(f'  {s} {j:6s}                      {v[0]:8.0f} {v[1]:12.0f} {v[2]:14.0f} {v[3]:14.0f}')
    for s in 'RL':
        r = row[s]
        print(f'  {s} GH-to-knee  video {r["GH"][0]-r["knee"][0]:5.0f}  Vicon {r["GH"][1]-r["knee"][1]:5.0f}  OpenCap {r["GH"][2]-r["knee"][2]:5.0f}'
              f' | knee-to-ankle video {r["knee"][0]-r["ankle"][0]:4.0f}  Vicon {r["knee"][1]-r["ankle"][1]:4.0f}  OpenCap {r["knee"][2]-r["ankle"][2]:4.0f}'
              f'  markers {r["knee"][3]-r["ankle"][3]:4.0f}')
json.dump(out, open('heights2.json', 'w'), indent=1)

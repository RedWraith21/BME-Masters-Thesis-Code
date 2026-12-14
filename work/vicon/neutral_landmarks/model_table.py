"""Segment lengths and joint-center spacings (mm) of the OpenCap and Vicon (matched) scaled models
of Throwers 3 and 6, side by side, at the default pose. Run from this folder."""
import sys
sys.path.insert(0, '.')
import numpy as np
from models import joint_centers
OC = '/path/to/project/source_data/Corrected Drive Data/{}/Model/LaiUhlrich2022_scaled.osim'
VI = {'T3': '/path/to/project/source_data/Vicon Masters Thesis/OpenSim Matched/T3/T3_vicon_scaled.osim',
      'T6': '/path/to/project/source_data/Vicon Masters Thesis/OpenSim Matched T6/T6/T6_vicon_scaled.osim'}
d = lambda J, a, b: np.linalg.norm(J[a] - J[b]) * 1000
ROWS = [('GH spacing', lambda J: d(J, 'RGH', 'LGH')),
        ('hip JC spacing', lambda J: d(J, 'RHip', 'LHip')),
        ('GH height above hip JCs', lambda J: ((J['RGH'] + J['LGH']) / 2 - (J['RHip'] + J['LHip']) / 2)[1] * 1000),
        ('upper arm R (GH-elbow)', lambda J: d(J, 'RGH', 'RElbow')),
        ('upper arm L', lambda J: d(J, 'LGH', 'LElbow')),
        ('forearm R (elbow-wrist)', lambda J: d(J, 'RElbow', 'RWrist')),
        ('forearm L', lambda J: d(J, 'LElbow', 'LWrist')),
        ('thigh R (hip-knee)', lambda J: d(J, 'RHip', 'RKnee')),
        ('thigh L', lambda J: d(J, 'LHip', 'LKnee')),
        ('shank R (knee-ankle)', lambda J: d(J, 'RKnee', 'RAnkle')),
        ('shank L', lambda J: d(J, 'LKnee', 'LAnkle')),
        ('GH height above knee JCs', lambda J: ((J['RGH'] + J['LGH']) / 2 - (J['RKnee'] + J['LKnee']) / 2)[1] * 1000),
        ('ankle JC to MTP R', lambda J: d(J, 'RAnkle', 'RMTP')),
        ('ankle JC to MTP L', lambda J: d(J, 'LAnkle', 'LMTP'))]
for p in ('T3', 'T6'):
    Jo, Jv = joint_centers(OC.format(p)), joint_centers(VI[p])
    print(p)
    for name, f in ROWS:
        a, b = f(Jo), f(Jv)
        print(f'  {name:26s} OpenCap {a:6.0f}  Vicon {b:6.0f}  V/OC {100*(b/a-1):+5.1f}%')

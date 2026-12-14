"""Right upper-arm (GH-elbow joint centers) and forearm (elbow-wrist joint centers) lengths of
each scaled model, at the default pose (lengths do not depend on pose)."""
import sys

import numpy as np

sys.path.insert(0, "/path/to/project/work")
from ik_model import Model  # noqa: E402

VT = "/path/to/project/source_data/Vicon Masters Thesis/OpenSim Rescale Test"
OC = "/path/to/project/source_data/Corrected Drive Data"
IKV = "/path/to/project/source_data/IK vs Marker Videos"
MODELS = {
    "T6 OpenCap": f"{OC}/T6/Model/LaiUhlrich2022_scaled.osim",
    "T6 Vicon rescaled": f"{VT}/T6/T6_vicon_scaled.osim",
    "T3 OpenCap": f"{OC}/T3/Model/LaiUhlrich2022_scaled.osim",
    "T3 Vicon rescaled": f"{VT}/T3/T3_vicon_scaled.osim",
    "T9 OpenCap": f"{IKV}/T9/OpenSimData/Model/LaiUhlrich2022_scaled.osim",
    "T12 OpenCap": f"{IKV}/T12/OpenSimData/Model/LaiUhlrich2022_scaled.osim",
}
for name, path in MODELS.items():
    m = Model(path)
    coords = {j: np.zeros(1) for jt in m.joints for j in
              ([a[2] for a in jt["axes"] if a[2]] if jt["kind"] == "CustomJoint"
               else jt["axes"] if jt["kind"] == "PinJoint" else [])}
    _, c = m.pose(coords)
    ua = np.linalg.norm(c["acromial_r"] - c["elbow_r"]) * 1000
    fa = np.linalg.norm(c["elbow_r"] - c["radius_hand_r"]) * 1000
    print(f"{name:22s} upper arm {ua:5.0f}  forearm {fa:5.0f}  sum {ua + fa:5.0f}")

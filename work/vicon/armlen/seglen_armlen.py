"""Right upper-arm (GH-elbow) and forearm (elbow-wrist) joint-center lengths: OpenCap server
model, OpenSim 4.5 replication, arm-length test, Vicon rescaled model."""
import sys

import numpy as np

sys.path.insert(0, "/path/to/project/work")
from ik_model import Model  # noqa: E402

U = "/path/to/project/source_data"
VT = f"{U}/Vicon Masters Thesis"
for th in ("T6", "T3"):
    for name, path in (("OpenCap server", f"{U}/Corrected Drive Data/{th}/Model/"
                        "LaiUhlrich2022_scaled.osim"),
                       ("4.5 replication", f"{VT}/OpenSim Shoulder Test/LaiUhlrich2022/{th}/"
                        "LaiUhlrich2022_scaled.osim"),
                       ("arm-length test", f"{VT}/OpenSim Arm Length Test/{th}/"
                        "LaiUhlrich2022_scaled.osim"),
                       ("Vicon rescaled", f"{VT}/OpenSim Rescale Test/{th}/"
                        f"{th}_vicon_scaled.osim")):
        m = Model(path)
        coords = {j: np.zeros(1) for jt in m.joints for j in
                  ([a[2] for a in jt["axes"] if a[2]] if jt["kind"] == "CustomJoint"
                   else jt["axes"] if jt["kind"] == "PinJoint" else [])}
        _, c = m.pose(coords)
        ua = np.linalg.norm(c["acromial_r"] - c["elbow_r"]) * 1000
        fa = np.linalg.norm(c["elbow_r"] - c["radius_hand_r"]) * 1000
        print(f"{th:5s} {name:16s} upper arm {ua:6.1f}  forearm {fa:6.1f}")

"""The video reference (Throwers 9 and 12; ikvm/compare2.py) with the elbow despike applied to the IK elbow
coordinate (the reference frames stay the marked instants). VARIANT 'opencap' = OpenCap's own
.mot and model; otherwise a candidate folder variant and its scaling.
Usage: python videoref_despike.py VARIANT SCALING OUT.json"""
import os
import runpy
import sys

IKVM = "/path/to/project/scratchpad/ikvm"
K = "/path/to/project/source_data/Vicon Masters Thesis/OpenSim Candidates"
CODE = {"T9": "T9", "T12": "T12"}
sys.path[:0] = [IKVM, "/path/to/project/work/vicon/despike"]
import fk  # noqa: E402
from despike import SETTINGS, hampel  # noqa: E402

variant, scaling, out = sys.argv[1:4]
orig_model, orig_mot = fk.Model, fk.load_mot


def model(path):
    if variant == "opencap":
        return orig_model(path)
    sess = next(s for s in CODE if f"/{s}/" in path)
    return orig_model(f"{K}/{scaling}/{CODE[sess]}/LaiUhlrich2022_scaled.osim")


def load_mot(path):
    if variant != "opencap":
        trial = os.path.basename(path)[:-4]
        path = f"{K}/{variant}/{trial.split('_')[0]}/Kinematics/{trial}.mot"
    m = dict(orig_mot(path))
    m["elbow_flex_r"] = hampel(m["elbow_flex_r"], **SETTINGS)[0]
    return m


fk.Model, fk.load_mot = model, load_mot
sys.argv = [f"{IKVM}/compare2.py", out]
runpy.run_path(f"{IKVM}/compare2.py", run_name="__main__")

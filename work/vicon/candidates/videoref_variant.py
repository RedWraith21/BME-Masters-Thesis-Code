"""The hand-marked video reference (Throwers 9 and 12; scratchpad ikvm/compare2.py) re-run with one variant's
IK: the .mot and scaled model are taken from the candidate folder instead of OpenCap's. Key
frames stay the marked instants. CAND_DIR overrides the .mot folder.
Usage: python videoref_variant.py VARIANT SCALING OUT.json"""
import os
import runpy
import sys

IKVM = "/path/to/project/scratchpad/ikvm"
K = os.environ.get("CAND_DIR", "/path/to/project/source_data/Vicon Masters Thesis/OpenSim Candidates")
SCALED = "/path/to/project/source_data/Vicon Masters Thesis/OpenSim Candidates"
CODE = {"T9": "T9", "T12": "T12"}
variant, scaling, out = sys.argv[1:4]
sys.path.insert(0, IKVM)
import fk  # noqa: E402

orig_model, orig_mot = fk.Model, fk.load_mot


def model(path):
    sess = next(s for s in CODE if f"/{s}/" in path)
    return orig_model(f"{SCALED}/{scaling}/{CODE[sess]}/LaiUhlrich2022_scaled.osim")


def load_mot(path):
    trial = os.path.basename(path)[:-4]
    return orig_mot(f"{K}/{variant}/{trial.split('_')[0]}/Kinematics/{trial}.mot")


fk.Model, fk.load_mot = model, load_mot
sys.argv = [f"{IKVM}/compare2.py", out]
runpy.run_path(f"{IKVM}/compare2.py", run_name="__main__")

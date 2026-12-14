"""The video reference (Throwers 9 and 12; ikvm/compare2.py) with any .mot folder and scaled-model path
(shoulder-model FK handling installed). Key frames stay the marked instants.
Usage: python videoref_any.py MOT_DIR MODEL_TEMPLATE OUT.json   (MODEL_TEMPLATE has {code})"""
import os
import runpy
import sys

IKVM = "/path/to/project/scratchpad/ikvm"
CODE = {"T9": "T9", "T12": "T12"}
sys.path[:0] = [IKVM, "/path/to/project/work", "/path/to/project/work/vicon/candidates"]
import fk  # noqa: E402
import shoulder_patch  # noqa: E402, F401

mot_dir, template, out = sys.argv[1:4]
orig_model, orig_mot = fk.Model, fk.load_mot


def model(path):
    sess = next(s for s in CODE if f"/{s}/" in path)
    return orig_model(template.format(code=CODE[sess]))


def load_mot(path):
    trial = os.path.basename(path)[:-4]
    return orig_mot(f"{mot_dir}/{trial.split('_')[0]}/Kinematics/{trial}.mot")


fk.Model, fk.load_mot = model, load_mot
sys.argv = [f"{IKVM}/compare2.py", out]
runpy.run_path(f"{IKVM}/compare2.py", run_name="__main__")

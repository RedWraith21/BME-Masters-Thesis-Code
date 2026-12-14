"""Coarse (50 px) positions of left/right limbs per crop, to label limbs before marking."""
import glob, json, os, sys
sys.path.insert(0, "/path/to/project/work"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import throw_events as te
from camproj import camera
from prep import DATA, SESSION, VID, project, to_checker
d = sys.argv[1]
for f in sorted(glob.glob(f"{d}/*_info.json")):
    info = json.load(open(f)); trial = info["trial"]; code = trial.split("_")[0]
    t, fs, M = te.load_trc(f"{DATA}/{SESSION[code][1]}/{trial}.trc")
    for label, k in info["key_frames"].items():
        row = []
        for view in ("Cam0", "Cam1"):
            cam = camera(f"{VID}/{SESSION[code][0]}/Videos/{view}/cameraIntrinsicsExtrinsics.pickle")
            x0, y0, x1, y1, s = info["crops"][f"{trial}_{label}_{view}.png"]
            names = ["RWrist", "LWrist", "RHeel", "LHeel"]
            px = project(cam, to_checker(np.array([M[n][k] for n in names]), np.array(info["shift"])))
            disp = [(int(round(p[0] / 50) * 50), int(round(p[1] / 50) * 50)) for p in px]
            row.append(f"{view}: " + ", ".join(f"{n}~{v}" for n, v in zip(names, disp)))
        print(trial, label, " | ".join(row))

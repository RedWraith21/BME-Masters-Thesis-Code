"""Throwers 3 and 6 comparison configs for one candidate variant: OpenCap's .mot and scaled model
from the candidate folder (CAND_DIR; scaled models always from OpenSim Candidates).
Usage: python vicon_configs.py VARIANT SCALING"""
import json
import os
import sys

V = "/path/to/project/work/vicon"
K = os.environ.get("CAND_DIR", "/path/to/project/source_data/Vicon Masters Thesis/OpenSim Candidates")
SCALED = "/path/to/project/source_data/Vicon Masters Thesis/OpenSim Candidates"
variant, scaling = sys.argv[1:3]
for f in ("comparison_config_t6_rescale.json", "comparison_config_t3_rescale.json"):
    c = json.load(open(f"{V}/{f}"))
    for d in c["drives"]:
        t = d["thrower"]
        d["opencap_mot"] = f"{K}/{variant}/{t}/Kinematics/{t}_Drive{d['drive']}.mot"
        d["opencap_osim"] = f"{SCALED}/{scaling}/{t}/LaiUhlrich2022_scaled.osim"
    json.dump(c, open(f"config_{variant}_{f.split('_')[2]}.json", "w"), indent=1)

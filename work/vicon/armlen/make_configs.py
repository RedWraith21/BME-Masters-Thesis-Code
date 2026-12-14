"""Copies of the Throwers 3 and 6 comparison configs with OpenCap's .mot and scaled model taken from
an OpenSim test folder. Usage: python make_configs.py LABEL MODEL_DIR"""
import json
import sys

V = "/path/to/project/work/vicon"
WHO = {"T6": "T6", "T3": "T3"}
label, mdir = sys.argv[1:3]
for f in ("comparison_config_t6_rescale.json", "comparison_config_t3_rescale.json"):
    c = json.load(open(f"{V}/{f}"))
    for d in c["drives"]:
        base = f"{mdir}/{WHO[d['thrower']]}"
        d["opencap_mot"] = f"{base}/Kinematics/{d['thrower']}_Drive{d['drive']}.mot"
        d["opencap_osim"] = f"{base}/LaiUhlrich2022_scaled.osim"
    json.dump(c, open(f"config_{label}_{f.split('_')[2]}.json", "w"), indent=1)

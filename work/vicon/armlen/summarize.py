"""Per metric and thrower: mean OpenCap - Vicon (aligned) difference for each results file.
Usage: python summarize.py LABEL=RESULTS.json ..."""
import json
import sys

import numpy as np

runs = [a.split("=", 1) for a in sys.argv[1:]]
diff = {}
for label, path in runs:
    for r in json.load(open(path)):
        if not r["include"]:
            continue
        for x in r["rows"] + [dict(p, key_frame="plant step") for p in r["plant_step"]]:
            if x["opencap"] is None or x["vicon_aligned"] is None:
                continue
            d = x["opencap"] - x["vicon_aligned"]
            if "Top-Down" in x["metric"]:
                d = (d + 180) % 360 - 180
            diff.setdefault((x["key_frame"], x["metric"]), {}).setdefault(
                (label, r["thrower"]), []).append(d)
print(f"{'key frame / metric':70s}" + "".join(f"{lab[:8]:>9s} T6  T3" for lab, _ in runs))
for (kf, m), v in diff.items():
    cells = []
    for lab, _ in runs:
        for t in ("T6", "T3"):
            x = v.get((lab, t), [])
            cells.append(f"{np.mean(x):7.2f}" if x else "     --")
    print(f"{(kf + ' | ' + m)[:70]:70s}" + " ".join(cells))

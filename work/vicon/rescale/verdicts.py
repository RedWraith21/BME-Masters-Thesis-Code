"""Reliability labels for the OpenCap - Vicon differences, for one or more results files.

Drive-to-drive: 1.96 * s_w < pooled within-thrower SD (Consistency Ratios col E).
Between throwers: sqrt(s_b^2 + s_w^2 / 15) < 0.5 * group SD (Master Averages col F).
Reliable = both, marginal = one, unreliable = neither. s_w, s_b from Bland-Altman 2007.
Optional inclusion rules: drop Thrower 6's Drive 1, values with a Vicon IK marker RMS above
50 mm, and elbow flexion at the 0 deg floor.
Usage: python verdicts.py MOI.xlsx LABEL=RESULTS.json ...
"""
import sys
from pathlib import Path

PC = "/path/to/project/scratchpad/checks/plan_checks.py"
src = Path(PC).read_text().split("for clean in (False, True):")[0]
moi, runs = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
out = {}
for label, path in runs:
    g = {}
    sys.argv = [PC, path, moi]
    exec(src, g)
    np = g["np"]
    for clean in (False, True):
        V = g["rows"](clean)
        res = {}
        for k, (m, f) in g["M"].items():
            bias, tsd, wsd, bsd = g["ba2007"](V[(m, f)])
            d2d = 1.96 * wsd < g["pooled"][k]
            btw = np.sqrt(bsd ** 2 + wsd ** 2 / 15) < 0.5 * g["gsd"][k]
            res[k] = ("reliable" if d2d and btw else "marginal" if d2d or btw else "unreliable", d2d, btw)
        out[(label, clean)] = res
for (label, clean), res in out.items():
    labs = [v[0] for v in res.values()]
    print(f"{label:9s} {'with inclusion rules' if clean else 'as built':20s} reliable {labs.count('reliable'):2d}  "
          f"marginal {labs.count('marginal'):2d}  unreliable {labs.count('unreliable'):2d}  | drive-to-drive "
          f"{sum(v[1] for v in res.values())}/25  between {sum(v[2] for v in res.values())}/25")
keys = list(next(iter(out.values())))
print()
print(f"{'metric (rated metric)':62s} " + "  ".join(f"{l[:9]:>9s}{'+rules' if c else '':6s}" for l, c in out))
for k in keys:
    print(f"{k[:62]:62s} " + "  ".join(f"{out[(l, c)][k][0]:>15s}" for l, c in out))

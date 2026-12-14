"""Summarize smooth_test.py: per method, OpenCap - Vicon (same method) and OpenCap - Vicon
(unsmoothed at the instant), per thrower, plus s_w and s_b of the differences (one-way ANOVA,
Bland & Altman 2007). Usage: python evaluate.py smooth.json"""
import json
import sys

import numpy as np


def anova(groups):
    k = len(groups)
    n = np.array([len(g) for g in groups])
    N = n.sum()
    grand = np.concatenate(groups).mean()
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return np.sqrt(msw), np.sqrt(max(msb - msw, 0) / n0)


R = [r for r in json.load(open(sys.argv[1])) if r["workbook_v"] is not None]
print(f"{'method':12s} | vs Vicon, same method: T6 bias(SD)  T3 bias(SD)  s_w  s_b |"
      f" vs unsmoothed Vicon: T6  T3 | T6 mean OC  Vicon")
for m in R[0]["oc"]:
    line = f"{m:12s} |"
    for ref in ("same", "raw"):
        g = []
        for t in ("T6", "T3"):
            g.append(np.array([r["oc"][m] - (r["v"][m] if ref == "same" else r["v_raw"])
                               for r in R if r["thrower"] == t]))
        if ref == "same":
            sw, sb = anova(g)
            line += (f" {g[0].mean():+6.1f} ({g[0].std(ddof=1):4.1f})  {g[1].mean():+6.1f}"
                     f" ({g[1].std(ddof=1):4.1f})  {sw:4.1f} {sb:4.1f} |")
        else:
            line += f" {g[0].mean():+6.1f} {g[1].mean():+6.1f} |"
    t6 = [r for r in R if r["thrower"] == "T6"]
    line += f" {np.mean([r['oc'][m] for r in t6]):6.1f} {np.mean([r['v'][m] for r in t6]):6.1f}"
    print(line)

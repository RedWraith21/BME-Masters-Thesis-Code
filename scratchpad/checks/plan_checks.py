"""Reliability diagnostics on the pooled OpenCap - Vicon differences (aligned frame), for the 25
rated metrics.

Prints, with and without the inclusion rules (drop Thrower 6's Drive 1, values with a Vicon IK
marker RMS above 50 mm, and elbow flexion at the 0 deg floor), how many metrics pass the
drive-to-drive rule (1.96 x total SD of the differences < pooled within-thrower SD), the
between-thrower rule (|bias| + 1.96 x SD < range of thrower averages) and Hopkins' rule (within-
thrower SD < 0.2 x group SD); then normality, proportional bias, heteroscedasticity and
between-thrower bias tests on the differences. s_w and s_b follow Bland & Altman (2007).

Usage: python3 plan_checks.py RESULTS.json METRICS_OF_INTEREST.xlsx
"""
import json
import sys

import numpy as np
from openpyxl import load_workbook
from scipy import stats

R = json.load(open(sys.argv[1]))
moi = load_workbook(sys.argv[2], data_only=True)
cr, ma = moi["Consistency Ratios"], moi["Master Averages"]
pooled, rng, gsd = {}, {}, {}
for a, b in zip(cr.iter_rows(min_row=2, max_col=5, values_only=True), ma.iter_rows(min_row=2, max_col=7, values_only=True)):
    if a[1] is None:
        break
    pooled[a[1]] = a[4]
    gsd[a[1]] = b[5]
    if isinstance(b[6], str) and " to " in b[6]:
        lo, hi = map(float, b[6].split(" to "))
        rng[a[1]] = hi - lo
KF = {"RB": "reach back", "PP": "power pocket", "Release": "release"}
M = {"X-factor (Trunk–Pelvis Separation)": ("X-Factor (deg)", "reach back"),
     "Plant Foot Stride Length": ("Plant Foot Stride Length (m)", "plant step"),
     "Plant Foot Offset From Trail Foot Perpendicular to the Drive Line": ("Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)", "plant step"),
     "Plant Foot to Drive Line Angle": ("Plant Foot to Drive Line Angle (deg)", "plant"),
     "Plant Foot Offset from Pelvis Center Along the Drive Line": ("Plant Foot Offset from Pelvis Center Along the Drive Line (m)", "plant"),
     "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line": ("Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)", "plant")}
names = {x["metric"] for r in R for x in r["rows"]}
for k in pooled:
    if k in M:
        continue
    p, rest = k.split(" ", 1)
    hit = [m for m in names if m.lower().startswith(rest.lower())]
    if hit:
        M[k] = (hit[0], KF[p])


def rows(clean):
    out = {}
    for r in R:
        if clean and (r["thrower"], r["drive"]) == ("T6", 1):
            continue
        rr = r["rows"] + [dict(p, key_frame="plant step") for p in r["plant_step"]]
        for x in rr:
            if x["opencap"] is None or x["vicon_aligned"] is None:
                continue
            if clean:
                if x.get("vicon_ik_rms") is not None and x["vicon_ik_rms"] > 0.050:
                    continue
                if x["metric"] == "Elbow Flexion (deg)" and min(x["opencap"], x["vicon_own"]) <= 0.5:
                    continue
            d = x["opencap"] - x["vicon_aligned"]
            if "Top-Down" in x["metric"]:
                d = (d + 180) % 360 - 180
            out.setdefault((x["metric"], x["key_frame"]), []).append(
                (r["thrower"], d, (x["opencap"] + x["vicon_aligned"]) / 2))
    return out


def ba2007(v):
    th = np.array([t for t, _, _ in v]); d = np.array([b for _, b, _ in v])
    N, g = len(d), len(set(th))
    groups = [d[th == c] for c in sorted(set(th))]
    msw = sum(((x - x.mean()) ** 2).sum() for x in groups) / (N - g)
    msb = sum(len(x) * (x.mean() - d.mean()) ** 2 for x in groups) / (g - 1)
    k = (N ** 2 - sum(len(x) ** 2 for x in groups)) / ((g - 1) * N)
    sb2 = max(0, (msb - msw) / k)
    return d.mean(), np.sqrt(msw + sb2), np.sqrt(msw), np.sqrt(sb2)


for clean in (False, True):
    V = rows(clean)
    n_d = n_t = n_h = 0
    cnt = 0
    for k, (m, f) in M.items():
        v = V[(m, f)]; cnt += len(v)
        bias, tsd, wsd, bsd = ba2007(v)
        half = 1.96 * tsd
        n_d += half < pooled[k]; n_t += abs(bias) + half < rng[k]
        n_h += wsd < 0.2 * gsd[k] * 1  # Hopkins: typical error (within) vs 0.2 x between-thrower SD
    print(f"{'with the inclusion rules' if clean else 'as built'}: values {cnt}; drive-to-drive {n_d}/25; throwers {n_t}/25; within-SD < 0.2 group SD {n_h}/25")

V = rows(False)
sw = prop = het = thr = 0
for k, (m, f) in M.items():
    v = V[(m, f)]
    d = np.array([b for _, b, _ in v]); mean = np.array([c for _, _, c in v]); th = np.array([t for t, _, _ in v])
    sw += stats.shapiro(d).pvalue < 0.05
    prop += stats.linregress(mean, d).pvalue < 0.05
    het += stats.spearmanr(mean, np.abs(d - d.mean())).pvalue < 0.05
    thr += stats.ttest_ind(d[th == "T3"], d[th == "T6"], equal_var=False).pvalue < 0.05
    if "Top-Down" in m:
        print(m[:20], f, "max |d|", round(np.abs(d).max(), 1))
print(f"25 metrics: non-normal differences {sw}; proportional bias {prop}; heteroscedastic {het}; bias differs between throwers {thr}")

# proportional bias within thrower (removes the thrower confound)
wp = 0
for k, (m, f) in M.items():
    v = V[(m, f)]
    ps = []
    for c in ("T3", "T6"):
        d = np.array([b for t, b, _ in v if t == c]); mean = np.array([x for t, _, x in v if t == c])
        ps.append(stats.linregress(mean, d).pvalue)
    wp += min(ps) < 0.025
print("proportional bias within either thrower (Bonferroni 0.025):", wp, "of 25")

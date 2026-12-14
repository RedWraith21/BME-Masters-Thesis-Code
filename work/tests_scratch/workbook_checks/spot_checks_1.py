"""Spot checks of the metrics workbook and all_trials.pkl, part 1: the reach back source of
T2 Drive 6, flagged cells that are also Tukey outliers, T3's reach back against the manual times,
side view vs forearm vs elbow flexion, ICC by phase, T9 and T12 counted separately vs merged,
T2's valid-plant vs no-plant drives, and z-scores with the thrower left out."""
import pickle
import re
import sys

import numpy as np
import openpyxl
from scipy import stats

sys.path.insert(0, "/path/to/project/work")
import metrics_export_build as b  # noqa: E402

WB = "/path/to/project/work/Metrics_of_Interest_Results.xlsx"
R = pickle.load(open("/path/to/project/work/all_trials.pkl", "rb"))
wb = openpyxl.load_workbook(WB, data_only=True)
wrap = lambda x: (np.asarray(x, float) + 180) % 360 - 180  # noqa: E731
row_of = {(m[3], m[4]): b.FIRST_ROW + i for i, m in enumerate(b.METRICS)}


def v(t, key, name):
    x = b.key_frame_value(t, key, name)
    return x if isinstance(x, (int, float)) else None


# 1. T2 Drive 6 early flag: pipeline reach back source
t = R["T2"]["trials"][6]
print("1. T2 Drive 6 source:", t["qa"]["reach back source"][:40], "| pull onset frame", t["qa"]["pull onset frame"],
      "RB frame", t["per_frame"]["reach back"]["frame"])

# 2. orange cells that are Tukey outliers
n_hidden = 0
rows_g_differs_no_yellow = []
for code, r in R.items():
    ws = wb[f"{code} Key Frame Only Metrics"]
    for i, (_, metric, _, key, name) in enumerate(b.METRICS):
        if metric == "Plant Foot Full Brace":
            continue
        row = b.FIRST_ROW + i
        vals = [(d, t) for d, t in r["trials"].items() if not isinstance(t, str)]
        x = np.array([v(t, key, name) for _, t in vals if v(t, key, name) is not None])
        if len(x) < 4:
            continue
        avg = ws.cell(row, b.AVG_COL).value
        xs = wrap(x - avg) if name == b.TOP_DOWN else x
        q1, q3 = np.percentile(xs, [25, 75])
        if q3 == q1:
            continue
        yellow = orange_out = 0
        for d, t in vals:
            val = v(t, key, name)
            if val is None:
                continue
            xv = float(wrap(val - avg)) if name == b.TOP_DOWN else val
            out = xv < q1 - 1.5 * (q3 - q1) or xv > q3 + 1.5 * (q3 - q1)
            orange = False
            if name == b.TOP_DOWN:
                sv = v(t, key, b.SIDE_VIEW)
                orange = sv is not None and sv < -60
            if name == b.PLANT_ANGLE:
                al = v(t, key, b.PLANT_ALONG)
                orange = al is not None and abs(al) < 0.1
            if key == "reach back" and b.early_reach_back(t) is not None:
                orange = True
            if out and orange:
                orange_out += 1
            elif out:
                yellow += 1
        n_hidden += orange_out
        if orange_out and not yellow:
            rows_g_differs_no_yellow.append((code, row))
print("2. orange-hidden outliers:", n_hidden, "rows with G!=F and no yellow:", rows_g_differs_no_yellow)

# 3. T3 reach back manual agreement
ws = openpyxl.load_workbook("/path/to/project/scratchpad/xl/final.xlsx", data_only=True).active
man = {}
for rr in ws.iter_rows(min_row=4, values_only=True):
    m = re.match(r"(\w+) Drive (\d+)$", str(rr[0]))
    if m:
        man[(m[1], int(m[2]))] = rr
diffs = []
for d, t in R["T3"]["trials"].items():
    if isinstance(t, str) or t["rb_bad"]:
        continue
    pt = float(t["time"][t["per_frame"]["reach back"]["frame"]])
    rel = float(t["time"][t["per_frame"]["release"]["frame"]])
    diffs.append((d, round(man[("T3", d)][1] - pt, 3), round(rel - pt, 2)))
print("3. T3 RB manual - pipeline (s), RB before release (s):", diffs)

# 4. Side view vs forearm vs flexion inconsistency
for key in ("reach back", "power pocket", "release"):
    n = viol = 0
    lower = 0
    for r in R.values():
        for t in r["trials"].values():
            if isinstance(t, str):
                continue
            fl, sv, fa = v(t, key, b.ELBOW), v(t, key, b.SIDE_VIEW), v(t, key, "Forearm Vertical Angle (deg)")
            if None in (fl, sv, fa):
                continue
            n += 1
            if abs(sv - fa) > fl + 5:
                viol += 1
                lower += sv < fa
    print(f"4. {key}: |side-forearm| > flexion+5 in {viol}/{n}; upper arm lower in {lower}")

# 5. ICC note PP/release low? phase means
icc = wb["Variance Share (ICC)"]
by = {}
for i, m in enumerate(b.METRICS):
    val = icc.cell(b.FIRST_ROW + i, 9).value
    if isinstance(val, float):
        by.setdefault(m[0], []).append(val)
print("5. mean ICC by phase:", {k: round(np.mean(x), 2) for k, x in by.items()})

# 6. Throwers 9 and 12 double-counted vs merged ICC(1)
def icc1(groups):
    g = len(groups)
    n = np.array([len(x) for x in groups])
    big = n.sum()
    allx = np.concatenate(groups)
    msb = sum(len(x) * (x.mean() - allx.mean()) ** 2 for x in groups) / (g - 1)
    msw = sum(((x - x.mean()) ** 2).sum() for x in groups) / (big - g)
    k0 = (big - (n ** 2).sum() / big) / (g - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw), msb, msw


higher = lower = 0
deltas = []
for i, (_, metric, _, key, name) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace" or name == b.TOP_DOWN:
        continue
    gs = {c: np.array([v(t, key, name) for t in r["trials"].values()
                       if not isinstance(t, str) and v(t, key, name) is not None]) for c, r in R.items()}
    gs = {c: x for c, x in gs.items() if len(x)}
    sep, *_ = icc1(list(gs.values()))
    merged = dict(gs)
    merged["T9"] = np.concatenate([gs["T9"], gs["T12"]])
    del merged["T12"]
    mer, *_ = icc1(list(merged.values()))
    deltas.append(sep - mer)
print("6. ICC separate - merged: min %.3f max %.3f; separate higher in %d of %d" % (
    min(deltas), max(deltas), sum(d > 0 for d in deltas), len(deltas)))

# 7. T2 valid vs no-plant
ad = [t for t in R["T2"]["trials"].values() if not isinstance(t, str)]
for key, name in (("reach back", "X-Factor (deg)"), ("release", "Wrist Height (m)"),
                  ("reach back", "Spine Tilt from Vertical Along the Drive Line (deg)")):
    a = [v(t, key, name) for t in ad if b.key_frame_value(t, "plant", "time (s)") != b.NO_PLANT]
    c = [v(t, key, name) for t in ad if b.key_frame_value(t, "plant", "time (s)") == b.NO_PLANT]
    print("7. T2", name[:20], round(np.mean(a), 2), round(np.mean(c), 2),
          "p=%.4f" % stats.ttest_ind(a, c, equal_var=False).pvalue)

# 8. leave-one-out z
zs = wb["Z-Scores"]
master = wb["Master Averages"]
cnt = cnt_loo = 0
for i, m in enumerate(b.METRICS):
    row = b.FIRST_ROW + i
    avgs = {}
    for j, code in enumerate(R):
        a = master.cell(row, b.FIRST_COL + len(R) + 1 + j).value
        if isinstance(a, float):
            avgs[code] = a
    if len(avgs) < 3 or m[1] == "Plant Foot Full Brace":
        continue
    for code, a in avgs.items():
        z = zs.cell(row, 5 + list(R).index(code)).value
        others = np.array([x for c, x in avgs.items() if c != code and not
                           (code in ("T9", "T12") and c in ("T9", "T12"))])
        if m[4] == b.TOP_DOWN:
            ga = master.cell(row, b.GROUP_AVG_COL).value
            others = ga + wrap(others - ga)
            a = ga + float(wrap(a - ga))
        zl = (a - others.mean()) / others.std(ddof=1)
        cnt += abs(z) >= 2
        cnt_loo += abs(zl) >= 2
print("8. |z|>=2:", cnt, "leave-one-out (the same participant's other session also left out):", cnt_loo)

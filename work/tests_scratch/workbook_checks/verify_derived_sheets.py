"""Independent checks of the metrics workbook's derived sheets against the previous build: key
frame statistics, timing and near-tie rows, z-scores and consistency ratios against the other
throwers, ICC columns, the Two-Session Repeatability CI and power, the sensitivity noise table
and the comments on derived sheets.

Usage: python3 -I verify_derived_sheets.py NEW OLD PKL
"""
import math
import pickle
import sys

import numpy as np
import openpyxl
from scipy import stats

sys.path.insert(0, "/path/to/project/work")
import metrics_export_build as b  # noqa: E402

new = openpyxl.load_workbook(sys.argv[1], data_only=True)
old = openpyxl.load_workbook(sys.argv[2], data_only=True)
R = pickle.load(open(sys.argv[3], "rb"))
codes = list(R)
bad = 0


def wrap(x):
    return (np.asarray(x, float) + 180) % 360 - 180


def close(x, y, tol=1e-6):
    if isinstance(x, str) or isinstance(y, str) or x is None or y is None:
        return x == y
    return abs(x - y) <= tol * max(1.0, abs(y))


def fail(*a):
    global bad
    bad += 1
    if bad < 40:
        print("MISMATCH", *a)


def vals(code, key, name, keep=None):
    return np.array([v for d, t in R[code]["trials"].items() if not isinstance(t, str)
                     and (keep is None or keep(d, t))
                     for v in [b.key_frame_value(t, key, name)] if isinstance(v, (int, float))])


# 1. key frame statistics vs the previous workbook (same columns), floor-row changes
changed = []
for code in codes:
    kn, ko = new[f"{code} Key Frame Only Metrics"], old[f"{code} Key Frame Only Metrics"]
    for i, (_, metric, _, key, name) in enumerate(b.METRICS):
        row = b.FIRST_ROW + i
        for col in range(b.COUNT_COL, b.TRIAL_COL):
            o, n = ko.cell(row, col).value, kn.cell(row, col).value
            if not close(n, o):
                changed.append((code, row, col, o, n))
        for col in range(b.TRIAL_COL, kn.max_column + 1):
            if not close(kn.cell(row, col).value, ko.cell(row, col).value):
                fail("drive value changed", code, row, col)
print("1. changed key frame statistic cells:", len(changed))
for c in changed:
    ok = (b.METRICS[c[1] - 2][4] == b.ELBOW and c[2] in (b.AVG_TRIM_COL, b.CI_COL))
    if not ok:
        fail("unexpected change", c)
    else:
        print("   ", c)

# 2. timing rows and near-tie row
near_total = yes_total = judged_total = 0
for code in codes:
    kn = new[f"{code} Key Frame Only Metrics"]
    yes = judged = near = 0
    for j, (d, t) in enumerate(R[code]["trials"].items()):
        col = b.TRIAL_COL + j
        txt = b.sequence_text(t)
        if isinstance(t, str):
            continue
        rel = t["per_frame"]["release"]["frame"]
        fs = t["extra"]["fs"]
        exp = {"Reach Back": "BAD RECORDING" if t["rb_bad"] else t["per_frame"]["reach back"]["frame"],
               "Pull Onset": t["qa"]["pull onset frame"],
               "Plant Foot Full Brace": t["per_frame"]["plant"]["frame"],
               "Power Pocket": t["per_frame"]["power pocket"]["frame"]}
        for label, f in exp.items():
            got = kn.cell(b.TIME_ROW[label], col).value
            if isinstance(f, int):
                if not close(got, round((f - rel) / fs, 4), 1e-6):
                    fail("time", code, d, label, got)
            elif label.startswith("Plant"):
                want = b.STANDSTILL if t["qa"]["drive type"].startswith("standstill") else b.NO_PLANT
                if got != want:
                    fail("time text", code, d, label, got, want)
            elif got != f:
                fail("time text", code, d, label, got, f)
        pl, pp = t["per_frame"]["plant"]["frame"], t["per_frame"]["power pocket"]["frame"]
        gap = kn.cell(b.NEAR_ROW, col).value
        if isinstance(pl, int):
            if gap != pp - pl:
                fail("gap", code, d, gap, pp - pl)
        yes += txt == "Yes"
        judged += txt.startswith("No,") or txt == "Yes"
        near += txt in b.NEAR_TIE_TEXTS and isinstance(pl, int) and -3 <= pp - pl <= 0
    exp = (f"{yes} of {judged} in sequence; {near} more within 3 frames" if judged
           else b.STANDSTILL)
    if kn.cell(b.SEQ_ROW, b.COUNT_COL).value != exp:
        fail("seq count", code, kn.cell(b.SEQ_ROW, b.COUNT_COL).value, exp)
    yes_total, judged_total, near_total = yes_total + yes, judged_total + judged, near_total + near
m = new["Master Averages"]
g = m.cell(b.LAST_ROW + 3, b.GROUP_AVG_COL).value
print("2. master sequence total:", g)
if g != f"{yes_total} of {judged_total} in sequence; {near_total} more within 3 frames":
    fail("master seq total")
for j, code in enumerate(codes):
    k = sum(b.key_frame_value(t, "plant", "time (s)") == b.NO_PLANT
            for t in R[code]["trials"].values() if not isinstance(t, str))
    want = b.STANDSTILL if code == "T5" else k
    if m.cell(b.LAST_ROW + 4, b.FIRST_COL + j).value != want:
        fail("no plant", code)
    for r, label in zip(range(b.LAST_ROW + 5, b.LAST_ROW + 8),
                        ("reach back", "plant", "power pocket"), strict=True):
        x = []
        for t in R[code]["trials"].values():
            if isinstance(t, str) or (label == "reach back" and t["rb_bad"]):
                continue
            f = t["per_frame"][label]["frame"]
            if isinstance(f, int):
                x.append(round((f - t["per_frame"]["release"]["frame"]) / t["extra"]["fs"], 4))
        got = m.cell(r, b.FIRST_COL + j).value
        if x:
            want = f"{np.median(x):.2f} ({min(x):.2f} to {max(x):.2f})"
            vals_got = [float(v) for v in got.replace("(", " ").replace(")", " ")
                        .replace(" to ", " ").split()]
            vals_want = [np.median(x), min(x), max(x)]
            if max(abs(a - c) for a, c in zip(vals_got, vals_want, strict=True)) > 0.0051:
                fail("timing median", code, label, got, want)
print("   master timing/no-plant rows checked")

# 3. Z-scores against the other throwers
z = new["Z-Scores"]
second = b.LAST_ROW + 4
n1 = n2 = 0
for i, (_, metric, _, key, name) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace":
        continue
    row = b.FIRST_ROW + i
    avgs = {c: m.cell(row, b.FIRST_COL + len(codes) + 1 + j).value for j, c in enumerate(codes)}
    avgs = {c: a for c, a in avgs.items() if isinstance(a, float)}
    ga = m.cell(row, b.GROUP_AVG_COL).value
    dev = {c: (float(wrap(a - ga)) if name == b.TOP_DOWN else a - ga) for c, a in avgs.items()}
    for j, c in enumerate(codes):
        top, bot = z.cell(row, 5 + j).value, z.cell(second + i, 5 + j).value
        if c not in dev:
            continue
        others = [v for o, v in dev.items() if o != c and not ({o, c} == {"T9", "T12"})]
        want = (dev[c] - np.mean(others)) / np.std(others, ddof=1)
        if not close(bot, want, 1e-6):
            fail("loo z", c, metric, bot, want)
        n1 += abs(top) >= 2
        n2 += abs(bot) >= 2
print("3. |z|>=2 top", n1, "bottom", n2)

# 4. consistency against the other throwers and chance bands
cr = new["Consistency Ratios"]
shaded = total = 0
ratios2 = []
for i, (_, metric, _, key, name) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace":
        continue
    row = b.FIRST_ROW + i
    sds = {}
    for c in codes:
        kf = new[f"{c} Key Frame Only Metrics"]
        sd, n = kf.cell(row, b.SD_COL).value, kf.cell(row, b.COUNT_COL).value
        if isinstance(sd, float):
            sds[c] = (sd, n)
    for j, c in enumerate(codes):
        if c not in sds:
            continue
        rest = [(s, n) for o, (s, n) in sds.items() if o != c]
        ref = math.sqrt(sum((n - 1) * s * s for s, n in rest) / sum(n - 1 for s, n in rest))
        want = sds[c][0] / ref
        got = cr.cell(second + i, 6 + j).value
        if not close(got, want, 1e-6):
            fail("consistency loo", c, metric, got, want)
        ratios2.append(want)
        dfree = sds[c][1] - 1
        lo, hi = math.sqrt(stats.chi2.ppf(0.025, dfree) / dfree), math.sqrt(stats.chi2.ppf(0.975, dfree) / dfree)
        total += 1
        shaded += want < lo or want > hi
print("4. consistency (others): median %.2f, outside band %d of %d" % (np.median(ratios2), shaded, total))

# 5. ICC fixed columns present; dominant comments
icc = new["Variance Share (ICC)"]
print("5. ICC fixed:", [(icc.cell(r, 15).value, round(icc.cell(r, 16).value, 4)) for r in (5, 6, 13)],
      "BF p<0.05 rows:", sum(1 for r in range(2, 29) if isinstance(icc.cell(r, 16).value, float)
                              and icc.cell(r, 16).value < 0.05))
wbf = openpyxl.load_workbook(sys.argv[1])
print("   ICC dominant comments:", [c.coordinate for row in wbf["Variance Share (ICC)"].iter_rows()
                                    for c in row if c.comment])

# 6. Two-Session Repeatability CI and power
an = new["Two-Session Repeatability"]
for i, (_, metric, *_r) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace":
        continue
    row = b.FIRST_ROW + i
    ka, kb = (new[f"{c} Key Frame Only Metrics"] for c in ("T9", "T12"))
    na, nb = ka.cell(row, b.COUNT_COL).value, kb.cell(row, b.COUNT_COL).value
    sa, sb = ka.cell(row, b.SD_COL).value, kb.cell(row, b.SD_COL).value
    va, vb = sa ** 2 / na, sb ** 2 / nb
    df = math.floor((va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1)))
    se = math.sqrt(va + vb)
    power = (stats.t.ppf(0.975, df) + stats.t.ppf(0.8, df)) * se
    if not close(an.cell(row, 10).value, power, 1e-6):
        fail("power", metric, an.cell(row, 10).value, power)
print("6. Two-Session Repeatability power column checked; header row:", [an.cell(1, c).value for c in (8, 9, 10)])

# 7. sensitivity noise table
sv = new["Sequence Sensitivity"]
t2 = 3 + 27 + 4                     # title rows: 1, 32, 62; headers: 2, 33, 63
t3 = t2 + 27 + 3
big = 0
for j, c in enumerate(codes):
    kf = new[f"{c} Key Frame Only Metrics"]
    keep = lambda d, t: not b.sequence_text(t).startswith("No,")  # noqa: E731
    for i, (_, metric, _, key, name) in enumerate(b.METRICS):
        if metric == "Plant Foot Full Brace":
            continue
        gap = sv.cell(t2 + i, 5 + j).value
        zc = sv.cell(t3 + i, 5 + j).value
        n, sd = kf.cell(2 + i, b.COUNT_COL).value, kf.cell(2 + i, b.SD_COL).value
        k = len(vals(c, key, name, keep))
        if isinstance(gap, (int, float)):
            if k == n:
                want = "None Left Out"
            else:
                want = gap / (sd * math.sqrt((n - k) / (n * k)))
            if not close(zc, want, 1e-6):
                fail("noise z", c, metric, zc, want)
            big += isinstance(zc, (int, float)) and abs(zc) > 2
        elif zc != gap:
            fail("noise text", c, metric, zc, gap)
print("7. sensitivity |z|>2 cells:", big)

# 8. comments on derived sheets
for sh in ("Master Averages", "Z-Scores", "Consistency Ratios", "Sequence Sensitivity"):
    ws = wbf[sh]
    print("8.", sh, "comments:", sum(1 for row in ws.iter_rows() for c in row if c.comment))
print("TOTAL MISMATCHES:", bad)

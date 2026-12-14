"""Independent check of the workbook rebuilt with every angle from the IK skeleton.

1. Drive cells: equal the pipeline values (pickle); against the previous workbook only
   angle rows (other than Elbow Flexion) changed.
2. Key frame statistics: Count, Average, SD, SE, Median, Range recomputed in numpy
   (Top-Down wrapped around its circular mean).
3. Master: "average ± SD" text and the Group Average / Group SD over thrower averages.
4. Z-Scores (top table), Consistency Ratios (pooled SD and ratios), ICC(1).
5. Two-Session Repeatability: averages, difference, Welch p.

Usage: python3 -I verify_ik_all.py NEW_XLSX OLD_XLSX PKL
"""
import math
import pickle
import sys

sys.path.insert(0, "/path/to/project/work")
import numpy as np  # noqa: E402
import openpyxl  # noqa: E402
from scipy import stats  # noqa: E402

import metrics_export_build as b  # noqa: E402

new = openpyxl.load_workbook(sys.argv[1], data_only=True)
old = openpyxl.load_workbook(sys.argv[2], data_only=True)
R = pickle.load(open(sys.argv[3], "rb"))
codes = list(R)
bad = 0
ANGLES = {n for *_, n in b.METRICS if n.endswith("(deg)") and n != "Elbow Flexion (deg)"}


def fail(*a):
    global bad
    bad += 1
    if bad < 30:
        print("MISMATCH", *a)


def close(x, y, tol=1e-6):
    if isinstance(x, str) or isinstance(y, str) or x is None or y is None:
        return x == y
    return abs(x - y) <= tol * max(1.0, abs(y))


def wrap(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def circ_center(x):
    """Wrap values to within 180 deg of their circular mean (as the workbook does)."""
    c = math.degrees(math.atan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean()))
    return c + wrap(x - c)


def values(code, key, name):
    out = []
    for t in R[code]["trials"].values():
        if isinstance(t, str):
            continue
        v = b.key_frame_value(t, key, name)
        if isinstance(v, (int, float)):
            out.append(float(v))
    x = np.array(out)
    return circ_center(x) if name == b.TOP_DOWN and len(x) else x


# 1 + 2. key frame sheets
avg, sd, cnt = {}, {}, {}
changed_rows = set()
for code in codes:
    kn, ko = new[f"{code} Key Frame Only Metrics"], old[f"{code} Key Frame Only Metrics"]
    valid = [(d, t) for d, t in R[code]["trials"].items()]
    for i, (_, metric, _, key, name) in enumerate(b.METRICS):
        row = b.FIRST_ROW + i
        for j, (d, t) in enumerate(valid):
            col = b.TRIAL_COL + j
            got, was = kn.cell(row, col).value, ko.cell(row, col).value
            if not isinstance(t, str):
                want = b.key_frame_value(t, key, name)
                if isinstance(want, float) and not close(got, want, 1e-9):
                    fail("drive cell", code, d, metric, got, want)
            if not close(got, was, 1e-9):
                changed_rows.add(name)
        if metric == "Plant Foot Full Brace":
            continue
        x = values(code, key, name)
        n = len(x)
        c = kn.cell(row, b.COUNT_COL).value
        if c != n:
            fail("count", code, metric, c, n)
        if n < 2:
            continue
        a, s = x.mean(), x.std(ddof=1)
        a_shown = float(wrap(a)) if name == b.TOP_DOWN else a
        avg[(code, metric)], sd[(code, metric)], cnt[(code, metric)] = a_shown, s, n
        for col, want in ((b.AVG_COL, a_shown), (b.SD_COL, s), (b.SE_COL, s / math.sqrt(n)),
                          (b.MED_COL, float(wrap(np.median(x))) if name == b.TOP_DOWN
                           else np.median(x)),
                          (b.RANGE_COL, x.max() - x.min())):
            if not close(kn.cell(row, col).value, want, 1e-6):
                fail("stat", code, metric, col, kn.cell(row, col).value, want)
unexpected = changed_rows - ANGLES
print("1. rows whose drive cells changed:", len(changed_rows), "| non-angle rows changed:",
      sorted(unexpected))
bad += len(unexpected)

# 3. master
m = new["Master Averages"]
group = {}
for i, (_, metric, _, key, name) in enumerate(b.METRICS):
    row = b.FIRST_ROW + i
    if metric == "Plant Foot Full Brace":
        continue
    av = []
    for j, code in enumerate(codes):
        txt = m.cell(row, b.FIRST_COL + j).value
        if (code, metric) in avg:
            fmt = b.FORMATS[b.METRICS[i][2]]
            dec = len(fmt.split(".")[1]) if "." in fmt else 0
            want = f"{avg[(code, metric)]:.{dec}f} ± {sd[(code, metric)]:.{dec}f}"
            if not str(txt).startswith(want.replace("-", "-")):
                fail("master", code, metric, txt, want)
            av.append(avg[(code, metric)])
    av = np.array(av)
    if name == b.TOP_DOWN:
        av = circ_center(av)
    ga, gs = m.cell(row, b.GROUP_AVG_COL).value, m.cell(row, b.GROUP_SD_COL).value
    want_a = float(wrap(av.mean())) if name == b.TOP_DOWN else av.mean()
    if not close(ga, want_a, 1e-6) or not close(gs, av.std(ddof=1), 1e-6):
        fail("group", metric, ga, want_a, gs, av.std(ddof=1))
    group[metric] = (want_a, av.std(ddof=1))
print("3. master and group columns checked")

# 4. z-scores, consistency, ICC(1)
z = new["Z-Scores"]
cr = new["Consistency Ratios"]
icc = new["Variance Share (ICC)"]
for i, (_, metric, _, key, name) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace":
        continue
    row = b.FIRST_ROW + i
    ga, gs = group[metric]
    have = [c for c in codes if (c, metric) in avg]
    num = sum((cnt[(c, metric)] - 1) * sd[(c, metric)] ** 2 for c in have)
    den = sum(cnt[(c, metric)] - 1 for c in have)
    pooled = math.sqrt(num / den)
    if not close(cr.cell(row, 5).value, pooled, 1e-6):
        fail("pooled", metric, cr.cell(row, 5).value, pooled)
    for j, code in enumerate(codes):
        if code not in have:
            continue
        diff = float(wrap(avg[(code, metric)] - ga)) if name == b.TOP_DOWN \
            else avg[(code, metric)] - ga
        if not close(z.cell(row, 5 + j).value, diff / gs, 1e-6):
            fail("z", code, metric, z.cell(row, 5 + j).value, diff / gs)
        if not close(cr.cell(row, 6 + j).value, sd[(code, metric)] / pooled, 1e-6):
            fail("ratio", code, metric)
    # ICC(1), unequal n
    g = len(have)
    big_n = sum(cnt[(c, metric)] for c in have)
    means = np.array([avg[(c, metric)] for c in have])
    if name == b.TOP_DOWN:
        means = ga + wrap(means - ga)
    grand = sum(cnt[(c, metric)] * mu for c, mu in zip(have, means, strict=True)) / big_n
    msb = sum(cnt[(c, metric)] * (mu - grand) ** 2
              for c, mu in zip(have, means, strict=True)) / (g - 1)
    msw = num / (big_n - g)
    k0 = (big_n - sum(cnt[(c, metric)] ** 2 for c in have) / big_n) / (g - 1)
    want = (msb - msw) / (msb + (k0 - 1) * msw)
    if not close(icc.cell(row, 9).value, want, 1e-4):
        fail("ICC", metric, icc.cell(row, 9).value, want)
print("4. z-scores, consistency ratios, ICC(1) checked")

# 5. Two-Session Repeatability sheet
an = new["Two-Session Repeatability"]
for i, (_, metric, *_r) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace":
        continue
    row = b.FIRST_ROW + i
    a1, a2 = avg[("T9", metric)], avg[("T12", metric)]
    s1, s2 = sd[("T9", metric)], sd[("T12", metric)]
    n1, n2 = cnt[("T9", metric)], cnt[("T12", metric)]
    d = float(wrap(a2 - a1)) if b.METRICS[i][4] == b.TOP_DOWN else a2 - a1
    va, vb = s1 ** 2 / n1, s2 ** 2 / n2
    df = (va + vb) ** 2 / (va ** 2 / (n1 - 1) + vb ** 2 / (n2 - 1))
    p = 2 * stats.t.sf(abs(d) / math.sqrt(va + vb), math.floor(df))
    if not (close(an.cell(row, 7).value, d, 1e-6) and close(an.cell(row, 11).value, p, 1e-6)):
        fail("Two-Session", metric, an.cell(row, 7).value, d, an.cell(row, 11).value, p)
print("5. Two-Session Repeatability sheet checked")
print("TOTAL MISMATCHES:", bad)

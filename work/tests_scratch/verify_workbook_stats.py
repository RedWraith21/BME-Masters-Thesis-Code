"""Independent checks of the metrics workbook's statistics columns and summary tables against the
previous build: SE and CI, sequence counts, elbow-floor notes, ICC without the dominant thrower,
the Two-Session Welch and Holm tests, sequence sensitivity, the T2 subset table and T5's
missing-value text.

Usage: python3 -I verify_workbook_stats.py NEW OLD PKL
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
wrap = lambda x: (np.asarray(x, float) + 180) % 360 - 180  # noqa: E731
bad = 0


def close(x, y, tol=1e-6):
    if isinstance(y, str) or isinstance(x, str) or x is None or y is None:
        return x == y
    return abs(x - y) <= tol * max(1.0, abs(y))


def vals(code, key, name, keep=None):
    out = []
    for d, t in R[code]["trials"].items():
        if isinstance(t, str) or (keep and not keep(d, t)):
            continue
        v = b.key_frame_value(t, key, name)
        if isinstance(v, (int, float)):
            out.append(v)
    return np.array(out, float)


# 1. key frame statistics: old columns unchanged; SE/CI correct; trimmed changes only at IQR 0
OLD = {"avg": 6, "sd": 8, "med": 9, "iqr": 10, "rng": 11, "trim": 7}
NEW = {"avg": b.AVG_COL, "sd": b.SD_COL, "med": b.MED_COL, "iqr": b.IQR_COL,
       "rng": b.RANGE_COL, "trim": b.AVG_TRIM_COL}
trim_changed = []
for code in R:
    kn, ko = new[f"{code} Key Frame Only Metrics"], old[f"{code} Key Frame Only Metrics"]
    for i, (_, metric, _, key, name) in enumerate(b.METRICS):
        row = b.FIRST_ROW + i
        for k in OLD:
            o, n = ko.cell(row, OLD[k]).value, kn.cell(row, NEW[k]).value
            if k == "trim":
                if not close(n, o):
                    trim_changed.append((code, metric, o, n, kn.cell(row, b.IQR_COL).value))
                continue
            if not close(n, o) and not (isinstance(o, str) and isinstance(n, str)):
                bad += 1
                print("stat changed", code, metric, k, o, n)
        if metric == "Plant Foot Full Brace":
            continue
        x = vals(code, key, name)
        se, ci = kn.cell(row, b.SE_COL).value, kn.cell(row, b.CI_COL).value
        if len(x) >= 2:
            avg, sd = kn.cell(row, b.AVG_COL).value, kn.cell(row, b.SD_COL).value
            e_se = sd / math.sqrt(len(x))
            h = stats.t.ppf(0.975, len(x) - 1) * e_se
            lo, hi = avg - h, avg + h
            if name == b.TOP_DOWN:
                lo, hi = wrap(lo), wrap(hi)
            fmt = {"deg": "{:.1f}", "m": "{:.3f}", "ms": "{:.0f}", "s": "{:.2f}"}[b.METRICS[i][2]]
            e_ci = f"{fmt.format(lo)} to {fmt.format(hi)}".replace("-0.0 ", "0.0 ")
            if not close(se, e_se) or ci.replace("-0.0 ", "0.0 ") != e_ci:
                bad += 1
                print("SE/CI", code, metric, se, e_se, ci, e_ci)
print("trimmed averages changed:", len(trim_changed))
for t in trim_changed:
    print("   ", t)

# 2. sequence counts (key frame sheets and master)
master = new["Master Averages"]
tot_yes = tot_judged = 0
for j, code in enumerate(R):
    texts = [b.sequence_text(t) for t in R[code]["trials"].values()]
    yes = texts.count("Yes")
    judged = yes + sum(x.startswith("No,") for x in texts)
    tot_yes += yes
    tot_judged += judged
    kn = new[f"{code} Key Frame Only Metrics"]
    got = kn.cell(b.SEQ_ROW, b.COUNT_COL).value
    exp = f"{yes} of {judged} in sequence" if judged else b.STANDSTILL
    m = master.cell(b.LAST_ROW + 3, b.FIRST_COL + j).value
    if got != exp or m != exp:
        bad += 1
        print("sequence count", code, got, m, exp)
g = master.cell(b.LAST_ROW + 3, b.GROUP_AVG_COL).value
print("master group sequence:", g)
bad += g != f"{tot_yes} of {tot_judged} in sequence"

# 3. master elbow floor suffix and comments
for j, code in enumerate(R):
    for i, m in enumerate(b.METRICS):
        cell = master.cell(b.FIRST_ROW + i, b.FIRST_COL + j)
        if m[4] == b.ELBOW:
            x = vals(code, m[3], m[4])
            z = int((x == 0).sum())
            if (f"({z} of {len(x)} at 0°)" in str(cell.value)) != (z > 0):
                bad += 1
                print("floor suffix", code, m[1], cell.value, z)
comments = [(master.cell(1, c.column).value, master.cell(c.row, 2).value, c.comment.text[:40])
            for row in master.iter_rows() for c in row if c.comment]
print("master comments:", len(comments))
for c in comments:
    print("   ", c)

# 4. ICC without the dominant thrower
icc = new["Variance Share (ICC)"]
for i, (_, metric, _, key, name) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace":
        continue
    row = b.FIRST_ROW + i
    ga = master.cell(row, b.GROUP_AVG_COL).value
    groups = {}
    for code in R:
        x = vals(code, key, name)
        if len(x) == 0:
            continue
        if name == b.TOP_DOWN:
            c = new[f"{code} Key Frame Only Metrics"].cell(row, b.AVG_COL).value
            x = wrap(x - c) + wrap(c - ga)
        groups[code] = x
    ss = {c: ((x - x.mean()) ** 2).sum() for c, x in groups.items()}
    top = max(ss, key=ss.get)
    share = ss[top] / sum(ss.values())
    rest = [x for c, x in groups.items() if c != top]
    gg, n = len(rest), np.array([len(x) for x in rest])
    big = n.sum()
    grand = np.concatenate(rest).mean()
    msb = sum(len(x) * (x.mean() - grand) ** 2 for x in rest) / (gg - 1)
    msw = sum(((x - x.mean()) ** 2).sum() for x in rest) / (big - gg)
    k0 = (big - (n ** 2).sum() / big) / (gg - 1)
    e_icc = (msb - msw) / (msb + (k0 - 1) * msw)
    dom = icc.cell(row, 12).value
    exp_dom = f"{share:.0%}, {R[top]['name']}"
    if dom != exp_dom or not close(icc.cell(row, 13).value, math.sqrt(msw)) \
            or not close(icc.cell(row, 14).value, e_icc):
        bad += 1
        print("ICC w/o", metric, dom, exp_dom, icc.cell(row, 13).value, math.sqrt(msw),
              icc.cell(row, 14).value, e_icc)
    for c in range(5, 12):
        o = old["Variance Share (ICC)"].cell(row, c).value
        if not close(icc.cell(row, c).value, o):
            bad += 1
            print("ICC old column changed", metric, c)

# 5. Two-Session Repeatability sheet: Welch p (df truncated as TDIST does) and Holm
an, ps = new["Two-Session Repeatability"], []
for i, (_, metric, *_rest) in enumerate(b.METRICS):
    if metric == "Plant Foot Full Brace":
        continue
    row = b.FIRST_ROW + i
    ka, kb = (new[f"{c} Key Frame Only Metrics"] for c in ("T9", "T12"))
    na, nb = ka.cell(row, b.COUNT_COL).value, kb.cell(row, b.COUNT_COL).value
    sa, sb = ka.cell(row, b.SD_COL).value, kb.cell(row, b.SD_COL).value
    diff = an.cell(row, 7).value
    va, vb = sa ** 2 / na, sb ** 2 / nb
    df = (va + vb) ** 2 / (va ** 2 / (na - 1) + vb ** 2 / (nb - 1))
    p = 2 * stats.t.sf(abs(diff) / math.sqrt(va + vb), math.floor(df))
    ps.append((row, p))
    if not close(an.cell(row, 9).value, p, 1e-6):
        bad += 1
        print("Welch p", metric, an.cell(row, 9).value, p)
m = len(ps)
order = sorted(ps, key=lambda x: x[1])
adj, run = {}, 0.0
for k, (row, p) in enumerate(order):
    run = max(run, min(1.0, (m - k) * p))
    adj[row] = run
holm_yes = 0
for row, _ in ps:
    got = an.cell(row, 11).value
    if not close(got, adj[row], 1e-6):
        bad += 1
        print("Holm", row, got, adj[row])
    holm_yes += an.cell(row, 12).value == "Yes"
    if (an.cell(row, 12).value == "Yes") != (adj[row] < 0.05):
        bad += 1
print("Holm Yes:", holm_yes, [an.cell(r, 2).value for r, _ in ps if an.cell(r, 12).value == "Yes"])

# 6. sequence sensitivity tables
sens = new["Sequence Sensitivity"]
second = b.LAST_ROW + 6
for j, code in enumerate(R):
    keep = lambda d, t: not b.sequence_text(t).startswith("No,")  # noqa: E731
    for i, (_, metric, _, key, name) in enumerate(b.METRICS):
        if metric == "Plant Foot Full Brace":
            continue
        row = b.FIRST_ROW + i
        every = new[f"{code} Key Frame Only Metrics"].cell(row, b.AVG_COL).value
        got, gap = sens.cell(row, 5 + j).value, sens.cell(second + i, 5 + j).value
        if isinstance(every, str):
            ok = got == every and gap == every
        else:
            x = vals(code, key, name, keep)
            if len(x) == 0:
                ok = got == "All Out of Sequence" and gap == got
            else:
                e = float(wrap(every + wrap(x - every).mean())) if name == b.TOP_DOWN \
                    else x.mean()
                d = float(wrap(every - e)) if name == b.TOP_DOWN else every - e
                ok = close(got, e) and close(gap, d, 1e-5)
        if not ok:
            bad += 1
            print("sensitivity", code, metric, got, gap)

# 7. Thrower 2 subset table
ad = new["T2 Key Frame Only Metrics"]
start = next(r for r in range(30, 80) if str(ad.cell(r, 5).value).startswith("Average, Drives"))
r = start + 1
for i, (phase, metric, _, key, name) in enumerate(b.METRICS):
    if phase == "Plant Step":
        continue
    def has_plant(d, t):
        return b.key_frame_value(t, "plant", "time (s)") != b.NO_PLANT
    out = []
    for keep in (has_plant, lambda d, t: not has_plant(d, t)):
        x = vals("T2", key, name, keep)
        c = ad.cell(b.FIRST_ROW + i, b.AVG_COL).value
        out.append(float(wrap(c + wrap(x - c).mean())) if name == b.TOP_DOWN else x.mean())
    got = [ad.cell(r, c).value for c in (5, 6, 7)]
    dif = float(wrap(out[0] - out[1])) if name == b.TOP_DOWN else out[0] - out[1]
    if not (close(got[0], out[0]) and close(got[1], out[1]) and close(got[2], dif, 1e-5)):
        bad += 1
        print("T2", metric, got, out)
    r += 1
print("Thrower 2 table rows ok from row", start)

# 8. Thrower 5 missing text and the elbow note
hl = new["T5 Key Frame Only Metrics"]
print("T5 texts:", sorted({str(hl.cell(row, c).value) for row in range(2, 29) for c in (6, 8)
                           if isinstance(hl.cell(row, c).value, str)}))
print("T3 elbow note:", [str(c.value) for c in new["T3 Key Frame Only Metrics"]["B"]
                         if c.value and str(c.value).startswith("Elbow flexion at")])
print("TOTAL MISMATCHES:", bad)

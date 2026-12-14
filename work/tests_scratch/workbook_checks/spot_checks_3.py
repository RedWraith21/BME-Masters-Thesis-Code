"""Spot checks, part 3: spine tilt vs shoulder angle, power pocket timing vs wrist offset and
Top-Down angle, post-release elbow spikes, the Tukey flag rate expected under normal data, T8's
reach back Top-Down circular mean, and the workbook's comments and notes text."""
import pickle
import sys

import numpy as np
import openpyxl
from scipy import stats

sys.path.insert(0, "/path/to/project/work")
import metrics_export_build as b  # noqa: E402

WB = "/path/to/project/work/Metrics_of_Interest_Results.xlsx"
R = pickle.load(open("/path/to/project/work/all_trials.pkl", "rb"))
SH = "Shoulder Line to Drive Line Angle (deg)"
TILT = "Spine Tilt from Vertical Along the Drive Line (deg)"
OFF = "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)"
wrap = lambda x: (np.asarray(x, float) + 180) % 360 - 180  # noqa: E731


def v(t, key, name):
    x = b.key_frame_value(t, key, name)
    return x if isinstance(x, (int, float)) else None


# spine tilt vs sin(shoulder angle) at reach back, within thrower
xs, ys = [], []
for r in R.values():
    pts = [(np.sin(np.radians(v(t, "reach back", SH))), v(t, "reach back", TILT))
           for t in r["trials"].values() if not isinstance(t, str)
           and v(t, "reach back", SH) is not None and v(t, "reach back", TILT) is not None]
    if len(pts) > 3:
        p = np.array(pts)
        xs += list(p[:, 0] - p[:, 0].mean())
        ys += list(p[:, 1] - p[:, 1].mean())
res = stats.linregress(xs, ys)
print("within-thrower tilt vs sin(shoulder): slope %.1f r %.2f p %.2g n %d" % (
    res.slope, res.rvalue, res.pvalue, len(xs)))

# PP time before release vs PP wrist offset and Top-Down, within thrower
for name in (OFF, b.TOP_DOWN):
    xs, ys = [], []
    for r in R.values():
        pts = []
        for t in r["trials"].values():
            if isinstance(t, str) or v(t, "power pocket", name) is None:
                continue
            tm = t["time"]
            lead = float(tm[t["per_frame"]["release"]["frame"]] - tm[t["per_frame"]["power pocket"]["frame"]])
            pts.append((lead, v(t, "power pocket", name)))
        if len(pts) > 3:
            p = np.array(pts)
            xs += list(p[:, 0] - p[:, 0].mean())
            yy = wrap(p[:, 1] - p[:, 1].mean()) if name == b.TOP_DOWN else p[:, 1] - p[:, 1].mean()
            ys += list(yy)
    res = stats.linregress(xs, ys)
    print("within-thrower PP lead time vs %s: r %.2f p %.2g n %d" % (name[:25], -res.rvalue, res.pvalue, len(xs)))

# post-release elbow spikes (> 40 deg up then back within 8 frames)
spikes = {}
for code, r in R.items():
    for d, t in r["trials"].items():
        if isinstance(t, str):
            continue
        s = np.asarray(t["series"]["Elbow Flexion (deg)"], float)
        f = t["per_frame"]["release"]["frame"]
        w = s[f:f + 9]
        if len(w) > 2:
            peak = np.argmax(w)
            if 0 < peak < len(w) - 1 and w[peak] - w[0] > 40 and w[peak] - w[peak:].min() > 40:
                spikes.setdefault(code, []).append(d)
print("post-release spikes:", {k: len(x) for k, x in spikes.items()}, "total", sum(map(len, spikes.values())))
t9_d13 = R["T9"]["trials"][13]
f = t9_d13["per_frame"]["release"]["frame"]
print("   T9 Drive 13 elbow around release:", np.round(np.asarray(t9_d13["series"]["Elbow Flexion (deg)"])[f - 2:f + 5], 1),
      "PP", round(t9_d13["per_frame"]["power pocket"]["Elbow Flexion (deg)"], 1))

# Tukey flag rate under normal data with the actual n per row
rng = np.random.default_rng(1)
ns = []
for r in R.values():
    for _, metric, _, key, name in b.METRICS:
        if metric == "Plant Foot Full Brace":
            continue
        n = sum(v(t, key, name) is not None for t in r["trials"].values() if not isinstance(t, str))
        if n >= 4:
            ns.append(n)
sims = []
for _ in range(400):
    k = 0
    for n in ns:
        x = rng.normal(size=n)
        q1, q3 = np.percentile(x, [25, 75])
        k += ((x < q1 - 1.5 * (q3 - q1)) | (x > q3 + 1.5 * (q3 - q1))).sum()
    sims.append(k)
print("Tukey flags expected under normal data: mean %.0f (95%% %d-%d) vs 181 + 15 hidden" % (
    np.mean(sims), *np.percentile(sims, [2.5, 97.5])))

# T8 RB Top-Down: circular mean vs workbook mean
x = np.array([v(t, "reach back", b.TOP_DOWN) for t in R["T8"]["trials"].values()
              if not isinstance(t, str) and v(t, "reach back", b.TOP_DOWN) is not None])
cm = np.degrees(np.arctan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean()))
rbar = np.hypot(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean())
print("T8 RB TD circular mean %.1f, R %.2f, workbook mean %.1f, max |dev| %.0f" % (
    cm, rbar, cm + wrap(x - cm).mean(), np.abs(wrap(x - cm)).max()))

wb = openpyxl.load_workbook(WB)
# Raw Data comment and T2 blank columns
ad = wb["T2 Raw Data"]
print("comment:", ad["A1"].comment.text[:160])
rows = [r for r in range(2, ad.max_row + 1) if str(ad.cell(r, 1).value).startswith("Plant Foot Stride")]
hdr = [ad.cell(1, c).value for c in range(1, ad.max_column + 1)]
c1 = hdr.index("T2 Drive 1") + 1
print("T2 Drive 1 stride block values:", {ad.cell(r, c1).value for r in rows[:50]})
# sign note text, drive line definition anywhere in notes
master = wb["Master Averages"]
txt = " ".join(str(c.value) for row in master.iter_rows(min_row=30) for c in row if c.value)
print("'drive line is' defined on master notes:", "drive line is" in txt or "drive line =" in txt.lower())
print("SIGN_NOTE:", b.SIGN_NOTE[:200])

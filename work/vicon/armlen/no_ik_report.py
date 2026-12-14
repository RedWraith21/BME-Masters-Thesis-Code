"""Report for no_ik_test.py: the current IK pipeline (workbook) next to the three no-IK variants,
for the 25 rated metrics. The IK column is recomputed with the same functions from all_trials.pkl
and comparison_results_both_rescale.json, and checked against the workbook's SDs.
Usage: python no_ik_report.py NO_IK.json"""
import json
import pickle
import sys

import numpy as np
from openpyxl import load_workbook

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/armlen"]
from metrics_export_build import METRICS  # noqa: E402
from no_ik_test import TOP_DOWN, ba2007, group, wrap  # noqa: E402

W = "/path/to/project/work"
PLAN = [(p, kf, m) for _, p, _, kf, m in METRICS if p not in ("Plant Foot Full Brace",
                                                                 "Plant to Pull Timing")]


def ik_summary():
    data = pickle.load(open(f"{W}/all_trials.pkl", "rb"))
    res = json.load(open(f"{W}/vicon/comparison_results_both_rescale.json"))
    moi = load_workbook(f"{W}/Metrics_of_Interest_Results.xlsx", data_only=True)
    book = {}
    for a, b in zip(moi["Consistency Ratios"].iter_rows(min_row=2, max_col=5, values_only=True),
                    moi["Master Averages"].iter_rows(min_row=2, max_col=7, values_only=True),
                    strict=False):
        if a[1] is None:
            break
        book[a[1]] = (a[4], b[5])
    out = {}
    for p, kf, m in PLAN:
        vals = {}
        for code, th in data.items():
            for t in th["trials"].values():
                if isinstance(t, str) or (kf == "reach back" and t["rb_bad"]):
                    continue
                x = t["plant_step"][m] if kf == "plant step" else t["per_frame"][kf][m]
                if isinstance(x, (int, float)):
                    vals.setdefault(code, []).append(x)
        pooled, gsd = group(vals, m == TOP_DOWN)
        pairs = []
        for r in res:
            if not r["include"]:
                continue
            rows = r["plant_step"] if kf == "plant step" else [
                x for x in r["rows"] if x["key_frame"] == kf]
            for x in rows:
                if x["metric"] == m and x["opencap"] is not None and \
                        x["vicon_aligned"] is not None:
                    d = x["opencap"] - x["vicon_aligned"]
                    pairs.append((r["thrower"], float(wrap(d)) if m == TOP_DOWN else d))
        sw, sb = ba2007(pairs)
        bias = {t: float(np.mean([d for c, d in pairs if c == t])) for t in ("T6", "T3")}
        out[" | ".join((kf, m))] = dict(
            pooled=pooled, gsd=gsd, s_w=sw, s_b=sb, bias=bias, d2d=1.96 * sw < pooled,
            btw=float(np.sqrt(sb ** 2 + sw ** 2 / 15)) < 0.5 * gsd, book=book[p])
    return out


def label(s):
    return "reliable" if s["d2d"] and s["btw"] else "marginal" if s["d2d"] or s["btw"] \
        else "unreliable"


def main(path):
    r = json.load(open(path))
    runs = {"IK (now)": ik_summary(), **r["summary"]}
    worst = max(abs(s["pooled"] - s["book"][0]) / s["book"][0] + abs(s["gsd"] - s["book"][1])
                / s["book"][1] for s in runs["IK (now)"].values())
    print(f"IK check vs workbook SDs: worst relative difference {worst:.3f}\n")
    for name, s in runs.items():
        labs = [label(s[" | ".join((kf, m))]) for _, kf, m in PLAN]
        print(f"{name:9s} reliable {labs.count('reliable'):2d}  marginal "
              f"{labs.count('marginal'):2d}  unreliable {labs.count('unreliable'):2d}"
              f"  | drive-to-drive "
              f"{sum(s[' | '.join((kf, m))]['d2d'] for _, kf, m in PLAN)}/25  between "
              f"{sum(s[' | '.join((kf, m))]['btw'] for _, kf, m in PLAN)}/25")
    print(f"\n{'metric':58s}" + "".join(f"{n:>26s}" for n in runs))
    print(f"{'':58s}" + "".join(f"{'T6    T3      verdict':>26s}" for _ in runs))
    for p, kf, m in PLAN:
        k = " | ".join((kf, m))
        cells = "".join(f"{s[k]['bias']['T6']:7.1f}{s[k]['bias']['T3']:6.1f}  {label(s[k]):>11s}"
                        if "(m)" not in m else
                        f"{s[k]['bias']['T6'] * 1000:7.0f}{s[k]['bias']['T3'] * 1000:6.0f}"
                        f"  {label(s[k]):>11s}" for s in runs.values())
        print(f"{p[:58]:58s}{cells}")


if __name__ == "__main__":
    main(sys.argv[1])

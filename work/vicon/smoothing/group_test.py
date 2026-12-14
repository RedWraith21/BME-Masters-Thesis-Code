"""Test only: effect of each smoothing method on every thrower's power-pocket elbow flexion
(all_trials.pkl, current pipeline), and the two reliability rules with the
OpenCap-Vicon differences of Throwers 3 and 6 (same method on both systems; peak windows +-6 frames here).
Rules: drive-to-drive 1.96 s_w < pooled within-thrower SD; between throwers
sqrt(s_b^2 + s_w^2/15) < 0.5 x SD of the 13 thrower means.
Usage: python group_test.py ALL_TRIALS.pkl SMOOTH.json"""
import json
import pickle
import sys

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt


FS = 60.0


def lp(x, fc):
    b, a = butter(4, fc / (FS / 2), "low")
    return filtfilt(b, a, x)


METHODS = {
    "none": lambda x, i: x[i],
    "avg5": lambda x, i: np.mean(x[i - 2:i + 3]),
    "med5": lambda x, i: median_filter(x, 5, mode="nearest")[i],
    "med7": lambda x, i: median_filter(x, 7, mode="nearest")[i],
    "lp8": lambda x, i: lp(x, 8)[i],
    "lp6": lambda x, i: lp(x, 6)[i],
    "lp4": lambda x, i: lp(x, 4)[i],
    "lp8_peak": lambda x, i: lp(x, 8)[i - 6:i + 7].max(),
    "lp6_peak": lambda x, i: lp(x, 6)[i - 6:i + 7].max(),
    "lp4_peak": lambda x, i: lp(x, 4)[i - 6:i + 7].max(),
}


def anova(groups):
    k, n = len(groups), np.array([len(g) for g in groups])
    N = n.sum()
    grand = np.concatenate(groups).mean()
    msw = sum(((g - g.mean()) ** 2).sum() for g in groups) / (N - k)
    msb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups) / (k - 1)
    n0 = (N - (n ** 2).sum() / N) / (k - 1)
    return np.sqrt(msw), np.sqrt(max(msb - msw, 0) / n0)


def main(pkl, smooth_json):
    data = pickle.load(open(pkl, "rb"))
    pairs = [r for r in json.load(open(smooth_json)) if r["workbook_v"] is not None]
    print(f"{'method':9s} pooled-within-SD group-SD | T6 bias T3 bias  s_w  s_b |"
          f" rule1 1.96s_w<SDw  rule2 avg-err<0.5SDg | thrower means (min-max)")
    for name, f in METHODS.items():
        per = {}
        for code, th in data.items():
            v = []
            for t in th["trials"].values():
                if isinstance(t, str):
                    continue
                x = np.asarray(t["series"]["Elbow Flexion (deg)"], float)
                v.append(float(f(x, t["per_frame"]["power pocket"]["frame"])))
            per[code] = np.array(v)
        ss = sum(((v - v.mean()) ** 2).sum() for v in per.values())
        sdw = np.sqrt(ss / (sum(len(v) for v in per.values()) - len(per)))
        means = np.array([v.mean() for v in per.values()])
        sdg = means.std(ddof=1)
        g = []
        for t in ("T6", "T3"):
            g.append(np.array([f(np.asarray(r["oc_series"]), r["frame"])
                               - f(np.asarray(r["v_series"]), r["frame"])
                               for r in pairs if r["thrower"] == t]))
        sw, sb = anova(g)
        avg_err = np.sqrt(sb ** 2 + sw ** 2 / 15)
        print(f"{name:9s} {sdw:8.1f} {sdg:12.1f} | {g[0].mean():+7.1f} {g[1].mean():+8.1f}"
              f" {sw:5.1f} {sb:4.1f} | {1.96 * sw:5.1f} {'PASS' if 1.96 * sw < sdw else 'fail'}"
              f"  {avg_err:5.1f} vs {0.5 * sdg:4.1f} {'PASS' if avg_err < 0.5 * sdg else 'fail'}"
              f" | {means.min():5.1f}-{means.max():5.1f}")


if __name__ == "__main__":
    main(*sys.argv[1:3])

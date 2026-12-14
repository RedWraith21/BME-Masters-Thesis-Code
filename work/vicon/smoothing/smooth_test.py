"""Test only (not adopted): smoothing the elbow-flexion curve before taking the power-pocket
value. Each method is applied identically to OpenCap's IK elbow flexion and to Vicon's IK
elbow flexion resampled onto OpenCap's frames (synced instants), so both systems get the same
metric definition; the unsmoothed Vicon value at the same instant is also reported.

Methods (OpenCap 60 Hz frames):
  none          current: value at the power-pocket frame
  lp{fc}        zero-phase 4th-order Butterworth low-pass at fc Hz, value at the pocket frame
  lp{fc}_peak   same filter, highest value in the pocket search window (anchor -0.30 s to
                +0.033 s, as in POWER POCKET METHOD)
  med{n}        n-frame running median, value at the pocket frame
  avg5          mean of the pocket frame +-2 frames
  hampel        Hampel filter (+-3 frames, 3 scaled MADs) then value at the pocket frame
Usage: python smooth_test.py OUT.json"""
import json
import sys

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon"]
from throw_events import load_mot, load_trc, throw_anchor  # noqa: E402

FS = 60.0


def lp(x, fc):
    b, a = butter(4, fc / (FS / 2), "low")
    return filtfilt(b, a, x)


def hampel(x, k=3, n=3.0):
    y = x.copy()
    for i in range(len(x)):
        w = x[max(i - k, 0):i + k + 1]
        m = np.median(w)
        s = 1.4826 * np.median(np.abs(w - m))
        if s > 0 and abs(x[i] - m) > n * s:
            y[i] = m
    return y


def methods(x, i, lo, hi):
    out = {"none": x[i], "avg5": float(np.mean(x[i - 2:i + 3])), "hampel": hampel(x)[i]}
    for fc in (12, 8, 6, 4):
        f = lp(x, fc)
        out[f"lp{fc}"] = f[i]
        out[f"lp{fc}_peak"] = float(f[lo:hi + 1].max())
    for n in (3, 5, 7):
        out[f"med{n}"] = median_filter(x, size=n, mode="nearest")[i]
    return {k: float(v) for k, v in out.items()}


def main(out_path):
    cfg = {(d["thrower"], d["drive"]): d for d in
           json.load(open("/path/to/project/work/vicon/elbow_pp/config_both_rescale.json"))["drives"]}
    rows = []
    for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
        x = next((x for x in r["rows"] if x["key_frame"] == "power pocket"
                  and x["metric"] == "Elbow Flexion (deg)"), None)
        if not r["include"] or x is None or x["vicon_time"] is None:
            continue
        d = cfg[(r["thrower"], r["drive"])]
        to, qo = load_mot(d["opencap_mot"])
        tv, qv = load_mot(d["vicon_mot"])
        to, tv = to - to[0], tv - tv[0]
        _, fs, mk = load_trc(d["opencap_trc"])
        anchor = throw_anchor(mk, fs, "r", 12.0).frame
        lo, hi = max(0, anchor - round(0.30 * fs)), min(len(to) - 1, anchor + round(fs / 30))
        i, lag = x["frame"], x["vicon_time"] - x["time"]
        oc = np.asarray(qo["elbow_flex_r"], float)
        vi = np.interp(to + lag, tv, np.asarray(qv["elbow_flex_r"], float),
                       left=np.nan, right=np.nan)
        ok = np.isfinite(vi)
        vi[~ok] = np.interp(np.flatnonzero(~ok), np.flatnonzero(ok), vi[ok])
        rows.append(dict(thrower=r["thrower"], drive=r["drive"], frame=i,
                         workbook_oc=x["opencap"], workbook_v=x["vicon_own"],
                         oc=methods(oc, i, lo, hi), v=methods(vi, i, lo, hi),
                         v_raw=float(np.interp(to[i] + lag, tv, qv["elbow_flex_r"])),
                         oc_series=oc.tolist(), v_series=vi.tolist()))
    json.dump(rows, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])

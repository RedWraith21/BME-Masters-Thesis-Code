"""Test only (not adopted): drive-keypoint arm lengths with the standing hold left out.
Rule (set before the results): a frame is a hold frame when the right wrist keypoint (12 Hz)
moves slower than V m/s and sits at or above the right elbow keypoint (hand raised, not hanging
at the side). Lengths: median over the remaining frames of each drive, then over the drives;
total 0.332 x height split by those proportions. V = 0.25 m/s; 0.15 and 0.40 reported for
sensitivity. Criteria: Throwers 3 and 6 vs Vicon; T9 vs T12 (same arm); the ratio-outlier check.
Usage: python hold_test.py"""
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work"]
from metrics_export_analyze import THROWERS  # noqa: E402
from throw_events import load_trc, lowpass  # noqa: E402

DATA = "/path/to/project/data"
# height_m from each session's OpenCap sessionMetadata; Winter's arm fraction, as session_lengths.py
HEIGHT = {"T9": 1.83, "T12": 1.83, "T6": 1.88, "T13": 1.60, "T1": 1.75, "T2": 1.70, "T4": 1.73,
          "T5": 1.63, "T7": 1.75, "T3": 1.83, "T8": 1.63, "T10": 1.90, "T11": 1.78}
WINTER_ARM = 0.332
VICON = {"T6": (327.6, 308.9), "T3": (309.8, 292.2)}
SPEEDS = (None, 0.15, 0.25, 0.40)


def fill(x):
    x = x.copy()
    for j in range(3):
        bad = ~np.isfinite(x[:, j])
        if bad.any() and (~bad).any():
            x[bad, j] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad, j])
    return x


def lengths(v):
    out, held = {}, {}
    for code, folder, _, n, bad, _ in THROWERS:
        per, frac = [], []
        for d in range(1, n + 1):
            if d in bad:
                continue
            _, fs, m = load_trc(f"{DATA}/{folder}/{code}_Drive{d}.trc")
            ua = np.linalg.norm(m["RShoulder"] - m["RElbow"], axis=1) * 1000
            fa = np.linalg.norm(m["RElbow"] - m["RWrist"], axis=1) * 1000
            keep = np.ones(len(ua), bool)
            if v is not None:
                w, e = lowpass(fill(m["RWrist"]), fs), lowpass(fill(m["RElbow"]), fs)
                speed = np.linalg.norm(np.gradient(w, 1 / fs, axis=0), axis=1)
                keep = ~((speed < v) & (w[:, 1] >= e[:, 1]))
            frac.append(1 - keep.mean())
            per.append((np.nanmedian(ua[keep]), np.nanmedian(fa[keep])))
        a, b = np.median(per, axis=0)
        total = WINTER_ARM * HEIGHT[code] * 1000
        out[code] = (total * a / (a + b), total * b / (a + b))
        held[code] = float(np.mean(frac))
    return out, held


def main():
    for v in SPEEDS:
        L, held = lengths(v)
        ratio = {c: a / b for c, (a, b) in L.items()}
        mid = np.median(list(ratio.values()))
        mad = 1.4826 * np.median([abs(x - mid) for x in ratio.values()])
        flagged = [c for c, x in ratio.items() if abs(x - mid) / mad > 3]
        name = "all frames" if v is None else f"hold < {v:.2f} m/s left out"
        print(f"\n{name}")
        for c in ("T6", "T3"):
            a, b = L[c]
            print(f"  {c}  {a:4.0f} / {b:4.0f}   minus Vicon {a - VICON[c][0]:+4.0f} / "
                  f"{b - VICON[c][1]:+4.0f}")
        print(f"  T9 {L['T9'][0]:4.0f} / {L['T9'][1]:4.0f}   T12 {L['T12'][0]:4.0f} / "
              f"{L['T12'][1]:4.0f}   difference {L['T12'][0] - L['T9'][0]:+4.0f} / "
              f"{L['T12'][1] - L['T9'][1]:+4.0f}")
        print("  all: " + "  ".join(f"{c} {a:.0f}/{b:.0f}" for c, (a, b) in L.items()))
        print("  frames left out (mean of drives): " + "  ".join(
            f"{c} {100 * h:.0f}%" for c, h in held.items()))
        print(f"  ratio outliers: {flagged or 'none'} (median {mid:.2f}, scaled MAD {mad:.3f})")


if __name__ == "__main__":
    main()

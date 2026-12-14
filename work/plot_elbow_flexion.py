"""Plot one metric against time for every drive of one thrower, aligned on release.

Reads the per-frame series from the thrower's "<CODE> Raw Data" sheet of
Metrics_of_Interest_Results.xlsx, where every drive's time axis is already measured
from release (0 s = release).

Usage:
    python plot_elbow_flexion.py WORKBOOK [--thrower T9] [--metric "Elbow Flexion"]
                                          [--window -1.0 0.05] [--out FILE.png]
                                          [--title TEXT] [--color COLOR]
                                          [--no-header] [--no-legend] [--mean-sd]
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

TIME_COL, FIRST_DRIVE_COL = 4, 5          # Raw Data columns D (time from release) and E on
# Raw Data rows holding each drive's key frame times, in seconds from release
# Metrics of the throwing (right) side; the others (trunk, shoulder line) have no side
RIGHT_SIDE_WORDS = ("Elbow", "Wrist", "Forearm", "Plant Foot")
KEY_FRAME_ROWS = {"Key Frame Time: Reach Back": "Reach Back",
                  "Key Frame Time: Power Pocket": "Power Pocket"}


def read_series(workbook, code, metric):
    """{drive name: (time, values)} for one metric of one thrower, plus the thrower's
    display name, the metric's units and {key frame: (mean, sample SD) of its time from
    release over the drives}
    (drives without a time for a key frame, e.g. a bad reach back recording, are left out).
    Frames a drive does not have are left out of the series."""
    wb = load_workbook(workbook, read_only=True, data_only=True)
    header = next(wb["Master Averages"].iter_rows(min_row=1, max_row=1, values_only=True))
    name = next((h for h in header if isinstance(h, str) and h.endswith(f"({code})")), code)
    rows = wb[f"{code} Raw Data"].iter_rows(values_only=True)
    drives = list(next(rows))[FIRST_DRIVE_COL - 1:]
    series = {d: ([], []) for d in drives}
    units = None
    key_frames = {}
    current = current_units = None      # name and units are merged: only a block's first row
    for row in rows:
        if row[0] is not None:
            current, current_units = row[0], row[1]
        if row[0] in KEY_FRAME_ROWS:
            times = [v for v in row[FIRST_DRIVE_COL - 1:] if isinstance(v, (int, float))]
            key_frames[KEY_FRAME_ROWS[row[0]]] = (float(np.mean(times)),
                                                  float(np.std(times, ddof=1)))
        if current != metric:
            continue
        units = current_units
        t = row[TIME_COL - 1]
        for d, v in zip(drives, row[FIRST_DRIVE_COL - 1:], strict=False):
            if isinstance(v, (int, float)):
                series[d][0].append(t)
                series[d][1].append(v)
    wb.close()
    if units is None:
        raise SystemExit(f"No metric named {metric!r} on the {code} Raw Data sheet.")
    return (name, units, key_frames,
            {d: (np.array(t), np.array(v)) for d, (t, v) in series.items() if t})


def colors(n):
    """n distinct colors: the ten strong tab20 hues first, then the light ones."""
    order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    return [plt.cm.tab20(order[k % 20]) for k in range(n)]


def mean_sd(series):
    """Time, mean, sample SD and number of drives at every time point that at least two drives
    have (the drives share one time grid: frames counted from release)."""
    by_time = {}
    for t, v in series.values():
        for ti, vi in zip(np.round(t, 6), v, strict=True):
            by_time.setdefault(ti, []).append(vi)
    times = np.array(sorted(k for k, x in by_time.items() if len(x) >= 2))
    vals = [np.array(by_time[k]) for k in times]
    return (times, np.array([x.mean() for x in vals]), np.array([x.std(ddof=1) for x in vals]),
            np.array([len(x) for x in vals]))


def plot(name, code, metric, units, key_frames, series, window, out, title=None, color=None,
         header=True, legend=True, summary=False):
    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="white")
    if summary:                                   # mean of all drives with a +-1 SD band
        t, mean, sd, n = mean_sd(series)
        keep = (t >= window[0]) & (t <= window[1])
        c = color or plt.cm.tab20(0)
        ax.fill_between(t[keep], (mean - sd)[keep], (mean + sd)[keep], color=c, alpha=0.25,
                        lw=0, label="± 1 SD")
        ax.plot(t[keep], mean[keep], color=c, lw=2.0, label=f"Mean of {len(series)} drives")
        print(f"drives per time point in the window: {n[keep].min()} to {n[keep].max()}")
    else:
        palette = [color] * len(series) if color else colors(len(series))
        for (drive, (t, v)), c in zip(series.items(), palette, strict=True):
            keep = (t >= window[0]) & (t <= window[1])
            ax.plot(t[keep], v[keep], color=c, lw=1.6, label=drive.replace(f"{code} ", ""))
    marks = [(t, f"Mean {label}\n{t:.3f} ± {sd:.3f} s")
             for label, (t, sd) in key_frames.items()]
    for t, label in marks + [(0.0, "Release")]:
        ax.axvline(t, color="0.25", ls="--", lw=1.3, zorder=0)
        # label reads upward just left of its line, inside the plot, so labels never collide
        ax.text(t, 0.98, label + " ", transform=ax.get_xaxis_transform(), rotation=90,
                ha="right", va="top", fontsize=9, color="0.25",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
    ax.set_xlim(*window)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))           # grid every 0.1 s
    if units == "deg":                         # grid every 10 deg, or 5 over a small span
        low, high = ax.get_ylim()
        ax.yaxis.set_major_locator(MultipleLocator(10 if high - low > 50 else 5))
    if header:
        ax.set_title(metric, fontweight="bold", fontsize=13)
    unit = "°" if units == "deg" else units
    side = " – Right" if any(w in metric for w in RIGHT_SIDE_WORDS) else ""
    ax.set_ylabel(f"{metric}{side} ({unit})", fontsize=11)
    ax.set_xlabel("Time relative to release (s)", fontsize=11)
    ax.grid(True, ls="--", lw=0.7, color="0.8")
    ax.tick_params(direction="in", length=4)
    for spine in ax.spines.values():
        spine.set_color("0.6")
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=True,
                  edgecolor="0.7", title=None if summary else "Drive", title_fontsize=9)
    fig.suptitle(title or f"{name} — {metric} by Drive (Right Side)", fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--thrower", default="T9", help="thrower code, e.g. T9, T12, T6")
    ap.add_argument("--metric", default="Elbow Flexion",
                    help="metric name as in column A of the Raw Data sheet")
    ap.add_argument("--window", nargs=2, type=float, default=(-1.0, 0.05),
                    metavar=("START", "END"), help="seconds from release (default -1.0 0.05)")
    ap.add_argument("--out", type=Path, help="output image (default: <CODE>_<metric>.png)")
    ap.add_argument("--title", help="figure title (default: thrower and metric)")
    ap.add_argument("--color", help="one color for every drive, e.g. #1f77b4 (default: a "
                                    "different color per drive)")
    ap.add_argument("--no-header", action="store_true",
                    help="leave out the bold metric name above the plot")
    ap.add_argument("--no-legend", action="store_true", help="leave out the legend")
    ap.add_argument("--mean-sd", action="store_true",
                    help="plot the mean of all drives with a shaded +-1 SD band instead of "
                         "each drive")
    args = ap.parse_args()
    name, units, key_frames, series = read_series(args.workbook, args.thrower, args.metric)
    for label, (t, sd) in key_frames.items():
        print(f"{label} time: {t:+.4f} +- {sd:.4f} s from release")
    out = args.out or Path(f"{args.thrower}_{args.metric.replace(' ', '_')}.png")
    plot(name, args.thrower, args.metric, units, key_frames, series, args.window, out,
         args.title, args.color, not args.no_header, not args.no_legend, args.mean_sd)
    print(f"{len(series)} drives plotted -> {out}")


if __name__ == "__main__":
    main()

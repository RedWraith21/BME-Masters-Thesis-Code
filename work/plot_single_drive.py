"""Plot one metric against time for a single drive of one thrower, aligned on release.

Reads the per-frame series and the drive's key frame times from the thrower's "<CODE> Raw
Data" sheet of Metrics_of_Interest_Results.xlsx, where time is measured from release
(0 s = release). The dashed lines mark this drive's own reach back, power pocket and release.

Usage:
    python plot_single_drive.py WORKBOOK [--thrower T9] [--drive 6] [--metric "Elbow Flexion"]
                                         [--window -1.0 0.05] [--out FILE.png]
                                         [--title TEXT] [--color COLOR]
                                         [--no-header] [--no-legend]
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
KEY_FRAME_ROWS = {"Key Frame Time: Reach Back": "Reach Back",
                  "Key Frame Time: Power Pocket": "Power Pocket"}


def read_drive(workbook, code, drive, metric):
    """(thrower display name, metric units, {key frame: time from release}, time, values) for
    one drive. Frames the drive does not have are left out."""
    wb = load_workbook(workbook, read_only=True, data_only=True)
    header = next(wb["Master Averages"].iter_rows(min_row=1, max_row=1, values_only=True))
    name = next((h for h in header if isinstance(h, str) and h.endswith(f"({code})")), code)
    rows = wb[f"{code} Raw Data"].iter_rows(values_only=True)
    drives = list(next(rows))
    label = f"{code} Drive {drive}"
    if label not in drives:
        raise SystemExit(f"{label} is not on the {code} Raw Data sheet (bad trial or no such "
                         "drive).")
    col = drives.index(label)
    units, key_frames, t, v = None, {}, [], []
    current = current_units = None      # name and units are merged: only a block's first row
    for row in rows:
        if row[0] is not None:
            current, current_units = row[0], row[1]
        if row[0] in KEY_FRAME_ROWS and isinstance(row[col], (int, float)):
            key_frames[KEY_FRAME_ROWS[row[0]]] = float(row[col])
        if current == metric:
            units = current_units
            if isinstance(row[col], (int, float)):
                t.append(row[TIME_COL - 1])
                v.append(row[col])
    wb.close()
    if units is None:
        raise SystemExit(f"No metric named {metric!r} on the {code} Raw Data sheet.")
    return name, units, key_frames, np.array(t), np.array(v)


def drive_color(drive):
    """The drive's color in the all-drives plot (tab20, strong hues first)."""
    order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    return plt.cm.tab20(order[(drive - 1) % 20])


def draw(name, code, drive, metric, units, key_frames, t, v, window, title=None, color=None,
         header=True, legend=True, figsize=(8.5, 5.2)):
    """The single-drive figure; returns (figure, axes)."""
    fig, ax = plt.subplots(figsize=figsize, facecolor="white")
    keep = (t >= window[0]) & (t <= window[1])
    ax.plot(t[keep], v[keep], color=color or drive_color(drive), lw=1.8,
            label=f"Drive {drive}")
    marks = [(time, f"{label}\n{time:.3f} s") for label, time in key_frames.items()]
    for time, label in marks + [(0.0, "Release")]:
        ax.axvline(time, color="0.25", ls="--", lw=1.3, zorder=0)
        # label reads upward just left of its line, inside the plot, so labels never collide
        ax.text(time, 0.98, label + " ", transform=ax.get_xaxis_transform(), rotation=90,
                ha="right", va="top", fontsize=9, color="0.25",
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
    ax.set_xlim(*window)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))           # grid every 0.1 s
    if units == "deg":
        ax.yaxis.set_major_locator(MultipleLocator(10))        # grid every 10 deg
    if header:
        ax.set_title(metric, fontweight="bold", fontsize=13)
    unit = "°" if units == "deg" else units
    ax.set_ylabel(f"{metric} – Right ({unit})", fontsize=11)
    ax.set_xlabel("Time relative to release (s)", fontsize=11)
    ax.grid(True, ls="--", lw=0.7, color="0.8")
    ax.tick_params(direction="in", length=4)
    for spine in ax.spines.values():
        spine.set_color("0.6")
    if legend:
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), fontsize=9, frameon=True,
                  edgecolor="0.7", title="Drive", title_fontsize=9)
    fig.suptitle(title or f"{name} — {metric}, Drive {drive} (Right Side)", fontsize=14)
    fig.tight_layout()
    return fig, ax


def plot(name, code, drive, metric, units, key_frames, t, v, window, out, title=None,
         color=None, header=True, legend=True):
    fig, _ = draw(name, code, drive, metric, units, key_frames, t, v, window, title, color,
                  header, legend)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--thrower", default="T9", help="thrower code, e.g. T9, T12, T6")
    ap.add_argument("--drive", type=int, default=6, help="drive number (default 6)")
    ap.add_argument("--metric", default="Elbow Flexion",
                    help="metric name as in column A of the Raw Data sheet")
    ap.add_argument("--window", nargs=2, type=float, default=(-1.0, 0.05),
                    metavar=("START", "END"), help="seconds from release (default -1.0 0.05)")
    ap.add_argument("--out", type=Path,
                    help="output image (default: <CODE>_Drive<N>_<metric>.png)")
    ap.add_argument("--title", help="figure title (default: thrower, metric and drive)")
    ap.add_argument("--color", help="line color, e.g. tab:blue or #1f77b4 (default: the "
                                    "drive's color in the all-drives plot)")
    ap.add_argument("--no-header", action="store_true",
                    help="leave out the bold metric name above the plot")
    ap.add_argument("--no-legend", action="store_true", help="leave out the legend")
    args = ap.parse_args()
    name, units, key_frames, t, v = read_drive(args.workbook, args.thrower, args.drive,
                                               args.metric)
    for label, time in key_frames.items():
        print(f"{label} time: {time:+.4f} s from release")
    out = args.out or Path(f"{args.thrower}_Drive{args.drive}_"
                           f"{args.metric.replace(' ', '_')}.png")
    plot(name, args.thrower, args.drive, args.metric, units, key_frames, t, v, args.window,
         out, args.title, args.color, not args.no_header, not args.no_legend)
    print(f"Drive {args.drive} plotted -> {out}")


if __name__ == "__main__":
    main()

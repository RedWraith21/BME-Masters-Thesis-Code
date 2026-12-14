"""Plot the mean +-1 SD of one metric for two or more sessions on one chart, aligned on release.

Each session is one thrower code on the workbook (e.g. T9 and T12, two sessions of one thrower).
Its mean is a solid line in the session's color and its +-1 SD band is hatched in the same
color, with a different hatch direction per session so the bands stay readable where they
overlap. The dashed vertical lines mark each session's mean reach back and power pocket
times (in the session's color); one label per key frame gives every session's mean +- SD.

Usage:
    python plot_sessions_mean_sd.py WORKBOOK [--sessions T9 T12]
        [--labels "Session 1" "Session 2"] [--colors "#1f77b4" "#d62728"]
        [--hatches "\\\\\\\\" "////"] [--metric "Elbow Flexion"] [--window -1.0 0.05]
        [--title TEXT] [--out FILE.png]

plot_elbow_flexion.py must be in the same folder.
"""
import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import MultipleLocator  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))   # plot_elbow_flexion.py beside it
from plot_elbow_flexion import RIGHT_SIDE_WORDS, mean_sd, read_series  # noqa: E402

# "\\" runs from top left to bottom right, "/" from top right to bottom left
DEFAULT_HATCHES = ["\\\\\\\\", "////", "xxxx", "----"]   # 4 repeats = dense
DEFAULT_COLORS = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd"]


def plot(workbook, codes, labels, colors, hatches, metric, window, out, title=None):
    plt.rcParams["hatch.linewidth"] = 0.6
    fig, ax = plt.subplots(figsize=(8.5, 5.2), facecolor="white")
    handles, key_frames, units = [], {}, None
    for code, label, color, hatch in zip(codes, labels, colors, hatches, strict=True):
        _, units, frames, series = read_series(workbook, code, metric)
        t, mean, sd, n = mean_sd(series)
        keep = (t >= window[0]) & (t <= window[1])
        ax.fill_between(t[keep], (mean - sd)[keep], (mean + sd)[keep], facecolor="none",
                        edgecolor=color, hatch=hatch, lw=0, alpha=0.6)
        line, = ax.plot(t[keep], mean[keep], color=color, lw=2.0)
        handles.append(((Patch(facecolor="white", edgecolor=color, hatch=hatch, lw=0), line),
                        label))
        for frame, (time, spread) in frames.items():
            key_frames.setdefault(frame, []).append((time, spread, label, color))
        print(f"{label} ({code}): {len(series)} drives, {n[keep].min()} to {n[keep].max()} per "
              "time point in the window")

    for frame, entries in key_frames.items():
        for time, _, _, color in entries:
            ax.axvline(time, color=color, ls="--", lw=1.3, zorder=0)
        # one label for the key frame, just left of its earliest line, listing every session
        text = "\n".join([f"Mean {frame}"] + [f"{label}: {time:.3f} ± {spread:.3f} s"
                                              for time, spread, label, _ in entries])
        ax.text(min(e[0] for e in entries), 0.98, text + " ", transform=ax.get_xaxis_transform(),
                rotation=90, ha="right", va="top", fontsize=8, color="0.25", linespacing=1.2,
                bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})
    ax.axvline(0.0, color="0.25", ls="--", lw=1.3, zorder=0)
    ax.text(0.0, 0.98, "Release ", transform=ax.get_xaxis_transform(), rotation=90, ha="right",
            va="top", fontsize=9, color="0.25",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1.5})

    ax.set_xlim(*window)
    ax.xaxis.set_major_locator(MultipleLocator(0.1))           # grid every 0.1 s
    if units == "deg":                         # grid every 10 deg, or 5 over a small span
        low, high = ax.get_ylim()
        ax.yaxis.set_major_locator(MultipleLocator(10 if high - low > 50 else 5))
    unit = "°" if units == "deg" else units
    side = " – Right" if any(w in metric for w in RIGHT_SIDE_WORDS) else ""
    ax.set_ylabel(f"{metric}{side} ({unit})", fontsize=11)
    ax.set_xlabel("Time relative to release (s)", fontsize=11)
    ax.grid(True, ls="--", lw=0.7, color="0.8")
    ax.tick_params(direction="in", length=4)
    for spine in ax.spines.values():
        spine.set_color("0.6")

    # legend in one row just above the plot, under the title
    ax.legend([h for h, _ in handles], [lbl for _, lbl in handles], loc="lower center",
              bbox_to_anchor=(0.5, 1.0), ncol=len(handles), frameon=False, fontsize=10,
              handlelength=2.6, columnspacing=2.0, borderaxespad=0.3)
    fig.suptitle(title or metric, fontsize=14)
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--sessions", nargs="+", default=["T9", "T12"],
                    help="thrower codes, one per session (default T9 T12)")
    ap.add_argument("--labels", nargs="+", help="legend labels (default Session 1, 2, ...)")
    ap.add_argument("--colors", nargs="+", help="one color per session (default blue, red)")
    ap.add_argument("--hatches", nargs="+", help="one matplotlib hatch per session (default "
                                                 "\\\\\\\\ then ////)")
    ap.add_argument("--metric", default="Elbow Flexion",
                    help="metric name as in column A of the Raw Data sheet")
    ap.add_argument("--window", nargs=2, type=float, default=(-1.0, 0.05),
                    metavar=("START", "END"), help="seconds from release (default -1.0 0.05)")
    ap.add_argument("--title", help="figure title (default: the metric name)")
    ap.add_argument("--out", type=Path, help="output image (default: "
                                             "<CODES>_<metric>_Sessions_Mean_SD.png)")
    args = ap.parse_args()
    k = len(args.sessions)
    labels = args.labels or [f"Session {i + 1}" for i in range(k)]
    colors = args.colors or DEFAULT_COLORS[:k]
    hatches = args.hatches or DEFAULT_HATCHES[:k]
    if not len(labels) == len(colors) == len(hatches) == k:
        raise SystemExit("Give one label, color and hatch per session.")
    out = args.out or Path(f"{'_'.join(args.sessions)}_{args.metric.replace(' ', '_')}"
                           "_Sessions_Mean_SD.png")
    plot(args.workbook, args.sessions, labels, colors, hatches, args.metric, args.window, out,
         args.title)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

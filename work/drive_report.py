"""Single-page report for one drive: four metric cards and a power pocket quadrant map.

Each card shows the drive's value of one key frame metric against an optimal target range:
    green  = within the target range,
    yellow = outside it by no more than the card's margin (the arrow gives the direction),
    red    = further outside it.
Yellow ranges: X-Factor 25 to 65 deg, Elbow Flexion up to 25 deg, Spine Tilt -25 to 25 deg,
Plant to Pull Timing -250 ms or more.

The map plots the drive's power pocket elbow flexion against its power pocket elbow-shoulder
line top-down angle (shown as "PP Timing": the angle grows as the elbow swings out from across
the chest toward release, so a larger angle at the power pocket means the arm is further
through its swing). The dashed lines at the ideal values split it into four quadrants; the
green box is within 5 deg of the ideal on both axes and the yellow box within 15 deg. The map
also shows the session's other drives as numbered open circles: by default the five usable
drives before this one (fewer when the session has fewer before it).

Values come from the "<CODE> Key Frame Only Metrics" sheets of
Metrics_of_Interest_Results.xlsx; thrower names from the header of "Master Averages".

Usage:
    python drive_report.py WORKBOOK [--thrower T9] [--drive 6] [--out T9_Drive6_Report]
                                    [--title TEXT] [--session N] [--others 1 2 3 4 5]
The title defaults to "Session N - Drive D"; N is the number ending the thrower code (T12 ->
2), else 1.
Writes OUT.pdf and OUT.png.
"""
import argparse
from collections import namedtuple
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Patch, Rectangle  # noqa: E402
from openpyxl import load_workbook  # noqa: E402

# low / high = optimal target range (None = open-ended); margin = width of the yellow band
Target = namedtuple("Target", "low high margin")
# (card title, metric name in column B of the Key Frame Only Metrics sheet, target, sign note)
CARDS = [
    ("RB X-Factor", "X-factor (Trunk–Pelvis Separation)", Target(40, 50, 15),
     "+ = shoulders turned past the hips"),
    ("RB Elbow Flexion", "RB Elbow Flexion", Target(0, 15, 10),
     "0 = straight arm; larger = more bent"),
    ("RB Spine Tilt", "RB Spine Tilt from Vertical Along the Drive Line", Target(-10, 10, 15),
     "+ = leaning toward the target, − = away from it"),
    ("Plant to Pull Timing", "Plant to Pull Timing", Target(0, None, 250),
     "− = pull starts before full brace on the plant foot"),
]
# power pocket map axes: (label, metric, ideal value)
MAP_X = ("PP Timing", "PP Elbow-Shoulder Line to Shoulder Line Top-Down Angle", 0)
MAP_Y = ("PP Elbow Flexion", "PP Elbow Flexion", 90)
GREEN_HALF, YELLOW_HALF = 5, 15        # map zones: deg from the ideal on each axis
CIRCULAR = {MAP_X[1]}                  # angles that wrap at +-180 deg
QUADRANTS = {(0, 1): "More bent · Earlier", (1, 1): "More bent · Later",
             (0, 0): "Straighter · Earlier", (1, 0): "Straighter · Later"}
X_ENDS = ("← elbow across the chest", "elbow swung out →")

NAME_COL, UNITS_COL, FIRST_DRIVE_COL = 2, 3, 14          # Key Frame sheet columns B, C and N
FIRST_THROWER_COL = 8                                    # Master Averages column H

FONT = ["Inter", "DejaVu Sans"]        # DejaVu Sans supplies the icon glyphs Inter lacks
INK, MUTED, FAINT, PAGE = "#0F172A", "#64748B", "#CBD5E1", "#F8FAFC"
STYLE = {   # status: (border, card fill, icon fill, title color, number color)
    "good": ("#A7F3D0", "#F3FDF8", "#D1FAE5", "#065F46", "#059669"),
    "warn": ("#FDE68A", "#FFFCF0", "#FEF3C7", "#92400E", "#D97706"),
    "alert": ("#FECDD3", "#FFF5F6", "#FFE4E6", "#9F1239", "#E11D48"),
    "none": ("#E2E8F0", "#FFFFFF", "#F1F5F9", "#334155", "#94A3B8"),
}
GREEN_ZONE, YELLOW_ZONE = "#D1FAE5", "#FEF3C7"
SYMBOLS = {"deg": "°", "ms": " ms", "m": " m", "s": " s"}
OTHER_COLOR = "#2563EB"
PREVIOUS_DRIVES = 5                    # other drives shown on the map by default


def wrap(deg):
    """An angle in degrees mapped to -180..180."""
    return (deg + 180.0) % 360.0 - 180.0


def shown(value, units):
    """The value as the report prints it (whole degrees and ms, else two decimals)."""
    return round(value) if units in ("deg", "ms") else round(value, 2)


def fmt(value, units):
    """A value with its unit symbol and a true minus sign."""
    text = f"{shown(value, units):.0f}" if units in ("deg", "ms") else f"{value:.2f}"
    return text.replace("-", "−") + SYMBOLS.get(units, f" {units}")


def miss(value, target, units):
    """How far the printed value lies outside the target range: 0 inside it, + above it,
    - below it."""
    v = shown(value, units)
    if target.low is not None and v < target.low:
        return v - target.low
    if target.high is not None and v > target.high:
        return v - target.high
    return 0


def status(value, target, units):
    """good inside the target, warn within its margin outside it, alert beyond."""
    off = abs(miss(value, target, units))
    return "good" if off == 0 else "warn" if off <= target.margin else "alert"


def target_text(target, units):
    """The target range as printed on a card."""
    if target.high is None:
        return f"≥ {fmt(target.low, units)}"
    if target.low is None:
        return f"≤ {fmt(target.high, units)}"
    return f"{fmt(target.low, units)} to {fmt(target.high, units)}"


def read_workbook(workbook):
    """({code: display name}, {code: {metric: {drive number: value or text}}}, {metric: units})
    for every thrower in the workbook."""
    wb = load_workbook(workbook, read_only=True, data_only=True)
    header = next(wb["Master Averages"].iter_rows(min_row=1, max_row=1, values_only=True))
    throwers = header[FIRST_THROWER_COL - 1:]
    throwers = throwers[:throwers.index(None)]          # helper columns follow a blank one
    names = {h.rsplit("(", 1)[1].rstrip(")"): h for h in throwers}
    wanted = {m for _, m, _, _ in CARDS} | {MAP_X[1], MAP_Y[1]}
    data, units = {}, {}
    for code in names:
        rows = wb[f"{code} Key Frame Only Metrics"].iter_rows(values_only=True)
        drives = [int(h.rsplit(" ", 1)[1]) if h else None
                  for h in next(rows)[FIRST_DRIVE_COL - 1:]]
        data[code] = {}
        for row in rows:
            metric = row[NAME_COL - 1]
            if metric in wanted and metric not in data[code]:
                units[metric] = row[UNITS_COL - 1]
                data[code][metric] = {d: v for d, v in zip(drives, row[FIRST_DRIVE_COL - 1:],
                                                           strict=False) if d and v is not None}
    wb.close()
    return names, data, units


def draw_card(ax, x, y, w, h, title, value, units, target, note):
    """One metric card with its top-left corner at (x, y), in inches."""
    if isinstance(value, (int, float)):
        state, off = status(value, target, units), miss(value, target, units)
        number = fmt(value, units)
        word = "above" if off > 0 else "below"
        verdict = {"good": "On target", "warn": f"Slightly {word} target",
                   "alert": f"Well {word} target"}[state]
        icon = {"good": "✓", "warn": "↑" if off > 0 else "↓", "alert": "⚠"}[state]
    else:
        state, number, icon = "none", "N/A", "–"
        verdict = value or "No value for this drive"
    border, fill, icon_fill, title_color, number_color = STYLE[state]
    ax.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=0.14",
                                lw=1.8, ec=border, fc=fill))
    cx = x + w / 2
    ax.add_patch(Circle((cx, y - 0.34), 0.2, color=icon_fill, lw=0))
    ax.text(cx, y - 0.345, icon, ha="center", va="center", fontsize=13, color=number_color,
            fontweight="bold")
    ax.text(cx, y - 0.72, title.upper(), ha="center", va="center", fontsize=10.5,
            fontweight="bold", color=title_color)
    ax.text(cx, y - 1.1, number, ha="center", va="center", fontsize=34, fontweight="bold",
            color=number_color)
    ax.text(cx, y - 1.47, verdict, ha="center", va="center", fontsize=9.5, color=INK)
    ax.text(cx, y - 1.68, f"Optimal Target: {target_text(target, units)}", ha="center",
            va="center", fontsize=8.5, color=MUTED)
    ax.text(cx, y - 1.89, note, ha="center", va="center", fontsize=7.5, color=MUTED,
            style="italic")


def drive_list(numbers):
    """"Drives 1–5" for a run of numbers, else "Drives 1, 3, 4"."""
    numbers = sorted(numbers)
    if len(numbers) == 1:
        return f"Drive {numbers[0]}"
    if numbers == list(range(numbers[0], numbers[-1] + 1)):
        return f"Drives {numbers[0]}–{numbers[-1]}"
    return "Drives " + ", ".join(map(str, numbers))


def on_map(x):
    """PP Timing placed within 180 deg of its ideal (it wraps at +-180)."""
    return MAP_X[2] + wrap(x - MAP_X[2]) if MAP_X[1] in CIRCULAR else x


def draw_map(fig, page, box, values, units, drive, others):
    """The power pocket card: the drive on PP Timing (x) against PP Elbow Flexion (y), with
    the target zones around the ideal and the other drives as numbered open circles.
    values = (x, y), either may be text when missing; others = [(drive, x, y)], all numeric.
    box = (x, y top, w, h) in inches."""
    x0, top, w, h = box
    page.add_patch(FancyBboxPatch((x0, top - h), w, h, lw=1.8, ec="#E2E8F0", fc="white",
                                  boxstyle="round,pad=0,rounding_size=0.14"))
    page.text(x0 + 0.3, top - 0.32, "POWER POCKET", fontsize=10.5, fontweight="bold",
              color="#334155", va="center")
    (_, _, ix), (_, _, iy) = MAP_X, MAP_Y
    x, y = values
    if isinstance(x, (int, float)):
        x = on_map(x)
    present = all(isinstance(v, (int, float)) for v in (x, y))
    point = (x, y)

    # one line under the card title with both values against their ideal
    for k, ((label, metric, ideal), v) in enumerate(((MAP_Y, y), (MAP_X, x))):
        if isinstance(v, (int, float)):
            target = Target(ideal - GREEN_HALF, ideal + GREEN_HALF, YELLOW_HALF - GREEN_HALF)
            color = STYLE[status(v, target, units[metric])][4]
            text = (f"{label} {fmt(v, units[metric])}  (Optimal Target: "
                    f"{fmt(ideal, units[metric])})")
        else:
            color, text = MUTED, f"{label}: no value for this drive"
        page.text(x0 + 0.3 + k * w / 2, top - 0.6, text, fontsize=8.5, color=color,
                  va="center", fontweight="bold")

    fig_w, fig_h = fig.get_size_inches()
    ax = fig.add_axes([(x0 + 0.85) / fig_w, (top - h + 0.95) / fig_h, (w - 1.2) / fig_w,
                       (h - 1.8) / fig_h])
    for half, color in ((YELLOW_HALF, YELLOW_ZONE), (GREEN_HALF, GREEN_ZONE)):
        ax.add_patch(Rectangle((ix - half, iy - half), 2 * half, 2 * half, color=color, lw=0,
                               zorder=0))
    # axes centered on the ideal, wide enough for the yellow zone and every drive shown
    span_x = span_y = 2.0 * YELLOW_HALF
    for number, ox, oy in others:
        ox = on_map(ox)
        ax.scatter([ox], [oy], s=55, facecolor="white", edgecolor=OTHER_COLOR, lw=1.5,
                   zorder=4)
        ax.annotate(str(number), (ox, oy), xytext=(6, -9), textcoords="offset points",
                    fontsize=7.5, color=OTHER_COLOR, zorder=4)
        span_x = max(span_x, 1.15 * abs(ox - ix) + 5)
        span_y = max(span_y, 1.15 * abs(oy - iy) + 5)
    if present:
        ax.scatter([point[0]], [point[1]], s=150, color=INK, edgecolor="white", lw=2,
                   zorder=5)
        ax.annotate(f"Drive {drive}", point, xytext=(10, 8), textcoords="offset points",
                    fontsize=9, fontweight="bold", color=INK, zorder=6,
                    bbox={"fc": "white", "ec": "none", "alpha": 0.85, "pad": 1.5})
        span_x = max(span_x, 1.15 * abs(point[0] - ix) + 5)
        span_y = max(span_y, 1.15 * abs(point[1] - iy) + 5)
    ax.set_xlim(ix - span_x, ix + span_x)
    ax.set_ylim(iy - span_y, iy + span_y)
    ax.axvline(ix, color="#475569", ls="--", lw=1, zorder=1)
    ax.axhline(iy, color="#475569", ls="--", lw=1, zorder=1)
    for (i, j), text in QUADRANTS.items():
        ax.text(0.02 + 0.96 * i, 0.03 + 0.94 * j, text.upper(), transform=ax.transAxes,
                ha="right" if i else "left", va="top" if j else "bottom", fontsize=7.5,
                fontweight="bold", color="#94A3B8", zorder=4)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(FAINT)
    ax.tick_params(colors=MUTED, labelsize=8, length=3)
    ax.set_xlabel(f"{MAP_X[0]} (°)\n{X_ENDS[0]}" + " " * 40 + X_ENDS[1], fontsize=9,
                  color=INK, labelpad=4)
    ax.set_ylabel(f"{MAP_Y[0]} (°)  ·  larger = more bent", fontsize=9, color=INK)
    if not present:
        ax.text(0.5, 0.5, "No power pocket values for this drive", transform=ax.transAxes,
                ha="center", va="center", fontsize=10, color=MUTED)

    handles = [plt.Line2D([], [], ls="", marker="o", ms=9, mfc=INK, mec="white",
                          label=f"Drive {drive}")]
    if others:
        handles.append(plt.Line2D([], [], ls="", marker="o", ms=6.5, mfc="white",
                                  mec=OTHER_COLOR, mew=1.5,
                                  label=drive_list([d for d, _, _ in others])))
    handles += [Patch(color=GREEN_ZONE, label=f"Within ±{GREEN_HALF}° of the optimal target "
                                             "on both"),
               Patch(color=YELLOW_ZONE, label=f"Within ±{YELLOW_HALF}° on both")]
    fig.legend(handles=handles, loc="center", ncol=len(handles), frameon=False, fontsize=7.5,
               labelcolor=MUTED, handletextpad=0.4, columnspacing=1.6,
               bbox_to_anchor=((x0 + w / 2) / fig_w, (top - h + 0.22) / fig_h))


def other_drives(data, code, drive, chosen=None):
    """[(drive, PP Timing, PP Elbow Flexion)] for the chosen drives of the session, or by
    default the PREVIOUS_DRIVES usable drives before this one; drives without both power
    pocket values are left out."""
    xs, ys = data[code][MAP_X[1]], data[code][MAP_Y[1]]
    usable = [d for d in sorted(xs) if d != drive and all(
        isinstance(v, (int, float)) for v in (xs[d], ys.get(d)))]
    picked = [d for d in usable if d in chosen] if chosen else \
        [d for d in usable if d < drive][-PREVIOUS_DRIVES:]
    return [(d, xs[d], ys[d]) for d in picked]


SECOND_SESSIONS = {"T12"}   # T12 is the second session of T9's participant


def session_number(code):
    """2 for a thrower code that is a participant's second session (T12), else 1."""
    return 2 if code in SECOND_SESSIONS else 1


def report(workbook, code, drive, out, title=None, session=None, others=None):
    names, data, units = read_workbook(workbook)
    if code not in names:
        raise SystemExit(f"No thrower {code!r}; choose from {', '.join(names)}.")
    first = data[code][CARDS[0][1]]
    if drive not in first or first[drive] == "BAD TRIAL":
        raise SystemExit(f"{code} Drive {drive} is not a usable drive in the workbook.")

    plt.rcParams.update({"font.family": FONT, "font.size": 9})
    fig = plt.figure(figsize=(8.5, 11), facecolor=PAGE)
    page = fig.add_axes([0, 0, 1, 1])
    page.set_xlim(0, 8.5)
    page.set_ylim(0, 11)
    page.axis("off")

    if title is None:
        title = f"Session {session or session_number(code)} - Drive {drive}"
    page.text(0.5, 10.4, title, fontsize=22, fontweight="bold", color=INK, va="center")

    w, h, gap = 3.65, 2.05, 0.2
    for k, (card, metric, target, note) in enumerate(CARDS):
        draw_card(page, 0.5 + (k % 2) * (w + gap), 9.85 - (k // 2) * (h + gap), w, h, card,
                  data[code][metric].get(drive), units[metric], target, note)

    draw_map(fig, page, (0.5, 5.3, 7.5, 4.55),
             [data[code][m].get(drive) for m in (MAP_X[1], MAP_Y[1])], units, drive,
             other_drives(data, code, drive, others))

    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=200, facecolor=PAGE)
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("workbook", type=Path)
    ap.add_argument("--thrower", default="T9", help="thrower code, e.g. T9, T3")
    ap.add_argument("--drive", type=int, default=6)
    ap.add_argument("--out", type=Path, help="output name without extension "
                                             "(default: <CODE>_Drive<N>_Report)")
    ap.add_argument("--title", help='page title (default: "Session N - Drive D")')
    ap.add_argument("--session", type=int, help="session number in the default title "
                                                "(default: from the thrower code)")
    ap.add_argument("--others", nargs="+", type=int, metavar="DRIVE",
                    help=f"other drives to show on the map (default: the {PREVIOUS_DRIVES} "
                         "usable drives before this one)")
    args = ap.parse_args()
    out = args.out or Path(f"{args.thrower}_Drive{args.drive}_Report")
    report(args.workbook, args.thrower, args.drive, out, args.title, args.session,
           args.others)
    print(f"{args.thrower} Drive {args.drive} report -> {out}.pdf, {out}.png")


if __name__ == "__main__":
    main()

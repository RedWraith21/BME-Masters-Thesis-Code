"""Diagram of the Elbow-Shoulder Line to Shoulder Line Top-Down Angle (-180 to +180 scale):
0 = elbow straight in front, - = toward the trail (non-throwing) shoulder, + = away from it,
+-180 = straight behind. Drawing uses the 0-360 angle measured from the line toward the trail
shoulder (= pipeline value + 90), which is what to_math() expects.

Top row: the definition, drawn on a schematic thrower seen from above.
Bottom row: real markers from one drive at reach back, power pocket and release, drawn in
the same body-fixed view, with the angle recomputed from the drawing and checked against
the pipeline's value.

Usage: python3 -I topdown_diagram.py OUT_BASENAME   (writes OUT_BASENAME.png and .svg)
"""
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Arc, Circle, Ellipse, FancyArrowPatch  # noqa: E402

sys.path.insert(0, "/path/to/project/work")
import throw_events as te  # noqa: E402
import throw_metrics as tm  # noqa: E402

INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#8a8984", "#d9d8d4"
BODY, ARM, ARC, TARGET = "#e9e8e4", "#2a78d6", "#eb6834", "#1baf7a"
TD = "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)"
SV = "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)"
DRIVE = ("T9", "T9", 1)          # folder, code, drive used for the real-data panels


def to_math(theta):
    """Top-Down value -> drawing angle (deg, CCW from +x) in the body view used here:
    throwing shoulder to the right (+x), chest facing up (+y). 0 points at the other
    shoulder (-x) and the value grows through the front (+y), i.e. clockwise on the page."""
    return 180.0 - theta


def signed(theta):
    """0-360 pipeline value -> proposed signed value (-180, 180]."""
    return (theta - 90.0 + 180.0) % 360.0 - 180.0


def ray(ax, origin, theta, length, **kw):
    a = np.radians(to_math(theta))
    end = origin + length * np.array([np.cos(a), np.sin(a)])
    ax.plot(*zip(origin, end, strict=True), **kw)
    return end


def angle_arc(ax, origin, theta, radius, label, color=ARC, at=None):
    """Arc from straight in front (0 on the proposed scale) to the arm at `theta` (0-360)."""
    a, front = to_math(theta), to_math(90.0)
    lo, hi = (a, front) if a < front else (front, a)             # matplotlib draws CCW
    ax.add_patch(Arc(origin, 2 * radius, 2 * radius, theta1=lo, theta2=hi, color=color, lw=2))
    mid = np.radians((lo + hi) / 2)
    pos = at if at is not None else origin + (radius + 0.06) * np.array([np.cos(mid), np.sin(mid)])
    ax.text(*pos, label, color=INK, fontsize=10, fontweight="bold", ha="center", va="center")


def schematic(ax):
    ax.set_title("Definition (thrower seen from above, right-handed)", fontsize=12,
                 color=INK, loc="left")
    sh_r, sh_l = np.array([0.20, 0.0]), np.array([-0.20, 0.0])
    ax.add_patch(Ellipse((0, -0.02), 0.52, 0.24, color=BODY, zorder=0))
    ax.add_patch(Circle((0, 0.035), 0.07, facecolor="white", edgecolor=MUTED, zorder=1))
    ax.plot(*zip(sh_l, sh_r, strict=True), color=INK2, lw=2, zorder=2)
    for p, name in ((sh_l, "Trail\nshoulder"), (sh_r, "Throwing\nshoulder")):
        ax.add_patch(Circle(p, 0.018, color=INK, zorder=3))
        ax.text(p[0], p[1] - 0.075, name, ha="center", va="top", fontsize=9, color=INK2)
    ax.plot(0, -0.06, "s", color=MUTED, ms=6, zorder=2)
    ax.text(0, -0.09, "C7\n(back of neck)", fontsize=8.5, color=MUTED, va="top",
            ha="center")
    ax.add_patch(FancyArrowPatch((-0.12, 0.13), (-0.12, 0.27), arrowstyle="-|>",
                                 mutation_scale=14, color=INK2, lw=1.5))
    ax.text(-0.14, 0.22, "Chest faces this way\n(front of the body)", fontsize=9, color=INK2,
            va="center", ha="right")

    # Reference directions from the throwing shoulder.
    for theta, length, text, off, ha in (
            (0, 0.62, "−90°\ntoward the\ntrail shoulder", (-0.01, 0), "right"),
            (90, 0.36, "0°\nstraight in front", (0, 0.045), "center"),
            (180, 0.36, "+90°\nin line with the shoulders\n(away from the trail shoulder)",
             (0.01, 0), "left"),
            (270, 0.22, "±180°\nstraight behind\n(scale wraps here)", (0, -0.06), "center")):
        end = ray(ax, sh_r, theta, length, color=GRID, lw=1.2, ls="--", zorder=1)
        ax.text(end[0] + off[0], end[1] + off[1], text, fontsize=8.5, color=MUTED,
                ha=ha, va="center")

    theta = 125.0                                  # example: elbow away from the trail shoulder
    elbow = ray(ax, sh_r, theta, 0.30, color=ARM, lw=4, solid_capstyle="round", zorder=4)
    ax.add_patch(Circle(elbow, 0.018, color=ARM, zorder=5))
    ax.text(elbow[0] + 0.03, elbow[1] + 0.02, "Elbow", fontsize=9, color=ARM)
    ax.text(sh_r[0] + 0.15, sh_r[1] + 0.08, "Upper arm", fontsize=9, color=ARM, ha="left")
    angle_arc(ax, sh_r, theta, 0.12, f"+{signed(theta):.0f}°")
    neg = 50.0                                     # example: elbow toward the trail shoulder
    elbow2 = ray(ax, sh_r, neg, 0.24, color=ARM, lw=3, alpha=0.35, solid_capstyle="round",
                 zorder=4)
    ax.add_patch(Circle(elbow2, 0.014, color=ARM, alpha=0.35, zorder=5))
    angle_arc(ax, sh_r, neg, 0.17, f"{signed(neg):.0f}°".replace("-", "−"))
    ax.text(-0.75, -0.40,
            "Measured at the throwing shoulder, in the horizontal plane, from straight in front of "
            "the chest (0°) to the upper arm:\n− = elbow swung toward the trail shoulder (across "
            "the chest), + = elbow swung away from it (out toward in line\nwith the shoulders and "
            "beyond). Faint arm = a −40° example. When the upper arm hangs steeply down, its\n"
            "direction from above is poorly defined (see the Side View angle).",
            fontsize=9, color=INK2, va="top")
    ax.set_xlim(-0.78, 0.78)
    ax.set_ylim(-0.55, 0.42)


def to2d(v, x, y):
    """A 3D vector in the body view: x = toward the throwing shoulder, y = toward the chest."""
    return np.array([v @ x, v @ y])


def real_panels(axes):
    folder, code, d = DRIVE
    p = f"/path/to/project/data/{folder}/{code}_Drive{d}.trc"
    per, _, qa = tm.analyze(p, mot=p[:-4] + ".mot")
    t, fs, M = te.load_trc(p)
    L = tm.landmarks(M, fs)
    s, e = qa["drive line frames"]
    drive = tm.drive_line(L["pelvis"], s, e)
    checks = []
    for ax, key, title in zip(axes, ("reach back", "power pocket", "release"),
                              ("Reach back", "Power pocket", "Release"), strict=True):
        f = per[key]["frame"]
        flat = np.array([1.0, 0.0, 1.0])
        x = (L["shoulder"][f] - L["other shoulder"][f]) * flat
        x /= np.linalg.norm(x)
        mid = (L["shoulder"][f] + L["other shoulder"][f]) / 2
        y = (mid - L["C7"][f]) * flat                                  # front, from anatomy
        y -= (y @ x) * x
        y /= np.linalg.norm(y)
        o = L["shoulder"][f]
        sh_r, sh_l = to2d(L["shoulder"][f] - o, x, y), to2d(L["other shoulder"][f] - o, x, y)
        el, wr, c7 = (to2d(L[k][f] - o, x, y) for k in ("elbow", "wrist", "C7"))
        drawn = (180.0 - np.degrees(np.arctan2(el[1], el[0]))) % 360   # angle as drawn
        value, side = (per[key][TD] + 90.0) % 360.0, per[key][SV]    # back to drawing angle
        checks.append((title, drawn, per[key][TD]))

        ax.plot(*zip(sh_l, sh_r, strict=True), color=INK2, lw=2)
        for q in (sh_l, sh_r):
            ax.add_patch(Circle(q, 0.015, color=INK, zorder=3))
        ax.plot(*c7, "s", color=MUTED, ms=5)
        ray(ax, sh_r, 90, 0.30, color=GRID, lw=1.2, ls="--")       # 0 = straight in front
        ax.plot(*zip(el, wr, strict=True), color=ARM, lw=2, alpha=0.45, solid_capstyle="round")
        ax.plot(*zip(sh_r, el, strict=True), color=ARM, lw=4, solid_capstyle="round", zorder=4)
        ax.add_patch(Circle(el, 0.015, color=ARM, zorder=5))
        flip = -1 if signed(value) > 0 else 1        # put the label on the other side of 0
        angle_arc(ax, sh_r, value, 0.10, f"{signed(value):+.0f}°".replace("-", "−"),
                  at=sh_r + np.array([0.11 * flip, 0.17]))
        tgt = to2d(drive, x, y)
        tgt = tgt / np.linalg.norm(tgt)
        c = np.array([-0.45, -0.30])
        ax.add_patch(FancyArrowPatch(c - 0.08 * tgt, c + 0.08 * tgt, arrowstyle="-|>",
                                     mutation_scale=12, color=TARGET, lw=1.8))
        ax.text(c[0], c[1] - 0.13, "drive line\n(toward target)", fontsize=8, color=TARGET,
                ha="center", va="top")
        ax.set_title(f"{title}: {signed(value):+.1f}°".replace("-", "−"), fontsize=11,
                     color=INK, loc="left")
        ax.text(0.98, 0.02, f"upper arm {abs(side):.0f}° {'below' if side < 0 else 'above'}"
                f" horizontal", transform=ax.transAxes, fontsize=8.5, color=MUTED,
                ha="right", va="bottom")
        ax.set_xlim(-0.65, 0.65)
        ax.set_ylim(-0.62, 0.55)
    return checks


def main(out):
    fig = plt.figure(figsize=(12, 10.5), facecolor="white")
    gs = fig.add_gridspec(2, 3, height_ratios=[1.35, 1], hspace=0.18, wspace=0.08)
    ax0 = fig.add_subplot(gs[0, :])
    axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
    schematic(ax0)
    checks = real_panels(axes)
    for ax in [ax0] + axes:
        ax.set_aspect("equal")
        ax.axis("off")
    fig.text(0.125, 0.455, f"Real markers: {DRIVE[1]} Drive {DRIVE[2]} at the pipeline's key "
             "frames (same view: throwing shoulder right, chest up)", fontsize=11, color=INK)
    fig.text(0.125, 0.437, "Blue = upper arm, faint blue = forearm, grey square = C7, green "
             "arrow = drive line toward the target", fontsize=9, color=INK2)
    fig.savefig(out + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(out + ".svg", bbox_inches="tight")
    for title, drawn, value in checks:
        print(f"{title}: angle as drawn {signed(drawn):+.2f}, pipeline {value:+.2f}")


if __name__ == "__main__":
    main(sys.argv[1])

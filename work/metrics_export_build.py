"""Build the metrics workbook (master averages, key frame metrics and raw data per thrower).

Usage: python3 -I metrics_export_build.py ALL_TRIALS_PICKLE OUT_XLSX
"""
import math
import pickle
import re
import sys

import numpy as np
from scipy import stats
from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.formatting.rule import FormulaRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.formula import ArrayFormula

FONT = Font(name="Times New Roman", size=12)
BOLD = Font(name="Times New Roman", size=12, bold=True)
THIN, MEDIUM = Side(style="thin"), Side(style="medium")
WRAP = Alignment(vertical="center", wrap_text=True)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
PLAIN = Alignment(vertical="center")
OUTLIER_FILL = PatternFill(start_color="FFFF99", end_color="FFFF99", fill_type="solid")

NO_PLANT, STANDSTILL = "No Valid Plant", "NA - Standstill Drive"
TOP_DOWN = "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)"

# (phase, metric of interest, units, key frame in the pipeline, pipeline metric name)
# Phase and metric names are the "Metrics of Interest" sheet's own.
METRICS = [
    ("Reach back", "X-factor (Trunk–Pelvis Separation)", "deg", "reach back", "X-Factor (deg)"),
    ("Reach back", "RB Elbow Flexion", "deg", "reach back", "Elbow Flexion (deg)"),
    ("Reach back", "RB Elbow-Shoulder Line to Shoulder Line Side View Angle", "deg", "reach back",
     "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)"),
    ("Reach back", "RB Elbow-Shoulder Line to Shoulder Line Top-Down Angle", "deg", "reach back",
     TOP_DOWN),
    ("Reach back", "RB Forearm Vertical Angle", "deg", "reach back",
     "Forearm Vertical Angle (deg)"),
    ("Reach back", "RB Shoulder Line to Drive Line Angle", "deg", "reach back",
     "Shoulder Line to Drive Line Angle (deg)"),
    ("Reach back", "RB Wrist Height", "m", "reach back", "Wrist Height (m)"),
    ("Reach back", "RB Spine Tilt from Vertical Along the Drive Line", "deg", "reach back",
     "Spine Tilt from Vertical Along the Drive Line (deg)"),
    ("Plant Step", "Plant Foot Full Brace", "s", "plant", "time (s)"),
    ("Plant Step", "Plant Foot Stride Length", "m", "plant step", "Plant Foot Stride Length (m)"),
    ("Plant Step", "Plant Foot Offset From Trail Foot Perpendicular to the Drive Line", "m",
     "plant step", "Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)"),
    ("Plant Step", "Plant Foot to Drive Line Angle", "deg", "plant",
     "Plant Foot to Drive Line Angle (deg)"),
    ("Plant Step", "Plant to Pull Timing", "ms", "plant step", "Plant to Pull Timing (ms)"),
    ("Plant Step", "Plant Foot Offset from Pelvis Center Along the Drive Line", "m", "plant",
     "Plant Foot Offset from Pelvis Center Along the Drive Line (m)"),
    ("Plant Step", "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line", "m",
     "plant", "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)"),
    ("Power Pocket", "PP Elbow Flexion", "deg", "power pocket", "Elbow Flexion (deg)"),
    ("Power Pocket", "PP Elbow-Shoulder Line to Shoulder Line Side View Angle", "deg",
     "power pocket", "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)"),
    ("Power Pocket", "PP Elbow-Shoulder Line to Shoulder Line Top-Down Angle", "deg",
     "power pocket", TOP_DOWN),
    ("Power Pocket", "PP Forearm Vertical Angle", "deg", "power pocket",
     "Forearm Vertical Angle (deg)"),
    ("Power Pocket", "PP Spine Tilt from Vertical Along the Drive Line", "deg", "power pocket",
     "Spine Tilt from Vertical Along the Drive Line (deg)"),
    ("Power Pocket", "PP Wrist to Pelvis Center Offset Perpendicular to the Drive Line", "m",
     "power pocket", "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)"),
    ("Power Pocket", "PP Wrist Height", "m", "power pocket", "Wrist Height (m)"),
    ("Release", "Release elbow flexion", "deg", "release", "Elbow Flexion (deg)"),
    ("Release", "Release Elbow-Shoulder Line to Shoulder Line Side View Angle", "deg", "release",
     "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)"),
    ("Release", "Release Elbow-Shoulder Line to Shoulder Line Top-Down Angle", "deg", "release",
     TOP_DOWN),
    ("Release", "Release Forearm Vertical Angle", "deg", "release", "Forearm Vertical Angle (deg)"),
    ("Release", "Release wrist height", "m", "release", "Wrist Height (m)"),
]
FORMATS = {"deg": "0.0", "m": "0.000", "ms": "0", "s": "0.00"}
FIRST_ROW = 2                                   # first metric row on master / key frame sheets
LAST_ROW = FIRST_ROW + len(METRICS) - 1
SIGN_COL = 4                                    # Sign Convention (D): master, key frame sheets
# Master: group statistics in E-G (across throwers), then one column per thrower from H.
GROUP_AVG_COL, GROUP_SD_COL, GROUP_RANGE_COL = 5, 6, 7
FIRST_COL = 8                                   # first thrower column (H): master
# Key frame sheets: statistics columns E-M, then one column per trial from N.
STATS = ["Count", "Avg", "Avg W/O Outliers", "Std Dev", "Std Error", "95% CI", "Med", "IQR",
         "Range"]                                 # key frame sheet headers (short, narrow columns)

# Sheet layout (author's column widths and merges)
LABEL_WIDTHS = {"A": 8.71, "B": 16.57, "C": 8.0, "D": 35.86}   # Phase, Metric, Units, Sign
RAW_WIDTHS = {"A": 14.43, "B": 10.86, "C": 18.0, "D": 13.0}
DATA_WIDTH = 9.43                                 # number columns
TEXT_WIDTH = 13.5                                 # short text: "33.7 ± 4.5", "0.4 to 0.8"
NOTE_CHARS_PER_LINE = 78                          # Times New Roman 12 across merged A:D
NOTE_LINE_HEIGHT = 15.75
(COUNT_COL, AVG_COL, AVG_TRIM_COL, SD_COL, SE_COL, CI_COL, MED_COL, IQR_COL,
 RANGE_COL) = range(5, 14)
TRIAL_COL = 14
SEQ_ROW = LAST_ROW + 2                          # key frame sheets: "Throw in Proper Sequence?"
NEAR_ROW = SEQ_ROW + 1                          # key frame sheets: power pocket - plant (frames)
# Key frame sheets: time of each key frame from release, rows after NEAR_ROW, read from the
# thrower's Raw Data sheet (whose rows 2-5 hold the same times).
TIME_ROWS = [("Reach Back", 2), ("Pull Onset", 3), ("Plant Foot Full Brace", 4),
             ("Power Pocket", 5)]
TIME_ROW = {label: NEAR_ROW + 1 + k for k, (label, _) in enumerate(TIME_ROWS)}
KF_NOTES_ROW = NEAR_ROW + len(TIME_ROWS) + 2
# Raw data sheets: Metric, Units, Sign Convention, Time from Release, then trials from E.
RAW_SIGN_COL, RAW_TIME_COL, RAW_FIRST_COL = 3, 4, 5
EVENT = "N/A (event time)"

# Sign convention per pipeline metric (and per raw-data source). Directions follow
# METRIC DEFINITIONS in throw_metrics.py. "In front of the thrower" = the side of the drive
# line the thrower's chest faces (left of the line looking toward the target, for a
# right-handed backhand); "behind" = the side the back faces.
FRONT = "in front of the thrower"
# Per-frame metrics measured against the drive line (NA for standstill drives).
DRIVE_LINE_ONLY = {"Shoulder Line to Drive Line Angle (deg)",
                   "Spine Tilt from Vertical Along the Drive Line (deg)",
                   "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)"}
SIGNS = {
    "X-Factor (deg)": "+ = shoulders turned further than the hips (more coil); "
                      "- = hips turned further than the shoulders",
    "Elbow Flexion (deg)": "0 = straight arm; larger = more bent (never below 0)",
    "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)":
        "0 = elbow level with the shoulder; + = elbow above it, - = elbow below it",
    TOP_DOWN: "0 = elbow straight in front of the chest; - = swung toward the trail "
              "shoulder (-90 = pointing at it); + = swung away from it (+90 = in line with "
              "the shoulders, above +90 = behind); wraps at +-180 (straight behind)",
    "Forearm Vertical Angle (deg)": "0 = forearm level; + = wrist above the elbow, "
                                    "- = wrist below the elbow",
    "Shoulder Line to Drive Line Angle (deg)":
        "0 = throwing shoulder points at the target; larger = shoulders turned further "
        "away (back toward the target); 90 = shoulders perpendicular to the drive line; "
        "- = turned the other way from 0 (chest turning toward the target)",
    "Wrist Height (m)": "Height above the floor; always +, larger = higher",
    "Spine Tilt from Vertical Along the Drive Line (deg)":
        "0 = upright; + = leaning toward the target, - = leaning away from it",
    "time (s)": "Time in the recording (s); no sign",
    "Plant Foot Stride Length (m)": "+ = plant heel ahead of the trail heel along the drive "
                                    "line (toward the target), - = behind it along the drive "
                                    "line",
    "Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)":
        f"+ = plant heel {FRONT} relative to the trail heel, - = behind",
    "Plant Foot to Drive Line Angle (deg)":
        f"0 = foot straight ahead of the pelvis toward the target; + = foot {FRONT}, "
        "- = foot behind the thrower"
        "; measured at the skeleton's heel marker, which sits on the back side of a foot "
        "turned across the drive line, so negative values are typical: compare throwers with "
        "each other, not with 0",
    "Plant to Pull Timing (ms)": "+ = the pull starts after full load on the plant foot; "
                                 "- = the pull starts before it",
    "Plant Foot Offset from Pelvis Center Along the Drive Line (m)":
        "+ = plant heel ahead of the pelvis along the drive line (toward the target), - = "
        "behind it along the drive line",
    "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)":
        f"+ = plant heel {FRONT}, - = behind the thrower (relative to the pelvis)"
        "; measured at the heel marker, which sits on the back side of a foot turned "
        "across the drive line, so negative values are typical: compare throwers with each "
        "other, not with 0",
    "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)":
        f"+ = wrist {FRONT}, - = behind the thrower (relative to the pelvis)",
}
SIGNS["feet along"] = SIGNS["Plant Foot Stride Length (m)"]
SIGNS["feet perp"] = SIGNS["Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)"]
ANGLE_SOURCE_NOTE = (
    "Every angle comes from the OpenCap inverse-kinematics skeleton, the model shown in the "
    "OpenCap viewer: each trial's joint angles (.mot) posed on the thrower's scaled model "
    "(.osim). Shoulder, elbow and wrist are the model's joint centers; the pelvis points "
    "(ASIS, PSIS), C7 and the heel are the model's markers, fixed to its bones; Elbow Flexion "
    "is the model's elbow joint angle. Distances, heights, timings, the drive line and the key "
    "frames come from the markers. Measured on the markers instead, the power pocket Top-Down "
    "Angle runs a median 25 deg higher (10-90% of drives: +6 to +46 deg), the Side View Angle "
    "7 deg lower, the reach back X-Factor 5 deg lower (10-90%: -13 to +5 deg) and the reach "
    "back Shoulder Line to Drive Line Angle 3 deg lower; the Forearm Vertical, Spine Tilt and "
    "Plant Foot to Drive Line Angles agree within about 2 deg (medians). The marker shoulder is "
    "the acromion marker, which sits on top of the shoulder and moves with the shoulder blade, "
    "while the model's torso is rigid. Ranks between drives largely agree (correlation 0.84 to "
    "1.00 by angle and key frame).")
SIGN_NOTE = ("Sign Convention terms. Drive line: the horizontal direction the pelvis center "
             "travels from 0.5 s before the reach back to the plant (to the power pocket when "
             "there is no valid plant); it is not defined for standstill drives. Drive line "
             "metrics are measured against it: Shoulder Line to Drive Line Angle, Spine Tilt "
             "from Vertical Along the Drive Line, Wrist to Pelvis Center Offset Perpendicular "
             "to the Drive Line, and the plant foot offsets and angle. \"Ahead of / behind ... "
             "along the drive line\" = toward / away from the target along that line. \"In "
             "front of / behind the thrower\" = the side of the drive line the chest faces "
             "(left of the line looking toward the target, for a right-handed backhand) / the "
             "side the back faces. \"In front of the chest / behind\" (Top-Down Angle) is "
             "relative to the body, not to the drive line. Signs follow the METRIC "
             "DEFINITIONS in throw_metrics.py.")

# Raw data: (metric of interest without its key frame prefix, units, source, needs)
#   source: a pipeline per-frame series name, or "feet along"/"feet perp"
#   needs:  "" (always), "line" (a drive line), "plant" (a drive line and a valid plant)
RAW = [
    ("X-factor (Trunk–Pelvis Separation)", "deg", "X-Factor (deg)", ""),
    ("Elbow Flexion", "deg", "Elbow Flexion (deg)", ""),
    ("Elbow-Shoulder Line to Shoulder Line Side View Angle", "deg",
     "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)", ""),
    ("Elbow-Shoulder Line to Shoulder Line Top-Down Angle", "deg", TOP_DOWN, ""),
    ("Forearm Vertical Angle", "deg", "Forearm Vertical Angle (deg)", ""),
    ("Shoulder Line to Drive Line Angle", "deg", "Shoulder Line to Drive Line Angle (deg)",
     "line"),
    ("Wrist Height", "m", "Wrist Height (m)", ""),
    ("Spine Tilt from Vertical Along the Drive Line", "deg",
     "Spine Tilt from Vertical Along the Drive Line (deg)", "line"),
    ("Plant Foot Stride Length", "m", "feet along", "plant"),
    ("Plant Foot Offset From Trail Foot Perpendicular to the Drive Line", "m", "feet perp",
     "plant"),
    ("Plant Foot to Drive Line Angle", "deg", "Plant Foot to Drive Line Angle (deg)", "plant"),
    ("Plant Foot Offset from Pelvis Center Along the Drive Line", "m",
     "Plant Foot Offset from Pelvis Center Along the Drive Line (m)", "plant"),
    ("Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line", "m",
     "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)", "plant"),
    ("Wrist to Pelvis Center Offset Perpendicular to the Drive Line", "m",
     "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)", "line"),
]


def style(cell, font=FONT, align=CENTER, top=THIN, bottom=THIN, fmt=None):
    cell.font, cell.alignment = font, align
    cell.border = Border(left=THIN, right=THIN, top=top, bottom=bottom)
    if fmt:
        cell.number_format = fmt


def header(ws, labels):
    for c, text in enumerate(labels, 1):
        style(ws.cell(1, c, text), font=BOLD, align=WRAP, bottom=MEDIUM)


def label_columns(ws, first_row=FIRST_ROW):
    """Phase (merged per phase), Metric of Interest, Units and Sign Convention, as on the
    source sheet, for a table whose first metric row is `first_row`."""
    start = {}
    for i, (phase, metric, units, _, _) in enumerate(METRICS):
        row = first_row + i
        first = phase not in start
        start.setdefault(phase, row)
        top = MEDIUM if first else THIN
        style(ws.cell(row, 1, phase if first else None), align=WRAP, top=top)
        style(ws.cell(row, 2, metric), align=WRAP, top=top)
        style(ws.cell(row, 3, units), top=top)
        style(ws.cell(row, SIGN_COL, SIGNS[METRICS[i][4]]), align=WRAP, top=top)
    rows = sorted(start.values()) + [first_row + len(METRICS)]
    for a, b in zip(rows, rows[1:], strict=False):
        ws.merge_cells(start_row=a, start_column=1, end_row=b - 1, end_column=1)
    for letter, width in LABEL_WIDTHS.items():
        ws.column_dimensions[letter].width = width
    if first_row == FIRST_ROW:
        ws.freeze_panes = ws.cell(FIRST_ROW, SIGN_COL + 1)


def phase_top(i):
    return MEDIUM if i == 0 or METRICS[i][0] != METRICS[i - 1][0] else THIN


def key_frame_value(trial, key, name):
    """One trial's value for one metric of interest (a number or a status text)."""
    if key == "reach back" and trial["rb_bad"]:
        return "BAD RECORDING"
    value = trial["plant_step"][name] if key == "plant step" else trial["per_frame"][key][name]
    if value is None or value == "No valid plant":
        return NO_PLANT
    return value


def notes(ws, row, lines, col=1, merge_to=SIGN_COL):
    """Notes heading and lines in column `col`. With merge_to, each line is merged across
    to that column and its row is made tall enough for the wrapped text."""
    ws.cell(row, col, "Notes").font = BOLD
    if merge_to:
        ws.merge_cells(start_row=row, start_column=col, end_row=row, end_column=merge_to)
    for i, text in enumerate(lines, 1):
        cell = ws.cell(row + i, col, text)
        cell.font, cell.alignment = FONT, Alignment(vertical="top", wrap_text=True)
        if merge_to:
            ws.merge_cells(start_row=row + i, start_column=col, end_row=row + i,
                           end_column=merge_to)
            # a formula note: its quoted text plus room for the numbers it fills in
            shown = text if not text.startswith("=") else \
                " ".join(re.findall(r'"([^"]*)"', text)) + " " * 12
            ws.row_dimensions[row + i].height = NOTE_LINE_HEIGHT * max(
                1, math.ceil(len(shown) / NOTE_CHARS_PER_LINE))


def wrap_if_text(cell):
    """Wrap a status text (BAD TRIAL, No Valid Plant, ...) so it shows in a narrow column."""
    if isinstance(cell.value, str) and not cell.value.startswith("="):
        cell.alignment = WRAP


def missing_text(trials, key, name):
    """What a statistic of one metric reads when it cannot be calculated: NA - Standstill
    Drive when the metric does not apply to any of the thrower's trials for that reason,
    otherwise N/A."""
    valid = [t for t in trials.values() if not isinstance(t, str)]
    if valid and all(key_frame_value(t, key, name) == STANDSTILL for t in valid):
        return STANDSTILL
    return "N/A"


SEQUENCE = [("reach back", "reach back"), ("plant", "plant"), ("power pocket", "power pocket"),
            ("release", "release")]                 # (per_frame key, wording), proper order


def sequence_text(trial):
    """"Yes" if the trial's key frames come in the order reach back, plant, power pocket,
    release (each on a later frame than the one before), otherwise "No, " and what is out of
    order, e.g. "No, power pocket before plant". A plant foot that lands after release (no
    valid plant) counts as a plant after release."""
    if isinstance(trial, str):
        return trial
    if trial["rb_bad"]:
        return "BAD RECORDING"
    frame = {key: trial["per_frame"][key]["frame"] for key, _ in SEQUENCE}
    if trial["qa"]["drive type"].startswith("standstill"):
        return STANDSTILL
    if frame["plant"] is None:
        frame["plant"] = frame["release"] + 1          # landed after release
    early, same = {}, []
    for i, (a, a_word) in enumerate(SEQUENCE):
        for b, b_word in SEQUENCE[i + 1:]:
            if frame[b] < frame[a]:
                early.setdefault(a_word, []).append(b_word)
            elif frame[b] == frame[a]:
                same.append(f"{a_word} and {b_word} on the same frame")
    problems = [f"{' and '.join(words)} before {later}" for later, words in early.items()]
    return "No, " + "; ".join(problems + same) if problems or same else "Yes"


SIDE_VIEW = "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)"
ELBOW = "Elbow Flexion (deg)"
PLANT_ANGLE = "Plant Foot to Drive Line Angle (deg)"
PLANT_ALONG = "Plant Foot Offset from Pelvis Center Along the Drive Line (m)"
FLAG_FILL = PatternFill(start_color="FFCC99", end_color="FFCC99", fill_type="solid")
# Read-with-caution flags (light orange on the key frame sheets):
# - Top-Down Angle with the upper arm steeper than this below horizontal: the arm's direction
#   seen from above is then the direction of a short horizontal projection (half the arm's
#   length at 60 deg), so 1 cm of elbow movement turns it about 4 deg, rising sharply as
#   the arm nears vertical.
# - Plant Foot to Drive Line Angle with the plant heel this close to the pelvis center along
#   the drive line: the angle is the direction from the pelvis to the heel, which swings
#   widely with millimeter offsets when the heel is nearly level with the pelvis.
# - Reach back this close to the recording start, unless the pull onset cap placed it: the
#   backswing may have begun before the recording did.
STEEP_ARM_DEG = 60
NEAR_HEEL_M = 0.10
EARLY_REACH_BACK_S = 0.10
# - Release elbow flexion more than this above the same drive's power pocket flexion: the
#   power pocket is the most-bent frame of the pull, so the elbow cannot bend further by
#   release; such a value comes from a tracking spike in the inverse-kinematics elbow trace.
ELBOW_MARGIN_DEG = 10
# A flagged value that is also a Tukey outlier is shown darker, so every drive that Average
# Without Outliers leaves out stays visible.
DARK_FLAG_FILL = PatternFill(start_color="FF9966", end_color="FF9966", fill_type="solid")
# Sequence: a power pocket on, or at most this many frames before, the plant frame is within
# the 3-frame agreement used to validate the key frames against manual annotation.
NEAR_TIE_FRAMES = 3
# Summary cells built from fewer drives than this carry a "few drives" comment.
FEW_DRIVES = 8
# Sequence Sensitivity: columns keeping fewer drives than this are greyed; differences beyond
# this many expected-noise units are shaded blue.
MIN_KEPT = 5
NOISE_Z = 2
GREY_FILL = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
BLUE_FILL = PatternFill(start_color="BDD7EE", end_color="BDD7EE", fill_type="solid")
GREEN_FILL = PatternFill(start_color="C6EFCE", end_color="C6EFCE", fill_type="solid")
RED_FILL = PatternFill(start_color="FFC7CE", end_color="FFC7CE", fill_type="solid")
IMPRECISE_FONT = Font(name="Times New Roman", size=12, italic=True, color="808080")


def metric_row(key, name, first_row=FIRST_ROW):
    """Row of the metric of interest measured at key frame `key` with pipeline name `name`."""
    return first_row + next(i for i, m in enumerate(METRICS) if m[3] == key and m[4] == name)


def phase_rows(phase):
    """First and last row of a phase's metrics on the master and key frame sheets."""
    rows = [FIRST_ROW + i for i, m in enumerate(METRICS) if m[0] == phase]
    return rows[0], rows[-1]


def early_reach_back(trial):
    """Seconds from the recording start to the reach back when that is within
    EARLY_REACH_BACK_S and the reach back was not set by the pull onset cap; else None."""
    if isinstance(trial, str) or trial["rb_bad"]:
        return None
    if trial["qa"]["reach back source"].startswith("capped"):
        return None
    time = trial["time"]
    seconds = float(time[trial["per_frame"]["reach back"]["frame"]] - time[0])
    return seconds if seconds <= EARLY_REACH_BACK_S + 1e-9 else None


def coincident_or_reversed(trial):
    """Key-frame pairs that share a frame or are reversed, among those that cannot be read as a
    plant-and-pocket timing choice: reach back on the plant or pocket frame, plant before reach
    back, plant on the release frame."""
    if isinstance(trial, str) or trial["rb_bad"]:
        return []
    f = {key: trial["per_frame"][key]["frame"] for key, _ in SEQUENCE}
    found = []
    if f["reach back"] == f["power pocket"]:
        found.append("reach back and power pocket on the same frame")
    if isinstance(f["plant"], int):
        if f["plant"] < f["reach back"]:
            found.append("plant before reach back")
        elif f["plant"] == f["reach back"]:
            found.append("reach back and plant on the same frame")
        if f["plant"] == f["release"]:
            found.append("plant and release on the same frame")
    return found


def drive_list(items):
    """'Drives 4 (0.03 s), 9 (0.07 s)' style text from (drive, detail) pairs."""
    word = "Drive" if len(items) == 1 else "Drives"
    return f"{word} " + ", ".join(f"{d} ({detail})" for d, detail in items)


def flag_conditions(first, cell_col=None):
    """(rows, formula) pairs of the light orange read-with-caution rules, written for the cell
    in column `cell_col` (default `first`; relative references move with the cell)."""
    c = cell_col or first
    out = []
    for key in ("reach back", "power pocket", "release"):
        td, side = metric_row(key, TOP_DOWN), metric_row(key, SIDE_VIEW)
        # IF, not AND, so text cells never evaluate the comparison.
        out.append((td, f"IF(AND(ISNUMBER({c}{td}),ISNUMBER({c}{side})),"
                         f"{c}{side}<-{STEEP_ARM_DEG},FALSE)"))
    angle, along = metric_row("plant", PLANT_ANGLE), metric_row("plant", PLANT_ALONG)
    out.append((angle, f"IF(AND(ISNUMBER({c}{angle}),ISNUMBER({c}{along})),"
                       f"ABS({c}{along})<{NEAR_HEEL_M},FALSE)"))
    rel, pp = metric_row("release", ELBOW), metric_row("power pocket", ELBOW)
    out.append((rel, f"IF(AND(ISNUMBER({c}{rel}),ISNUMBER({c}{pp})),"
                     f"{c}{rel}>{c}{pp}+{ELBOW_MARGIN_DEG},FALSE)"))
    return out


def flag_rules(ws, trials, first, last):
    """Light orange read-with-caution highlights (see STEEP_ARM_DEG), and dark orange where a
    flagged value is also a Tukey outlier. Added before the outlier rules, dark first, so that
    dark orange shows over light orange and both over yellow."""
    def outlier(row, col=None):
        name = METRICS[row - FIRST_ROW][4]
        return outlier_rule(first, last, row, name == TOP_DOWN, name == ELBOW, col)

    rules = [(f"{first}{row}:{last}{row}", rule, outlier(row))
             for row, rule in flag_conditions(first)]
    top, bottom = phase_rows("Reach back")
    for j, trial in enumerate(trials.values()):
        if early_reach_back(trial) is not None:
            col = get_column_letter(TRIAL_COL + j)
            rules += [(f"{col}{row}", "TRUE", outlier(row, col)) for row in range(top, bottom + 1)]
    for where, rule, out in rules:
        ws.conditional_formatting.add(where, FormulaRule(formula=[f"AND({rule},{out})"],
                                                         fill=DARK_FLAG_FILL))
    for where, rule, _ in rules:
        ws.conditional_formatting.add(where, FormulaRule(formula=[rule], fill=FLAG_FILL))


def zero_elbow_note(first, last):
    """Live note line: drives at exactly 0 deg of elbow flexion at each key frame."""
    parts = []
    for key, label in (("reach back", "reach back"), ("power pocket", "power pocket"),
                       ("release", "release")):
        row = metric_row(key, ELBOW)
        count = f"${get_column_letter(COUNT_COL)}${row}"
        parts.append(f'"{label} "&COUNTIF(${first}${row}:${last}${row},0)&" of "&{count}')
    return ('="Elbow flexion at exactly 0 deg (the model cannot read below 0 deg, so the arm '
            'may be straighter than reported): "&' + '&", "&'.join(parts)
            + '&" drives. Such cut-off values bias the average upward and distort the standard '
            'deviation; where the interquartile range is 0 the outlier highlight is off."')


def plant_subset_table(ws, trials, first, last, row):
    """For a thrower with drives both with and without a valid plant: the reach back, power
    pocket and release averages over each group, side by side, from row `row`. Returns the
    row after the table, or `row` if there is nothing to compare."""
    brace = metric_row("plant", "time (s)")
    valid = [t for t in trials.values() if not isinstance(t, str)]
    no_plant = sum(key_frame_value(t, "plant", "time (s)") == NO_PLANT for t in valid)
    if not 0 < no_plant < len(valid):
        return row
    crit = f"${first}${brace}:${last}${brace}"
    labels = ["Metric of Interest", "Units", "",
              f"Average, Drives With a Valid Plant ({len(valid) - no_plant})",
              f"Average, No Valid Plant Drives ({no_plant})",
              "Difference (Valid Plant - No Valid Plant)"]
    for c, text in enumerate(labels, 2):
        style(ws.cell(row, c, text or None), font=BOLD, align=WRAP, bottom=MEDIUM)
    out = row + 1
    for i, (phase, metric, units, _, name) in enumerate(METRICS):
        if phase == "Plant Step":
            continue
        src = FIRST_ROW + i
        rng = f"${first}{src}:${last}{src}"
        cells = [ws.cell(out, c) for c in range(2, 8)]
        cells[0].value, cells[1].value = metric, units
        groups = (f'({crit}<>"{NO_PLANT}")', f'({crit}="{NO_PLANT}")')
        if name == TOP_DOWN:
            center = f"${get_column_letter(AVG_COL)}{src}"
            for cell, keep in zip(cells[3:5], groups, strict=True):
                mean = (f"MOD({center}+AVERAGE(IF({keep}*ISNUMBER({rng}),"
                        f"MOD({rng}-{center}+180,360)-180))+180,360)-180")
                cell.value = ArrayFormula(cell.coordinate, f'=IFERROR({mean},"N/A")')
            a, b = cells[3].coordinate, cells[4].coordinate
            cells[5].value = f'=IFERROR(MOD({a}-{b}+180,360)-180,"N/A")'
        else:
            cells[3].value = f'=IFERROR(AVERAGEIFS({rng},{crit},"<>{NO_PLANT}"),"N/A")'
            cells[4].value = f'=IFERROR(AVERAGEIFS({rng},{crit},"{NO_PLANT}"),"N/A")'
            cells[5].value = f'=IFERROR({cells[3].coordinate}-{cells[4].coordinate},"N/A")'
        style(cells[0], align=WRAP)
        for cell in cells[1:]:
            style(cell, fmt=FORMATS[units])
        out += 1
    ws.cell(out, 2, "The plant step metrics exist only for drives with a valid plant, so "
            "they describe that group alone; this table shows how that group compares with "
            "the no-valid-plant drives on the other key frames (Top-Down averages wrapped "
            "around the thrower's average).").alignment = Alignment(vertical="top",
                                                                     wrap_text=True)
    ws.cell(out, 2).font = FONT
    return out + 1


NEAR_TIE_TEXTS = ("No, power pocket before plant", "No, plant and power pocket on the same frame")


def sequence_counts(first, last, sheet=""):
    """Excel expressions counting, on a key frame sheet (prefix `sheet`, e.g. "'T9 Key Frame
    Only Metrics'!"), the drives in proper sequence, the drives out of sequence, and the out of
    sequence drives whose only problem is a power pocket on, or at most NEAR_TIE_FRAMES frames
    before, the plant frame."""
    seq = f"{sheet}${first}${SEQ_ROW}:${last}${SEQ_ROW}"
    gap = f"{sheet}${first}${NEAR_ROW}:${last}${NEAR_ROW}"
    only = "+".join(f'({seq}="{text}")' for text in NEAR_TIE_TEXTS)
    return (f'COUNTIF({seq},"Yes")', f'SUMPRODUCT(--(LEFT({seq},3)="No,"))',
            f"SUMPRODUCT(({only})*ISNUMBER({gap})*({gap}>=-{NEAR_TIE_FRAMES}))")


def timing_rows(ws, code, trials):
    """Rows under the sequence row: the power pocket's frame offset from the plant frame, and
    each key frame's time from release, looked up by drive name on the thrower's Raw Data
    sheet (bad trials have no Raw Data column and keep BAD TRIAL)."""
    raw = f"'{code} Raw Data'"
    valid = [d for d, t in trials.items() if not isinstance(t, str)]
    raw_last = get_column_letter(RAW_FIRST_COL + len(valid) - 1)
    raw_first = get_column_letter(RAW_FIRST_COL)
    fs = next(t for t in trials.values() if not isinstance(t, str))["extra"]["fs"]
    labels = [(NEAR_ROW, "Power Pocket Relative to Plant", "frames",
               "- = power pocket before the plant frame, 0 = same frame, + = after")]
    labels += [(TIME_ROW[label], f"Key Frame Time: {label}", "s from release",
                "- = before release, 0 = at release") for label, _ in TIME_ROWS]
    for row, label, units, sign in labels:
        style(ws.cell(row, 2, label), align=WRAP)
        style(ws.cell(row, 3, units))
        style(ws.cell(row, SIGN_COL, sign), align=WRAP)
        for col in range(COUNT_COL, TRIAL_COL):
            style(ws.cell(row, col))
    plant, pocket = TIME_ROW["Plant Foot Full Brace"], TIME_ROW["Power Pocket"]
    for j, trial in enumerate(trials.values()):
        col = get_column_letter(TRIAL_COL + j)
        for label, raw_row in TIME_ROWS:
            cell = ws.cell(TIME_ROW[label], TRIAL_COL + j)
            if isinstance(trial, str):
                cell.value = trial
            else:
                cell.value = (f"=IFERROR(INDEX({raw}!${raw_first}${raw_row}:${raw_last}${raw_row},"
                              f"MATCH({col}$1,{raw}!${raw_first}$1:${raw_last}$1,0)),\"N/A\")")
            style(cell, fmt="0.000")
        gap = ws.cell(NEAR_ROW, TRIAL_COL + j)
        if isinstance(trial, str):
            gap.value = trial
        else:
            pp, pl = f"{col}{pocket}", f"{col}{plant}"
            gap.value = (f"=IF(AND(ISNUMBER({pp}),ISNUMBER({pl})),ROUND(({pp}-{pl})*{fs:g},0),"
                         f"IF(ISNUMBER({pl}),\"N/A\",{pl}))")
        style(gap, fmt="0")


def key_frame_sheet(ws, code, trials):
    header(ws, ["Phase", "Metric of Interest", "Units", "Sign Convention"] + STATS
           + [f"{code} Drive {d}" for d in trials])
    label_columns(ws)
    last = get_column_letter(TRIAL_COL + len(trials) - 1)
    first = get_column_letter(TRIAL_COL)
    for col in range(COUNT_COL, TRIAL_COL + len(trials)):
        ws.column_dimensions[get_column_letter(col)].width = DATA_WIDTH
    flag_rules(ws, trials, first, last)
    for i, (_, metric, units, key, name) in enumerate(METRICS):
        row = FIRST_ROW + i
        rng = f"${first}{row}:${last}{row}"
        missing = missing_text(trials, key, name)
        cells = [ws.cell(row, col) for col in range(COUNT_COL, TRIAL_COL)]
        count, avg, trim, sd, se, ci, med, iqr, spread = cells
        count.value = f"=COUNT({rng})"
        fmt = FORMATS[units]
        if metric == "Plant Foot Full Brace":
            for cell in cells[1:]:
                cell.value = EVENT
        elif name == TOP_DOWN:                        # circular scale: wrap before each statistic
            avg.value = ArrayFormula(avg.coordinate, wrapped_average(rng, missing))
            trim.value = ArrayFormula(trim.coordinate,
                                      average_without_outliers(rng, avg.coordinate, missing))
            sd.value = ArrayFormula(sd.coordinate, wrapped_stdev(rng, avg.coordinate, missing))
            med.value = ArrayFormula(med.coordinate, wrapped_median(rng, avg.coordinate, missing))
            iqr.value = ArrayFormula(iqr.coordinate,
                                     interquartile_range(rng, avg.coordinate, missing))
            spread.value = ArrayFormula(spread.coordinate,
                                        wrapped_range(rng, avg.coordinate, missing))
        else:
            avg.value = f'=IFERROR(AVERAGE({rng}),"{missing}")'
            trim.value = ArrayFormula(trim.coordinate, average_without_outliers(
                rng, None, missing, floor=name == ELBOW))
            sd.value = f'=IFERROR(STDEV({rng}),"{missing}")'
            med.value = f'=IFERROR(MEDIAN({rng}),"{missing}")'
            iqr.value = interquartile_range(rng, None, missing)
            spread.value = f'=IF(COUNT({rng})=0,"{missing}",MAX({rng})-MIN({rng}))'
        if metric != "Plant Foot Full Brace":
            se.value = f'=IFERROR({sd.coordinate}/SQRT({count.coordinate}),"{missing}")'
            half = f"TINV(0.05,{count.coordinate}-1)*{se.coordinate}"
            ends = [f"{avg.coordinate}-{half}", f"{avg.coordinate}+{half}"]
            if name == TOP_DOWN:
                ends = [f"MOD({e}+180,360)-180" for e in ends]
            if name == ELBOW:                         # flexion cannot read below 0 deg
                ends[0] = f"MAX(0,{ends[0]})"
            ci.value = (f'=IFERROR(TEXT({ends[0]},"{fmt}")&" to "&TEXT({ends[1]},"{fmt}"),'
                        f'"{missing}")')
        style(count, top=phase_top(i), fmt="0")
        for cell in cells[1:]:
            style(cell, top=phase_top(i), fmt=fmt)
        if metric != "Plant Foot Full Brace":
            rule = outlier_rule(first, last, row, name == TOP_DOWN, floor=name == ELBOW)
            ws.conditional_formatting.add(f"{first}{row}:{last}{row}",
                                          FormulaRule(formula=[rule], fill=OUTLIER_FILL))
    for j, trial in enumerate(trials.values()):
        col = TRIAL_COL + j
        for i, (_, _, units, key, name) in enumerate(METRICS):
            value = trial if isinstance(trial, str) else key_frame_value(trial, key, name)
            cell = ws.cell(FIRST_ROW + i, col, value)
            style(cell, top=phase_top(i), fmt=FORMATS[units])
            wrap_if_text(cell)
        style(ws.cell(SEQ_ROW, col, sequence_text(trial)), align=WRAP)
    timing_rows(ws, code, trials)
    style(ws.cell(SEQ_ROW, 2, "Throw in Proper Sequence?"), align=WRAP)
    style(ws.cell(SEQ_ROW, 3, "RB, Plant, PP, Release"), align=CENTER)
    style(ws.cell(SEQ_ROW, SIGN_COL))
    ws.merge_cells(start_row=SEQ_ROW, start_column=3, end_row=SEQ_ROW, end_column=SIGN_COL)
    yes, no, near = sequence_counts(first, last)
    valid = [t for t in trials.values() if not isinstance(t, str)]
    none = (STANDSTILL if all(t["qa"]["drive type"].startswith("standstill") for t in valid)
            else "N/A")
    for col in range(COUNT_COL, TRIAL_COL):
        style(ws.cell(SEQ_ROW, col))
    ws.cell(SEQ_ROW, COUNT_COL).value = (f'=IF({yes}+{no}=0,"{none}",{yes}&" of "&({yes}+{no})'
                                         f'&" in sequence; "&{near}&" more within '
                                         f'{NEAR_TIE_FRAMES} frames")')
    style(ws.cell(SEQ_ROW, COUNT_COL), align=WRAP)
    early = [(d, f"{s:.2f} s") for d, t in trials.items()
             if (s := early_reach_back(t)) is not None]
    odd = [(d, "; ".join(found)) for d, t in trials.items()
           if (found := coincident_or_reversed(t))]
    specific = []
    if early:
        at_start = [d for d, t in trials.items() if early_reach_back(t) == 0.0]
        specific.append(
            f"Reach back within {EARLY_REACH_BACK_S:.2f} s of the recording start (light "
            f"orange on the reach back rows): {drive_list(early)}. These reach back times "
            "agree with the manual annotation within 3 frames."
            + (f" At 0.00 s ({drive_list([(d, '0.00 s') for d in at_start])}) the reach "
               "back is the recording's first frame, so the true reach back may have come "
               "earlier, before the recording started." if at_start else ""))
    if odd:
        specific.append(
            f"Key frames on the same video frame or in reverse order: {drive_list(odd)}. The "
            "key frames involved agree with the manual annotation within 3 frames, "
            "so the order reflects the throw as annotated (events less than 1/60 s apart "
            "share a frame), not a detection error. The values are kept in all statistics.")
    notes_row = KF_NOTES_ROW
    lines = [
        "Each value is the metric at the key frame the pipeline detected for that trial "
        "(throw_events.py / throw_metrics.py), not at the manually annotated frame.",
        "Throw in Proper Sequence?: Yes when the trial's key frames come in the order reach "
        "back, plant, power pocket, release, each on a later video frame (1/60 s) than the one "
        "before; otherwise No, followed by what is out of order (e.g. \"power pocket before "
        "plant\": the power pocket frame comes before the plant frame) and any key frames "
        "that fall on the same frame. A trial with no valid plant counts the plant as after "
        "release, since the plant foot landed after release. Standstill drives have no plant "
        "step and read NA - Standstill Drive; a reach back judged a bad recording reads BAD "
        "RECORDING. The Count cell gives the Yes drives out of all drives judged Yes or No, "
        f"then how many of the No drives are near ties: their only problem is a power pocket "
        f"on, or at most {NEAR_TIE_FRAMES} frames before, the plant frame, which is within the "
        f"{NEAR_TIE_FRAMES}-frame agreement used to validate the key frames against manual "
        "annotation (the Yes / No verdict itself is unchanged).",
        "Power Pocket Relative to Plant: the power pocket frame minus the plant frame (1 frame "
        "= 1/60 s); negative = the power pocket came first. Key Frame Time rows: when each key "
        "frame falls, in seconds from release (negative = before release), read live from the "
        "thrower's Raw Data sheet. Values at the reach back and power pocket depend partly on "
        "when that frame falls: within throwers, an earlier power pocket goes with the wrist "
        "closer to the body (correlation 0.61 over 179 drives), and the reach back (the first "
        "hold of the straightest elbow, matched by the manual annotation) can come before the "
        "shoulders finish turning when the arm straightens early in the backswing. Compare "
        "these times across throwers before reading a difference at those key frames as a "
        "posture difference.",
        "Count, Average (Avg), Average Without Outliers (Avg W/O Outliers), Standard Deviation "
        "(Std Dev), Standard Error (Std Error), 95% Confidence Interval (95% CI), Median (Med), "
        "Interquartile Range (IQR) and Range are calculated live "
        "across this thrower's trials; cells holding text (bad trials, no valid plant, "
        "standstill) are left out. Count is the number of trials with a value. The standard "
        "deviation is the sample standard deviation (n - 1). Standard Error = standard "
        "deviation / square root of Count: how precisely the Average estimates this "
        "thrower's typical value. 95% Confidence Interval = Average +- t x Standard Error "
        "(Student's t, two-sided 5%, Count - 1 degrees of freedom). Interquartile Range is "
        "the third quartile minus the first (Excel QUARTILE, the same quartiles the outlier "
        "highlight uses): the spread of the middle half of the trials. Range is the largest "
        "value minus the smallest. On the elbow flexion rows the interval's lower end is "
        "capped at 0 deg (the interval assumes values that are not cut off at a floor).",
        "Light yellow = outlier: a value more than 1.5 x the interquartile range below the "
        "first quartile or above the third quartile of this thrower's trials for that metric "
        "(Tukey's rule, the one box plots use; quartiles as Excel's QUARTILE). The highlight "
        "is conditional formatting, so it updates if values change. Rows with fewer than 4 "
        "values, with an interquartile range of 0 (most values identical, where the rule "
        "would flag every other value), or, for elbow flexion, with any drive at exactly 0 "
        "deg (values cut off at the model's floor, which distorts the quartiles) are not "
        "checked. Average Without Outliers is the average of the drives that are neither "
        "yellow nor dark orange; where none is, it equals Average.",
        f"Light orange = read with caution (kept in all statistics; dark orange = also a "
        f"Tukey outlier, so left out of Average Without Outliers): a Top-Down Angle with the "
        f"upper arm more than "
        f"{STEEP_ARM_DEG} deg below horizontal (Side View Angle below -{STEEP_ARM_DEG} in the "
        "same drive), where the arm's direction seen from above is poorly defined (1 cm of "
        "elbow movement turns it about 4 deg at 60 deg, more as the arm nears vertical); a "
        f"Plant Foot to Drive Line Angle with the plant heel within {NEAR_HEEL_M:.2f} m of the "
        "pelvis center along the drive line, where the angle swings widely with small "
        "offsets; and the reach back values of a drive whose reach back falls within "
        f"{EARLY_REACH_BACK_S:.2f} s of the recording start and was not set by the pull onset "
        "cap, where the backswing may have begun before the recording; and a release elbow "
        f"flexion more than {ELBOW_MARGIN_DEG} deg above the same drive's power pocket value "
        "(the elbow cannot bend further after the power pocket, its most-bent frame, so the "
        "value comes from a tracking spike; the inverse-kinematics elbow trace can spike in "
        "the frames around release).",
        *specific,
        zero_elbow_note(first, last),
        "The Top-Down Angle is measured on a -180 to +180 degree scale that wraps at +-180 "
        "(elbow straight behind), so for its rows each angle is first wrapped to lie within "
        "180 deg of the drives' circular mean (-175 counts as +185 beside values near +175) "
        "before each statistic and the outlier check. With no trial across +-180 they equal "
        "the plain statistics. This gives a meaningful average only when the drives are "
        "concentrated in one direction; when they spread around much of the circle (e.g. "
        "-87 to +107 deg), no single average describes them, and such cells carry a caution "
        "comment on the summary sheets.",
        ANGLE_SOURCE_NOTE,
        "Spine Tilt Along the Drive Line is measured in the room frame along the drive line, "
        "so part of a reach back value reflects the trunk's forward lean seen through the "
        "shoulder turn: within throwers, shoulders turned closer to perpendicular to the "
        "drive line go with a more negative tilt (weakly; correlation about -0.2).",
        "Plant Foot Full Brace is the time of the plant key frame, in seconds from the start "
        "of the recording. It is an event time, so only its count is given and it is not "
        "checked for outliers.",
        "BAD TRIAL / BAD RECORDING: excluded under the exclusion criteria set before recording "
        "(Excluded Trials table, Master Averages sheet). No Valid Plant: the plant foot landed after release. NA - Standstill Drive: "
        "the metric needs a plant step or a drive line.",
        SIGN_NOTE,
    ]
    notes(ws, notes_row, lines)
    plant_subset_table(ws, trials, first, last, notes_row + len(lines) + 2)
    return last


def raw_sheet(ws, code, trials):
    valid = {d: t for d, t in trials.items() if not isinstance(t, str)}
    header(ws, ["Metric of Interest", "Units", "Sign Convention", "Time from Release (s)"]
           + [f"{code} Drive {d}" for d in valid])
    ws["A1"].comment = Comment(
        "Every metric of interest at every frame of each trial, from the pipeline "
        "(throw_events.py / throw_metrics.py). Each metric's frames sit together under its "
        "merged name, units and sign; select that block of rows to graph it. "
        "Bad trials are left out. Blank = the trial has no frame at that time, or the metric "
        "is not defined for that trial (no valid plant). The Elbow Flexion series (from the "
        "OpenCap inverse-kinematics model) can spike by 40 deg or more within a few frames "
        "around and after release, a tracking artifact rather than arm motion.", "Author")
    ws.cell(1, RAW_TIME_COL).comment = Comment(
        "Trials are lined up on the detected release frame: 0 = release, negative = before "
        "release. One row = one frame (1/60 s). 'Release Time in Recording' converts back to "
        "the recording's own time.", "Author")
    for letter, width in RAW_WIDTHS.items():
        ws.column_dimensions[letter].width = width
    for j in range(len(valid)):
        ws.column_dimensions[get_column_letter(RAW_FIRST_COL + j)].width = DATA_WIDTH

    release = {d: t["per_frame"]["release"]["frame"] for d, t in valid.items()}
    fs = next(iter(valid.values()))["extra"]["fs"]
    standstill = {d: t["qa"]["drive type"].startswith("standstill") for d, t in valid.items()}
    no_plant = {d: t["per_frame"]["plant"]["time (s)"] == "No valid plant"
                for d, t in valid.items()}

    def event(t, d, frame):
        return frame if isinstance(frame, str) else round((frame - release[d]) / fs, 4)

    BEFORE = "- = before release, 0 = at release"
    events = [
        ("Key Frame Time: Reach Back", "s from release", BEFORE, lambda t, d: (
            "BAD RECORDING" if t["rb_bad"]
            else event(t, d, t["per_frame"]["reach back"]["frame"]))),
        ("Key Frame Time: Pull Onset", "s from release", BEFORE,
         lambda t, d: event(t, d, t["qa"]["pull onset frame"])),
        ("Key Frame Time: Plant Foot Full Brace", "s from release", BEFORE, lambda t, d: (
            STANDSTILL if standstill[d] else NO_PLANT if no_plant[d]
            else event(t, d, t["per_frame"]["plant"]["frame"]))),
        ("Key Frame Time: Power Pocket", "s from release", BEFORE,
         lambda t, d: event(t, d, t["per_frame"]["power pocket"]["frame"])),
        ("Release Time in Recording", "s", "Time in the recording (s); no sign",
         lambda t, d: round(float(t["time"][release[d]]), 4)),
    ]
    row = 2
    for label, units, sign, get in events:
        style(ws.cell(row, 1, label), align=WRAP)
        style(ws.cell(row, 2, units))
        style(ws.cell(row, RAW_SIGN_COL, sign), align=WRAP)
        style(ws.cell(row, RAW_TIME_COL))
        for j, (d, t) in enumerate(valid.items()):
            cell = ws.cell(row, RAW_FIRST_COL + j, get(t, d))
            style(cell, fmt="0.000")
            wrap_if_text(cell)
        row += 1
    for first_event, n_same in ((2, 4),):            # the four key frame time rows
        for col in (2, RAW_SIGN_COL):                # share units and sign: merged
            ws.merge_cells(start_row=first_event, start_column=col,
                           end_row=first_event + n_same - 1, end_column=col)

    lo = min(-release[d] for d in valid)
    hi = max(len(t["time"]) - 1 - release[d] for d, t in valid.items())
    for metric, units, source, needs in RAW:
        fmt = FORMATS[units]
        digits = 4 if units == "m" else 2
        columns = []
        for d, t in valid.items():
            if (needs and standstill[d]) or (needs == "plant" and no_plant[d]):
                columns.append(None)
                continue
            series = t["extra"][source] if source in t["extra"] else t["series"][source]
            columns.append(np.round(np.asarray(series, dtype=float), digits))
        top = MEDIUM
        if all(c is None for c in columns):          # nothing to plot for this thrower
            status = STANDSTILL if all(standstill.values()) else NO_PLANT
            style(ws.cell(row, 1, metric), align=WRAP, top=top)
            style(ws.cell(row, 2, units), top=top)
            style(ws.cell(row, RAW_SIGN_COL, SIGNS[source]), align=WRAP, top=top)
            style(ws.cell(row, RAW_TIME_COL), top=top)
            for j in range(len(valid)):
                style(ws.cell(row, RAW_FIRST_COL + j, status), align=WRAP, top=top)
            row += 1
            continue
        block = row
        for k in range(lo, hi + 1):
            style(ws.cell(row, 1, metric), align=WRAP, top=top)
            style(ws.cell(row, 2, units), top=top)
            style(ws.cell(row, RAW_SIGN_COL, SIGNS[source]), align=WRAP, top=top)
            style(ws.cell(row, RAW_TIME_COL, round(k / fs, 4)), top=top, fmt="0.000")
            for j, (d, series) in enumerate(zip(valid, columns, strict=True)):
                i = k + release[d]
                value = None
                if series is not None and 0 <= i < len(series):
                    value = float(series[i])
                style(ws.cell(row, RAW_FIRST_COL + j, value), top=top, fmt=fmt)
            top = THIN
            row += 1
        for col in (1, 2, RAW_SIGN_COL):             # name, units, sign once per block
            ws.merge_cells(start_row=block, start_column=col, end_row=row - 1, end_column=col)
    ws.freeze_panes = ws.cell(2, RAW_FIRST_COL)
    ws.auto_filter.ref = f"A1:{get_column_letter(RAW_FIRST_COL + len(valid) - 1)}{row - 1}"


def wrapped_average(rng, missing):
    """Excel array formula: the average of angles on a -180 to +180 deg scale.

    The plain average is wrong when trials sit on both sides of the +-180 wrap (+175 and
    -175 average to 0, not 180). Each angle is therefore first moved to within 180 deg of
    the circular mean (so -175 counts as +185 next to values near +175), then the plain
    average is taken and put back on -180 to +180. With no trial across +-180 this equals
    AVERAGE exactly.
    """
    center = (f"DEGREES(ATAN2(SUM(IF(ISNUMBER({rng}),COS(RADIANS({rng})),0)),"
              f"SUM(IF(ISNUMBER({rng}),SIN(RADIANS({rng})),0))))")
    near = f"SUM(IF(ISNUMBER({rng}),MOD({rng}-{center}+180,360)-180,0))/COUNT({rng})"
    return f'=IFERROR(MOD({center}+{near}+180,360)-180,"{missing}")'


def wrapped(rng, average):
    """Each angle in `rng` as its signed difference from `average`, the short way round."""
    return f"IF(ISNUMBER({rng}),MOD({rng}-{average}+180,360)-180)"


def wrapped_median(rng, average, missing):
    """Excel array formula: median of angles on a -180 to +180 deg scale (see
    wrapped_average)."""
    return (f'=IFERROR(MOD({average}+MEDIAN({wrapped(rng, average)})+180,360)-180,'
            f'"{missing}")')


def interquartile_range(rng, average, missing):
    """Excel formula: third quartile minus first quartile (Excel QUARTILE, the same quartiles
    the outlier highlight uses). For circular angles pass the row's wrapped average cell as
    `average` (an array formula is then needed): values are wrapped around it first, as for
    the other statistics."""
    vals = rng if average is None else wrapped(rng, average)
    return f'=IFERROR(QUARTILE({vals},3)-QUARTILE({vals},1),"{missing}")'


def wrapped_range(rng, average, missing):
    """Excel array formula: largest minus smallest angle, measured the short way round."""
    near = wrapped(rng, average)
    return f'=IFERROR(MAX({near})-MIN({near}),"{missing}")'


def average_without_outliers(rng, average, missing, floor=False):
    """Excel array formula: the average of the trials the outlier highlight leaves unflagged.

    Uses the same rule as outlier_rule (Tukey: within 1.5 x IQR of the quartiles; rows with
    fewer than 4 values or an IQR of 0 are not checked, so their result equals AVERAGE; with
    `floor`, neither is a row holding any value of exactly 0, the measurement floor). For
    circular angles pass the row's wrapped average cell as `average`: values are then wrapped
    around it first, exactly as the highlight and the other statistics do.
    """
    if average is None:
        vals = rng
        done = "{}"
    else:
        vals = wrapped(rng, average)
        done = f"(MOD({average}+{{}}+180,360)-180)"
    q1, q3 = f"QUARTILE({vals},1)", f"QUARTILE({vals},3)"
    keep = (f"ISNUMBER({rng})*({vals}>={q1}-1.5*({q3}-{q1}))"
            f"*({vals}<={q3}+1.5*({q3}-{q1}))")
    trimmed = done.format(f"AVERAGE(IF({keep},{vals}))")
    plain = done.format(f"AVERAGE(IF(ISNUMBER({rng}),{vals}))")
    at_floor = f",COUNTIF({rng},0)>0" if floor else ""
    return (f'=IFERROR(IF(OR(COUNT({rng})<4,{q3}-{q1}=0{at_floor}),{plain},{trimmed}),'
            f'"{missing}")')


def outlier_rule(first, last, row, circular, floor=False, col=None):
    """Conditional-format formula for the trial cell in column `col` (default `first`) of a row
    whose drives run from `first` to `last`: Tukey's 1.5 x IQR rule.

    For circular angles each value is first taken as its wrapped difference from the row's
    wrapped average (column AVG_COL), so the rule sees the same numbers as the statistics.
    With `floor`, a row holding any value of exactly 0 (the measurement floor) is not checked.
    """
    col = col or first
    rng, cell = f"${first}{row}:${last}{row}", f"{col}{row}"
    if circular:
        average = f"${get_column_letter(AVG_COL)}{row}"
        rng, cell = wrapped(rng, average), f"MOD({cell}-{average}+180,360)-180"
    q1, q3 = f"QUARTILE({rng},1)", f"QUARTILE({rng},3)"
    # IF, not AND, so text cells (bad trials, N/A) never evaluate the arithmetic. With an
    # IQR of 0 (most values identical, e.g. at a measurement floor) the rule would flag every
    # other value, so such rows are not checked.
    # A floor-censored row (values piled at 0) has no meaningful quartile spread, so the
    # rule is off there too.
    at_floor = f",COUNTIF(${first}{row}:${last}{row},0)=0" if floor else ""
    return (f"IF(AND(ISNUMBER({col}{row}),COUNT(${first}{row}:${last}{row})>=4{at_floor}),"
            f"AND({q3}-{q1}>0,OR({cell}<{q1}-1.5*({q3}-{q1}),{cell}>{q3}+1.5*({q3}-{q1}))),"
            f"FALSE)")


def wrapped_stdev(rng, average, missing):
    """Excel array formula: sample standard deviation of angles on a -180 to +180 deg scale.

    Each angle's deviation from the wrapped average (cell `average`) is taken the short way
    round the circle, so -175 is 10 deg from +175, not 350. With no trial across +-180 this
    equals STDEV exactly.
    """
    return (f'=IFERROR(SQRT(SUM(IF(ISNUMBER({rng}),(MOD({rng}-{average}+180,360)-180)^2,0))'
            f'/(COUNT({rng})-1)),"{missing}")')


def reduced_counts(trials):
    """Metrics that use fewer than all of a thrower's valid trials, as (row of the first such
    metric, description), one per distinct count; [] if every metric uses every trial."""
    valid = [t for t in trials.values() if not isinstance(t, str)]
    by_count = {}
    for i, (_, _, _, key, name) in enumerate(METRICS):
        n = sum(isinstance(key_frame_value(t, key, name), (int, float)) for t in valid)
        if n != len(valid):
            by_count.setdefault(n, []).append(i)
    groups = []
    for rows in by_count.values():
        label = describe(rows)
        groups.append((FIRST_ROW + rows[0], label))
    return groups


def group_formulas(rng, avg_cell, circular, missing, fmt):
    """Group Average, Group SD and Group Range across throwers, as Excel formulas over `rng`,
    the row's numeric thrower averages (hidden helper columns on the master). Text cells (no
    value for that thrower) are skipped. Group Range is text, "lowest to highest" thrower
    average, each shown with number format `fmt`. For circular angles the averages are wrapped
    across +-180 first, exactly as on the key frame sheets (array formulas); SD and the range
    ends then use each thrower's wrapped difference from the group average (cell `avg_cell`),
    with the ends put back on -180 to +180."""
    if not circular:
        return (f'=IFERROR(AVERAGE({rng}),"{missing}")',
                f'=IFERROR(STDEV({rng}),"{missing}")',
                f'=IF(COUNT({rng})=0,"{missing}",TEXT(MIN({rng}),"{fmt}")&" to "&'
                f'TEXT(MAX({rng}),"{fmt}"))')
    near = wrapped(rng, avg_cell)
    lo = f"MOD({avg_cell}+MIN({near})+180,360)-180"
    hi = f"MOD({avg_cell}+MAX({near})+180,360)-180"
    return (wrapped_average(rng, missing), wrapped_stdev(rng, avg_cell, missing),
            f'=IFERROR(TEXT({lo},"{fmt}")&" to "&TEXT({hi},"{fmt}"),"{missing}")')


def group_counts(results):
    """Metrics that have fewer than all throwers, as (row of the first such metric,
    description), one per distinct count; [] if every metric has every thrower."""
    by_count = {}
    for i, (_, _, _, key, name) in enumerate(METRICS):
        n = sum(any(isinstance(key_frame_value(t, key, name), (int, float))
                    for t in r["trials"].values() if not isinstance(t, str))
                for r in results.values())
        if n != len(results):
            by_count.setdefault(n, []).append(i)
    return [(FIRST_ROW + rows[0], describe(rows)) for rows in by_count.values()]


def describe(rows):
    """Short description of a set of METRICS indices (see reduced_counts)."""
    phase = {p: {i for i, m in enumerate(METRICS) if m[0] == p} for p, *_ in METRICS}
    line = {i for i, m in enumerate(METRICS) if m[4] in DRIVE_LINE_ONLY}
    found = set(rows)
    if found == phase["Plant Step"]:
        return "plant step metrics"
    if found == phase["Reach back"]:
        return "reach back metrics"
    if found == phase["Plant Step"] | line:
        return "plant step and drive line metrics"
    return "; ".join(METRICS[i][1] for i in rows)


def master_sheet(ws, results, last_cols):
    header(ws, ["Phase", "Metric of Interest", "Units", "Sign Convention", "Group Average",
                "Group SD", "Group Range"] + [r["name"] for r in results.values()])
    label_columns(ws)
    average = get_column_letter(AVG_COL)
    sheets = [f"'{code} Key Frame Only Metrics'" for code in results]
    # Hidden helper block: each thrower's numeric Average, one column per thrower, after a
    # blank column. The group statistics read these as one contiguous range.
    help_first = FIRST_COL + len(results) + 1
    help_last = help_first + len(results) - 1
    hf, hl = get_column_letter(help_first), get_column_letter(help_last)
    for j, (code, sh) in enumerate(zip(results, sheets, strict=True)):
        col = help_first + j
        ws.cell(1, col, f"{code} Average (helper)")
        for i in range(len(METRICS)):
            row = FIRST_ROW + i
            ws.cell(row, col, f"={sh}!${average}${row}")
        ws.column_dimensions[get_column_letter(col)].hidden = True
    ws.column_dimensions[get_column_letter(help_first - 1)].hidden = True
    for col in (GROUP_AVG_COL, GROUP_SD_COL):
        ws.column_dimensions[get_column_letter(col)].width = DATA_WIDTH
    ws.column_dimensions[get_column_letter(GROUP_RANGE_COL)].width = TEXT_WIDTH
    for i, (_, metric, units, _, name) in enumerate(METRICS):
        row = FIRST_ROW + i
        cells = [ws.cell(row, c) for c in (GROUP_AVG_COL, GROUP_SD_COL, GROUP_RANGE_COL)]
        if metric == "Plant Foot Full Brace":
            for cell in cells:
                cell.value = EVENT
        else:
            rng = f"${hf}{row}:${hl}{row}"
            circular = name == TOP_DOWN
            formulas = group_formulas(rng, cells[0].coordinate, circular, "N/A",
                                      FORMATS[units])
            for cell, formula in zip(cells, formulas, strict=True):
                cell.value = ArrayFormula(cell.coordinate, formula) if circular else formula
        for cell in cells:
            style(cell, top=phase_top(i), fmt=FORMATS[units])
    # Thrower count under the three group columns, e.g. "13, 12 for plant step metrics".
    text = f"=COUNT(${hf}{LAST_ROW}:${hl}{LAST_ROW})" + "".join(
        f'&", "&COUNT(${hf}{row}:${hl}{row})&" for {label}"'
        for row, label in group_counts(results))
    count_row = LAST_ROW + 2
    ws.cell(count_row, GROUP_AVG_COL, text)
    ws.merge_cells(start_row=count_row, start_column=GROUP_AVG_COL, end_row=count_row,
                   end_column=GROUP_RANGE_COL)
    for col in (GROUP_AVG_COL, GROUP_SD_COL, GROUP_RANGE_COL):
        style(ws.cell(count_row, col), fmt="0")
    for j, code in enumerate(results):
        col = FIRST_COL + j
        ws.column_dimensions[get_column_letter(col)].width = TEXT_WIDTH
        sheet = f"'{code} Key Frame Only Metrics'"
        average, spread = get_column_letter(AVG_COL), get_column_letter(SD_COL)
        for i, (_, _, units, _, name) in enumerate(METRICS):
            row = FIRST_ROW + i
            avg, sd, fmt = f"{sheet}!${average}{row}", f"{sheet}!${spread}{row}", FORMATS[units]
            # "average ± standard deviation"; text cells (N/A, standstill) pass through as is.
            # Elbow flexion adds how many drives sit at the model's 0 deg floor, if any.
            floor = ""
            if name == ELBOW:
                drives = (f"{sheet}!${get_column_letter(TRIAL_COL)}{row}"
                          f":${last_cols[code]}{row}")
                zeros, n = f"COUNTIF({drives},0)", f"{sheet}!${get_column_letter(COUNT_COL)}{row}"
                floor = f'&IF({zeros}>0," ("&{zeros}&" of "&{n}&" at 0°)","")'
            text = (f'=IF(ISNUMBER({avg}),TEXT({avg},"{fmt}")&" ± "&'
                    f'IF(ISNUMBER({sd}),TEXT({sd},"{fmt}"),"N/A"){floor},{avg})')
            style(ws.cell(row, col, text), top=phase_top(i))
            note, flagged = caution_comment(results[code]["trials"], METRICS[i])
            add_comment(ws.cell(row, col), note)
            if flagged:
                ws.cell(row, col).fill = FLAG_FILL
        total = (f"COUNT({sheet}!${get_column_letter(TRIAL_COL)}{LAST_ROW}"
                 f":${last_cols[code]}{LAST_ROW})")
        groups = reduced_counts(results[code]["trials"])
        if groups:                                    # e.g. "13, 5 for plant step metrics"
            counts = get_column_letter(COUNT_COL)
            parts = "".join(f'&", "&{sheet}!${counts}${row}&" for {label}"'
                            for row, label in groups)
            count = ws.cell(LAST_ROW + 2, col, f"={total}{parts}")
        else:
            count = ws.cell(LAST_ROW + 2, col, f"={total}")
        style(count, fmt="0")
    style(ws.cell(LAST_ROW + 2, 2, "Valid Trials/Throwers (n)"), align=WRAP)
    style(ws.cell(LAST_ROW + 2, 3, "Trials or Throwers"), align=CENTER)
    style(ws.cell(LAST_ROW + 2, SIGN_COL))
    sequence_row(ws, results, last_cols, LAST_ROW + 3, help_last + 2)
    no_plant_row(ws, results, last_cols, LAST_ROW + 4)
    key_frame_time_rows(ws, results, last_cols, LAST_ROW + 5)
    note_lines = [
        "Each cell reads \"average ± standard deviation\" of that metric over the thrower's "
        "valid trials (sample standard deviation, n - 1), read live from the Average and "
        "Standard Deviation columns of the thrower's Key Frame Only Metrics sheet. The cells "
        "are text, rounded to the units' usual precision; the unrounded numbers are on the "
        "key frame sheets.",
        "Metrics are taken at the key frames the pipeline detected (throw_events.py / "
        "throw_metrics.py), not at the manually annotated frames.",
        "Bad trials are excluded under the exclusion criteria set before recording: "
        "T12 20; T6 3; T1 13; T2 4, 5; T4 13; T5 4, 5, 9; T7 8, 11; T3 2, 5, 12; T8 4, 14; "
        "T11 6. T3 Drive 9 is excluded from the reach back metrics only (bad recording).",
        "Plant Step averages use only trials with a valid plant. Thrower 5's drives are "
        "standstill, so their plant step and drive line metrics read NA - Standstill Drive.",
        *no_plant_notes(results),
        "The Top-Down Angle is measured on a -180 to +180 degree scale that wraps at +-180 "
        "(elbow straight behind). Its rows are plain averages too, except that each angle is "
        "first wrapped to lie within 180 deg of the drives' circular mean (-175 counts as "
        "+185 beside values near +175), so drives on either side of +-180 average correctly "
        "when they are concentrated in one direction. When a thrower's drives spread around "
        "much of the circle (Thrower 10's power pocket runs from -87 to +107 deg), no single "
        "average describes them; such cells carry a caution comment.",
        "Plant Foot Full Brace is an event time within each recording, so it is not averaged.",
        "Group Average, Group SD and Group Range describe the throwers' averages: each "
        "thrower counts once, whatever their number of trials, and Throwers 9 and 12 "
        "(two sessions of one participant, 9-25-26 and 9-29-26) count as two throwers "
        "because they were recorded on different dates. Group SD is the sample standard deviation (n - 1) of the thrower averages; "
        "Group Range shows the lowest to the highest thrower average. Throwers without a value "
        "for a metric are left out. For the Top-Down Angle rows the thrower averages are "
        "wrapped across +-180 first, as on the key frame sheets. The group columns read the "
        "thrower averages from hidden helper columns to the right of the table, each linked "
        "to the Average column of that thrower's key frame sheet.",
        "Valid Trials/Throwers (n): under each thrower, the number of valid trials, followed "
        "by the count for any metrics that use fewer of them (no valid plant, standstill, or "
        "a bad reach back recording), read live from the Count column of the key frame sheet. "
        "Under the group columns, the number of throwers, followed by the count for any "
        "metrics that fewer throwers have.",
        "Throws in Proper Sequence (n): under each thrower, the drives whose key frames come "
        "in the order reach back, plant, power pocket, release, out of the drives judged, read "
        "live from the Throw in Proper Sequence? row of the thrower's key frame sheet; under "
        "the group columns, the total. Standstill drives (no plant step) and T3 Drive 9 "
        "(bad reach back recording) are not judged. \"More within 3 frames\" counts the out "
        "of sequence drives whose only problem is a power pocket on, or at most 3 frames "
        "(50 ms) before, the plant frame: within the 3-frame agreement used to validate the "
        "key frames against manual annotation.",
        "Drives With No Valid Plant (n): drives whose plant foot landed after release, counted "
        "live on each key frame sheet. This is a result in itself (the thrower released "
        "before bracing), not missing data.",
        "Key Frame Time rows: each thrower's median time of that key frame from release, with "
        "the earliest and latest drive in brackets, from the Key Frame Time rows of the key "
        "frame sheet. Values at the reach back and power pocket depend partly on when that "
        "frame falls: within throwers, an earlier power pocket goes with the wrist closer to "
        "the body (correlation 0.61 over 179 drives), and the reach back (the first hold of the "
        "straightest elbow, matched by the manual annotation) can come before the shoulders "
        "finish turning when the arm straightens early in the backswing (Thrower 3: 0.68 to 1.12 s "
        "before release). Compare these times before reading a difference at those key "
        "frames as a posture difference.",
        "Elbow flexion cells add how many drives read exactly 0 deg, e.g. \"(10 of 12 at "
        "0°)\": the model cannot read below 0 deg, so the arm may be straighter than "
        "reported and the average and SD are biased by that floor.",
        "Light orange fill with a cell comment (red corner) marks an average where at least "
        "half of the thrower's drives are flagged light orange on the key frame sheet "
        "(Top-Down Angle with the upper arm steeply down, Plant Foot to Drive Line Angle with "
        "the heel nearly level with the pelvis, or a release elbow spike): read it with "
        "caution. Comments without the fill note drives at the 0 deg elbow floor or an "
        f"average built from fewer than {FEW_DRIVES} drives. The same marks appear on the "
        "Z-Scores, Consistency Ratios and Sequence Sensitivity sheets.",
        "Plant foot offsets are measured at the heel marker and the plant foot angle at the "
        "skeleton's heel marker, the same point on the foot. With the foot turned "
        "across the drive line the heel sits on the back side of the foot: the heel's offset "
        "perpendicular to the drive line is negative for every thrower (medians -0.05 to "
        "-0.15 m) while the toe marker's is positive for every thrower (+0.02 to +0.17 m), so "
        "negative values there are the norm; compare throwers with each other, not with 0.",
        ANGLE_SOURCE_NOTE,
        "Spine Tilt Along the Drive Line is measured in the room frame along the drive line, "
        "so part of a reach back value reflects the trunk's forward lean seen through the "
        "shoulder turn: within throwers, shoulders turned closer to perpendicular to the "
        "drive line go with a more negative tilt (weakly; correlation about -0.2).",
        SIGN_NOTE,
    ]
    notes(ws, LAST_ROW + 9, note_lines)
    exclusion_table(ws, results, LAST_ROW + 9 + len(note_lines) + 2)


def no_plant_notes(results):
    """Master note per thrower with drives both with and without a valid plant: the plant step
    averages describe the valid-plant drives only, and the other key frames differ between
    the two groups (two-sided Welch t-test, p < 0.05)."""
    lines = []
    for r in results.values():
        valid = [t for t in r["trials"].values() if not isinstance(t, str)]
        has = [key_frame_value(t, "plant", "time (s)") != NO_PLANT for t in valid]
        k = len(valid) - sum(has)
        if not 0 < k < len(valid):
            continue
        diffs = []
        for phase, metric, units, key, name in METRICS:
            if phase == "Plant Step" or name == TOP_DOWN:
                continue
            a = [key_frame_value(t, key, name) for t, h in zip(valid, has, strict=True) if h]
            b = [key_frame_value(t, key, name) for t, h in zip(valid, has, strict=True)
                 if not h]
            a = [v for v in a if isinstance(v, (int, float))]
            b = [v for v in b if isinstance(v, (int, float))]
            if len(a) > 1 and len(b) > 1:
                p = stats.ttest_ind(a, b, equal_var=False).pvalue
                if p < 0.05:
                    f = {"deg": "{:.1f}", "m": "{:.2f}", "ms": "{:.0f}", "s": "{:.2f}"}[units]
                    diffs.append(f"{metric} {f.format(np.mean(a))} vs {f.format(np.mean(b))} "
                                 f"{units} (p = {p:.3f})")
        lines.append(
            f"{r['name']}: the plant foot landed after release on {k} of {len(valid)} drives "
            f"(No Valid Plant), a result in itself, so the plant step averages describe only "
            f"the other {len(valid) - k} drives. Those drives differ from the no-plant "
            f"drives on: " + "; ".join(diffs) + " (valid-plant vs no-plant averages, two-sided "
            "Welch t-test). See the comparison table under the notes of the key frame sheet.")
    return lines


def sequence_row(ws, results, last_cols, row, helper_col):
    """Master row: drives in proper sequence per thrower (from the key frame sheets) and in
    total under the group columns, with the near ties (see sequence_counts). The totals add
    up hidden helper cells on this row from column `helper_col`: per thrower, drives in
    sequence, drives judged, near ties."""
    style(ws.cell(row, 2, "Throws in Proper Sequence (n)"), align=WRAP)
    style(ws.cell(row, 3, "Trials"), align=CENTER)
    style(ws.cell(row, SIGN_COL))
    n = len(results)
    first = get_column_letter(TRIAL_COL)
    for j, code in enumerate(results):
        sheet = f"'{code} Key Frame Only Metrics'!"
        yes, no, near = sequence_counts(first, last_cols[code], sheet)
        for k, (label, value) in enumerate((("in sequence", yes), ("judged", f"{yes}+{no}"),
                                            ("near ties", near))):
            col = helper_col + k * n + j
            ws.cell(1, col, f"{code} drives {label} (helper)")
            ws.cell(row, col, f"={value}")
            ws.column_dimensions[get_column_letter(col)].hidden = True
        cell = ws.cell(row, FIRST_COL + j, f"={sheet}${get_column_letter(COUNT_COL)}${SEQ_ROW}")
        style(cell, align=WRAP)
    yes, judged, near = (f"SUM(${get_column_letter(helper_col + k * n)}${row}:"
                         f"${get_column_letter(helper_col + k * n + n - 1)}${row})"
                         for k in range(3))
    ws.cell(row, GROUP_AVG_COL, f'={yes}&" of "&{judged}&" in sequence; "&{near}&" more '
                                f'within {NEAR_TIE_FRAMES} frames"')
    ws.merge_cells(start_row=row, start_column=GROUP_AVG_COL, end_row=row,
                   end_column=GROUP_RANGE_COL)
    for col in (GROUP_AVG_COL, GROUP_SD_COL, GROUP_RANGE_COL):
        style(ws.cell(row, col), align=WRAP)


def no_plant_row(ws, results, last_cols, row):
    """Master row: drives whose plant foot landed after release (No Valid Plant), per thrower,
    counted live on the plant row of each key frame sheet."""
    style(ws.cell(row, 2, "Drives With No Valid Plant (n)"), align=WRAP)
    style(ws.cell(row, 3, "Trials"), align=CENTER)
    style(ws.cell(row, SIGN_COL))
    brace = metric_row("plant", "time (s)")
    for j, (code, r) in enumerate(results.items()):
        rng = (f"'{code} Key Frame Only Metrics'!${get_column_letter(TRIAL_COL)}${brace}:"
               f"${last_cols[code]}${brace}")
        valid = [t for t in r["trials"].values() if not isinstance(t, str)]
        standstill = all(t["qa"]["drive type"].startswith("standstill") for t in valid)
        value = STANDSTILL if standstill else f'=COUNTIF({rng},"{NO_PLANT}")'
        style(ws.cell(row, FIRST_COL + j, value), fmt="0")
    for col in (GROUP_AVG_COL, GROUP_SD_COL, GROUP_RANGE_COL):
        style(ws.cell(row, col))


def key_frame_time_rows(ws, results, last_cols, row):
    """Master rows: each thrower's median (lowest to highest) time from release of the reach
    back, plant and power pocket, from the key frame sheets' Key Frame Time rows."""
    rows = []
    for label in ("Reach Back", "Plant Foot Full Brace", "Power Pocket"):
        style(ws.cell(row, 2, f"Key Frame Time: {label} (median, lowest to highest)"),
              align=WRAP)
        style(ws.cell(row, 3, "s from release"))
        style(ws.cell(row, SIGN_COL, "- = before release, 0 = at release"), align=WRAP)
        for col in (GROUP_AVG_COL, GROUP_SD_COL, GROUP_RANGE_COL):
            style(ws.cell(row, col))
        for j, (code, r) in enumerate(results.items()):
            src = TIME_ROW[label]
            rng = (f"'{code} Key Frame Only Metrics'!${get_column_letter(TRIAL_COL)}${src}:"
                   f"${last_cols[code]}${src}")
            valid = [t for t in r["trials"].values() if not isinstance(t, str)]
            missing = (STANDSTILL if label.startswith("Plant") and all(
                t["qa"]["drive type"].startswith("standstill") for t in valid) else "N/A")
            text = (f'=IF(COUNT({rng})=0,"{missing}",TEXT(MEDIAN({rng}),"0.00")&" ("&'
                    f'TEXT(MIN({rng}),"0.00")&" to "&TEXT(MAX({rng}),"0.00")&")")')
            style(ws.cell(row, FIRST_COL + j, text), align=WRAP)
        rows.append(row)
        row += 1
    return rows


EXCLUSION_REASONS = {
    ("T12", 20): "A 0.6 m forward jump of the wrist and elbow during the walk-up (4.62-4.70 "
                 "s) was taken as the throw, so every key frame is wrong; the real throw "
                 "peaks at 6.55 s.",
    ("T8", 14): "A fast right-arm movement while standing, before the run-up (0.60 s), was "
                "taken as the throw, so the drive was classed as standstill and every key "
                "frame is wrong; the real throw is near 5.4 s.",
    ("T3", 2): "The throwing hand left a camera's view, degrading the arm data.",
    ("T3", 9): "The throwing hand left a camera's view near the reach back, degrading the arm "
               "data there; the other key frames are kept.",
}


def exclusion_table(ws, results, row):
    """Table of the excluded trials (bad trials and the T3 Drive 9 reach back), with the
    reasons recorded so far; blank reasons are for the author to fill in."""
    ws.cell(row, 2, "Excluded Trials").font = BOLD
    row += 1
    labels = ["Excluded Trial", "Excluded From", "Reason",
              "Decided Before the Metrics Were Examined?"]
    for c, text in enumerate(labels, 2):
        style(ws.cell(row, c, text), font=BOLD, align=WRAP, bottom=MEDIUM)
    for code, r in results.items():
        for d, t in r["trials"].items():
            if isinstance(t, str):
                scope = "All metrics"
            elif t["rb_bad"]:
                scope = "Reach back metrics only"
            else:
                continue
            row += 1
            cells = [ws.cell(row, c) for c in range(2, 6)]
            cells[0].value, cells[1].value = f"{r['name']} Drive {d}", scope
            cells[2].value = EXCLUSION_REASONS.get((code, d))
            for k, cell in enumerate(cells):
                style(cell, align=WRAP if k == 2 else CENTER)
    return row


def caution_comment(trials, metric):
    """Comment text for a thrower's summary cell of one metric, and whether the cell is to be
    shown light orange, as (text or None, flagged). Parts: at least half of the drives with a
    value flagged light orange on the key frame sheet (then flagged); drives at the elbow
    flexion floor of 0 deg; fewer than FEW_DRIVES drives."""
    _, _, _, key, name = metric
    valid = [t for t in trials.values() if not isinstance(t, str)]
    values = [key_frame_value(t, key, name) for t in valid]
    n = sum(isinstance(v, (int, float)) for v in values)
    parts, flagged = [], False
    test = None
    if name == TOP_DOWN:
        ref, test = SIDE_VIEW, lambda v, r: r < -STEEP_ARM_DEG
        why = (f"the upper arm more than {STEEP_ARM_DEG} deg below horizontal, where its "
               "direction seen from above is poorly defined")
    elif name == PLANT_ANGLE:
        ref, test = PLANT_ALONG, lambda v, r: abs(r) < NEAR_HEEL_M
        why = (f"the plant heel within {NEAR_HEEL_M:.2f} m of the pelvis center along the "
               "drive line, where this angle swings widely with small offsets")
    elif name == ELBOW and key == "release":
        ref, test = ("power pocket", ELBOW), lambda v, r: v > r + ELBOW_MARGIN_DEG
        why = (f"release elbow flexion more than {ELBOW_MARGIN_DEG} deg above the power pocket "
               "value, a tracking spike")
    if test and n:
        refs = [key_frame_value(t, *ref) if isinstance(ref, tuple)
                else key_frame_value(t, key, ref) for t in valid]
        hits = sum(isinstance(v, (int, float)) and isinstance(r, (int, float)) and test(v, r)
                   for v, r in zip(values, refs, strict=True))
        if 2 * hits >= n:
            flagged = True
            parts.append(f"{hits} of {n} drives have {why} (light orange on the key frame "
                         "sheet). Read this value with caution.")
    if name == ELBOW:
        zeros = sum(v == 0 for v in values if isinstance(v, (int, float)))
        if zeros:
            parts.append(f"{zeros} of {n} drives read exactly 0 deg, the model's lower limit, "
                         "so this value is cut off at the bottom.")
    if 0 < n < FEW_DRIVES:
        no_plant = sum(v == NO_PLANT for v in values)
        parts.append(f"Based on only {n} drives"
                     + (f" (the plant foot landed after release on the other {no_plant})."
                        if no_plant else "."))
    return (" ".join(parts) or None), flagged


def add_comment(cell, text):
    if text:
        cell.comment = Comment(text, "Metrics export", width=320, height=140)


def mark_cells(ws, results, tables, first_col):
    """Caution marks on a derived sheet: for each table (its first metric row) and thrower
    column, the master's comment (see caution_comment) and, where it flags the cell, a light
    orange conditional-format fill. Call before the sheet's other conditional formats so the
    orange takes precedence."""
    for j, r in enumerate(results.values()):
        col = get_column_letter(first_col + j)
        for i, metric in enumerate(METRICS):
            if metric[1] == "Plant Foot Full Brace":
                continue
            note, flagged = caution_comment(r["trials"], metric)
            for top in tables:
                cell = ws[f"{col}{top + i}"]
                add_comment(cell, note)
                if flagged:
                    ws.conditional_formatting.add(cell.coordinate,
                                                  FormulaRule(formula=["TRUE"], fill=FLAG_FILL))


def table_title(ws, row, text, labels):
    """Title line and header row of a second table on a sheet; returns its first metric row."""
    ws.cell(row, 2, text).font = BOLD
    for c, label in enumerate(labels, 1):
        style(ws.cell(row + 1, c, label), font=BOLD, align=WRAP, bottom=MEDIUM)
    return row + 2


def zscore_sheet(ws, results):
    """Each thrower's z-score per metric, two ways: (thrower average - Group Average) / Group
    SD (top table), and against the other throwers only (bottom table: the thrower and, for
    Throwers 9 and 12, the other session left out of the reference). Read live from the Master
    Averages sheet and the key frame sheets."""
    labels = (["Phase", "Metric of Interest", "Units", "Sign Convention"]
              + [r["name"] for r in results.values()])
    header(ws, labels)
    label_columns(ws)
    ws.cell(1, 3).value = "Units (of the metric)"
    n = len(results)
    codes = list(results)
    first_col = SIGN_COL + 1
    second = table_title(ws, LAST_ROW + 2, "Z-Scores Against the Other Throwers (each thrower and, "
                         "for Throwers 9 and 12, the other session left out of the reference group)",
                         labels)
    ws.cell(second - 1, 3).value = "Units (of the metric)"
    label_columns(ws, second)
    master = "'Master Averages'"
    help_first = FIRST_COL + n + 1                       # same layout as master_sheet()
    group_avg, group_sd = get_column_letter(GROUP_AVG_COL), get_column_letter(GROUP_SD_COL)
    # Hidden helpers after a blank column: each thrower's difference from the Group Average
    # (the short way round for the Top-Down Angle; blank text when missing), then its
    # Standard Error as a fraction of the Group SD.
    dev_first = first_col + n + 1
    ratio_first = dev_first + n + 1
    for col in [dev_first - 1, ratio_first - 1] + [dev_first + j for j in range(n)] + \
            [ratio_first + j for j in range(n)]:
        ws.column_dimensions[get_column_letter(col)].hidden = True
    dev_a, dev_b = get_column_letter(dev_first), get_column_letter(dev_first + n - 1)
    twins = {"T9": "T12", "T12": "T9"}
    for j, code in enumerate(codes):
        col = first_col + j
        ws.column_dimensions[get_column_letter(col)].width = DATA_WIDTH
        helper = get_column_letter(help_first + j)
        ws.cell(1, dev_first + j, f"{code} difference from Group Average (helper)")
        ws.cell(1, ratio_first + j, f"{code} Standard Error / Group SD (helper)")
        kf = f"'{code} Key Frame Only Metrics'"
        for i, (_, metric, _, _, name) in enumerate(METRICS):
            row = FIRST_ROW + i
            avg = f"{master}!${helper}{row}"
            mean, sd = f"{master}!${group_avg}{row}", f"{master}!${group_sd}{row}"
            top, bottom = ws.cell(row, col), ws.cell(second + i, col)
            if metric == "Plant Foot Full Brace":
                top.value = bottom.value = EVENT
            else:
                diff = f"MOD({avg}-{mean}+180,360)-180" if name == TOP_DOWN else f"{avg}-{mean}"
                dev = ws.cell(row, dev_first + j, f'=IF(ISNUMBER({avg}),{diff},"")')
                ws.cell(row, ratio_first + j,
                        f'=IFERROR({kf}!${get_column_letter(SE_COL)}{row}/{sd},"")')
                # a thrower without a value keeps its text (e.g. NA - Standstill Drive)
                top.value = f"=IF(ISNUMBER({avg}),IFERROR(({diff})/{sd},\"N/A\"),{avg})"
                d, rng = dev.coordinate, f"${dev_a}{row}:${dev_b}{row}"
                count, s1, s2 = f"(COUNT({rng})-1", f"(SUM({rng})-{d}", f"(SUMSQ({rng})-{d}^2"
                if code in twins:
                    t = ws.cell(row, dev_first + codes.index(twins[code])).coordinate
                    count += f"-IF(ISNUMBER({t}),1,0)"
                    s1 += f"-N({t})"
                    s2 += f"-N({t})^2"
                m, s1, s2 = count + ")", s1 + ")", s2 + ")"
                bottom.value = (f"=IF(ISNUMBER({avg}),IFERROR(({d}-{s1}/{m})/"
                                f"SQRT(({s2}-{s1}^2/{m})/({m}-1)),\"N/A\"),{avg})")
            style(top, top=phase_top(i), fmt="0.00")
            style(bottom, top=phase_top(i), fmt="0.00")
    mark_cells(ws, results, (FIRST_ROW, second), first_col)
    last = get_column_letter(first_col + n - 1)
    ratio = get_column_letter(ratio_first)
    for top in (FIRST_ROW, second):
        rule = f"AND(ISNUMBER({ratio}{FIRST_ROW}),{ratio}{FIRST_ROW}>0.5)"
        ws.conditional_formatting.add(
            f"{get_column_letter(first_col)}{top}:{last}{top + len(METRICS) - 1}",
            FormulaRule(formula=[rule], font=IMPRECISE_FONT))
    notes(ws, second + len(METRICS) + 1, [
        "Top table: z-score = (thrower average - Group Average) / Group SD, for each metric: "
        "how many between-thrower standard deviations the thrower's average sits above (+) or "
        "below (-) the group's. Unitless; the Units column gives the units of the metric "
        "itself. Read live from the Master Averages sheet.",
        "The group is the 13 throwers on the Master Averages sheet (Throwers 9 and 12, two "
        "sessions of one participant, count separately; each thrower counts once, whatever "
        "their number of trials). A thrower without a value for a metric keeps that text here "
        "and is not in the group "
        "for that metric (Thrower 5: plant step and drive line metrics).",
        "For the Top-Down Angle rows the difference from the Group Average is taken the short "
        "way round the circle (across +-180), as for the other Top-Down statistics.",
        "The sign of a z-score follows the metric's Sign Convention: a positive z means the "
        "thrower's average is more positive than the group's.",
        "Reading the top table: about two thirds of throwers would fall within +-1 if the "
        "averages were roughly normally distributed. The group is 13 throwers of mixed skill, "
        "so a large z means different from this group, not necessarily wrong. Because each "
        "thrower is part of the group, no z in the top table can exceed about +-3.3 with 13 "
        "throwers (about +-3.2 on the plant step and drive line rows, which have 12), and the "
        "most unusual thrower's z is pulled toward 0, since that thrower also widens the "
        "Group SD.",
        "Bottom table: the same z-score, but each thrower is compared with the other throwers "
        "only: (thrower average - average of the others) / SD of the others' averages. For "
        "Throwers 9 and 12 the other session is left out too, so neither is compared with "
        "its own participant. This removes the pull toward 0 and the +-3.3 limit, so unusual throwers "
        "stand out more (cells beyond +-2: 9 in the top table, 29 here). Computed live from "
        "hidden helper columns to the right holding each thrower's difference from the Group "
        "Average (the result does not depend on that reference point).",
        "Grey italics (both tables): the thrower's Standard Error (key frame sheet) is more "
        "than half the Group SD, so the thrower's average, and with it the z-score, is "
        "imprecise: another set of drives could move it by about +-1 or more.",
        "Light orange fill with a comment (red corner): at least half of the thrower's drives "
        "for that metric are flagged read-with-caution on the key frame sheet. Comments "
        "without the fill note drives at the 0 deg elbow floor or a value built from fewer "
        f"than {FEW_DRIVES} drives. Day-to-day changes of one thrower can reach about half a "
        "Group SD (Two-Session Repeatability sheet), so z differences of that size are "
        "within one thrower's session-to-session change.",
        "Plant Foot Full Brace is an event time within each recording, so it has no z-score.",
        SIGN_NOTE,
    ])


def consistency_sheet(ws, results):
    """Each thrower's standard deviation per metric divided by the pooled within-thrower SD of
    that metric: a unit-free consistency ratio (1 = typical, above 1 = less consistent). The
    thrower SDs and Counts are read live from the key frame sheets."""
    names = [r["name"] for r in results.values()]
    header(ws, ["Phase", "Metric of Interest", "Units", "Sign Convention",
                "Pooled Within-Thrower SD"] + names)
    label_columns(ws)
    ws.cell(1, 3).value = "Units (of the metric)"
    second = table_title(ws, LAST_ROW + 2, "Consistency Ratios Against the Other Throwers "
                         "(each thrower's SD / pooled within-thrower SD of the other throwers)",
                         ["Phase", "Metric of Interest", "Units", "Sign Convention",
                          "Reference SD"] + names)
    ws.cell(second - 1, 3).value = "Units (of the metric)"
    label_columns(ws, second)
    pooled_col = SIGN_COL + 1
    first = pooled_col + 1
    ws.column_dimensions[get_column_letter(pooled_col)].width = DATA_WIDTH
    sheets = [f"'{code} Key Frame Only Metrics'" for code in results]
    count, spread = get_column_letter(COUNT_COL), get_column_letter(SD_COL)
    # Hidden helper blocks after a blank column: per thrower, (n - 1) * SD^2 and n - 1, or
    # blank text when the thrower has no SD for the metric. SUM skips the text cells.
    var_first = first + len(results) + 1
    df_first = var_first + len(results)
    ws.column_dimensions[get_column_letter(var_first - 1)].hidden = True
    for j, (code, sh) in enumerate(zip(results, sheets, strict=True)):
        ws.cell(1, var_first + j, f"{code} (n - 1) x SD^2 (helper)")
        ws.cell(1, df_first + j, f"{code} n - 1 (helper)")
        ws.column_dimensions[get_column_letter(var_first + j)].hidden = True
        ws.column_dimensions[get_column_letter(df_first + j)].hidden = True
        ws.column_dimensions[get_column_letter(first + j)].width = DATA_WIDTH
        for i in range(len(METRICS)):
            row = FIRST_ROW + i
            n, sd = f"{sh}!${count}{row}", f"{sh}!${spread}{row}"
            ok = f"AND(ISNUMBER({sd}),ISNUMBER({n}))"
            ws.cell(row, var_first + j, f'=IF({ok},({n}-1)*{sd}^2,"")')
            ws.cell(row, df_first + j, f'=IF({ok},{n}-1,"")')
    vf, vl = get_column_letter(var_first), get_column_letter(df_first - 1)
    df, dl = get_column_letter(df_first), get_column_letter(df_first + len(results) - 1)
    for i, (_, metric, units, _, _) in enumerate(METRICS):
        row = FIRST_ROW + i
        pooled = ws.cell(row, pooled_col)
        if metric == "Plant Foot Full Brace":
            pooled.value = EVENT
        else:
            pooled.value = (f'=IFERROR(SQRT(SUM(${vf}{row}:${vl}{row})'
                            f'/SUM(${df}{row}:${dl}{row})),"N/A")')
        style(pooled, top=phase_top(i), fmt=FORMATS[units])
        ref = f"${get_column_letter(pooled_col)}{row}"
        for j, sh in enumerate(sheets):
            cell = ws.cell(row, first + j)
            sd = f"{sh}!${spread}{row}"
            if metric == "Plant Foot Full Brace":
                cell.value = EVENT
            else:
                # a thrower without an SD keeps its text (e.g. NA - Standstill Drive)
                cell.value = f'=IF(ISNUMBER({sd}),IFERROR({sd}/{ref},"N/A"),{sd})'
            style(cell, top=phase_top(i), fmt="0.00")
            other = ws.cell(second + i, first + j)
            if metric == "Plant Foot Full Brace":
                other.value = EVENT
            else:
                own_var = ws.cell(row, var_first + j).coordinate
                own_df = ws.cell(row, df_first + j).coordinate
                rest = (f"SQRT((SUM(${vf}{row}:${vl}{row})-{own_var})"
                        f"/(SUM(${df}{row}:${dl}{row})-{own_df}))")
                other.value = f'=IF(ISNUMBER({sd}),IFERROR({sd}/{rest},"N/A"),{sd})'
            style(other, top=phase_top(i), fmt="0.00")
        style(ws.cell(second + i, pooled_col, "Per thrower" if metric != "Plant Foot Full Brace"
                      else EVENT), top=phase_top(i))
    mark_cells(ws, results, (FIRST_ROW, second), first)
    # Chance band per cell (bottom table): a sample SD over n drives, from a thrower whose true
    # SD equals the reference, falls between these ratios 95% of the time (chi-square, n - 1).
    a, z = get_column_letter(first), get_column_letter(first + len(results) - 1)
    cell, dof = f"{a}{second}", f"{get_column_letter(df_first)}{FIRST_ROW}"
    ok = f"ISNUMBER({cell}),ISNUMBER({dof})"
    for bound, test, fill in (("0.975", "<", GREEN_FILL), ("0.025", ">", RED_FILL)):
        rule = f"IF(AND({ok}),{cell}{test}SQRT(CHIINV({bound},{dof})/{dof}),FALSE)"
        ws.conditional_formatting.add(f"{a}{second}:{z}{second + len(METRICS) - 1}",
                                      FormulaRule(formula=[rule], fill=fill))
    notes(ws, second + len(METRICS) + 1, [
        "Consistency ratio = thrower's standard deviation / Pooled Within-Thrower SD, for each "
        "metric: how variable the thrower is from drive to drive compared with the group's "
        "pooled drive-to-drive variability. 1.00 = the pooled SD, 2.00 = twice it, 0.50 = "
        "half. Unitless, so ratios can be compared across metrics with different units; the "
        "Units column gives the units of the metric and of the Pooled Within-Thrower SD.",
        "The pooled SD is a root mean square, so the most variable throwers pull it up and "
        "most throwers sit somewhat below 1.00 (across all metrics and throwers here the "
        "median ratio is about 0.8).",
        "Pooled Within-Thrower SD = square root of the sum over throwers of (n - 1) x SD^2, "
        "divided by the sum of (n - 1), where n is the thrower's valid trial count for that "
        "metric and SD the thrower's sample standard deviation (n - 1). It is the standard "
        "deviation of trials around their own thrower's average, with each thrower weighted "
        "by their number of trials. All values are read live from the Count and Standard "
        "Deviation columns of the key frame sheets (through hidden helper columns to the "
        "right of the table).",
        "Throwers without a standard deviation for a metric keep that text here and are not in "
        "the pooled SD (Thrower 5: plant step and drive line metrics). Throwers 9 and 12 (two "
        "sessions of one participant) count as two throwers.",
        "For the Top-Down Angle rows the thrower SDs are the wrapped standard deviations of the "
        "key frame sheets (differences taken the short way round across +-180).",
        "Reading the top table: a sample SD from few trials is itself uncertain. With 13 "
        "trials, a thrower whose true variability equals the pooled SD would still land "
        "between about 0.6 and 1.4 about 95% of the time; with 5 trials (Thrower 2's plant step "
        "metrics), between about 0.35 and 1.7. But throwers' drive-to-drive scatter differs "
        "widely, and on some rows one thrower supplies most of the pooled SD (Thrower 1: 64% on "
        "Plant Foot to Drive Line Angle; Variance Share (ICC) sheet), which pushes every "
        "other thrower's ratio down on that row.",
        "Bottom table: each thrower's SD divided by the pooled within-thrower SD of the other "
        "throwers only (that thrower's terms removed from the pooled sums), so no thrower is "
        "compared with a reference it inflates itself. Computed live from the same hidden "
        "helper columns. Shading: light green = below, light red = above the 95% chance band "
        "for that thrower's number of drives (chi-square with n - 1 degrees of freedom): the "
        "range a sample SD would fall in 95% of the time if the thrower's true SD equalled "
        "the reference. Unshaded ratios are not clear evidence of being more or less "
        "consistent than the other throwers. With 26 metrics x 13 throwers, about 5% of "
        "cells would be shaded by chance alone.",
        "Light orange fill with a comment (red corner), both tables: at least half of the "
        "thrower's drives for that metric are flagged read-with-caution on the key frame "
        "sheet. Comments without the fill note drives at the 0 deg elbow floor, where values "
        "cut off at 0 shrink the SD (a thrower piled at 0 looks consistent), or a value built "
        f"from fewer than {FEW_DRIVES} drives.",
        "Plant Foot Full Brace is an event time within each recording, so it has no ratio.",
        SIGN_NOTE,
    ])


def icc_sheet(ws, results):
    """Share of each metric's variance that lies between throwers: a one-way random-effects
    ANOVA (throwers as groups, trials as repeated measures; unequal trial counts), built from
    each thrower's Count, Average and Standard Deviation on the key frame sheets."""
    header(ws, ["Phase", "Metric of Interest", "Units", "Sign Convention", "Throwers (n)",
                "Trials (n)", "Within-Thrower SD", "Between-Thrower SD",
                "ICC(1): Share of Variance Between Throwers", "ICC(1) 95% Confidence Interval",
                "ICC(1,k): Reliability of a Thrower Average",
                "Largest Single-Thrower Share of Within-Thrower Variance",
                "Within-Thrower SD Without That Thrower", "ICC(1) Without That Thrower",
                "ICC(1) 95% Interval From Resampling Throwers (fixed values)",
                "Equal Drive-to-Drive Scatter? Brown-Forsythe p (fixed values)"])
    label_columns(ws)
    ws.cell(1, 3).value = "Units (of the metric and the SDs)"
    (g_col, n_col, sw_col, sb_col, icc_col, ci_col, rel_col, dom_col, sw_wo_col,
     icc_wo_col, boot_col, bf_col) = range(SIGN_COL + 1, SIGN_COL + 13)
    D, T = DATA_WIDTH, TEXT_WIDTH
    widths = (D, D, D, D, D, T, D, T, D, D, T, D)
    for col, width in zip(range(g_col, bf_col + 1), widths, strict=True):
        ws.column_dimensions[get_column_letter(col)].width = width
    fixed = icc_fixed_values(results)
    # Hidden helpers after a blank column: mean squares, then per-thrower blocks of n, n x D,
    # n x D^2, n^2 and (n - 1) x SD^2, where D is the thrower average's difference from the
    # Group Average (the short way round for the Top-Down Angle). Blank text when the thrower
    # has no average; SUM skips text.
    msw_col = bf_col + 2
    msb_col, k0_col, pos_col, msw_wo_col, msb_wo_col, k0_wo_col = range(msw_col + 1, msw_col + 7)
    blocks = ["n", "n x D", "n x D^2", "n^2", "(n - 1) x SD^2"]
    block_first = [k0_wo_col + 1 + b * len(results) for b in range(len(blocks))]
    ws.column_dimensions[get_column_letter(bf_col + 1)].hidden = True
    for col, label in ((msw_col, "Within mean square"), (msb_col, "Between mean square"),
                       (k0_col, "k0 (average trials per thrower)"),
                       (pos_col, "Position of the thrower with the largest within sum of squares"),
                       (msw_wo_col, "Within mean square without that thrower"),
                       (msb_wo_col, "Between mean square without that thrower"),
                       (k0_wo_col, "k0 without that thrower")):
        ws.cell(1, col, f"{label} (helper)")
        ws.column_dimensions[get_column_letter(col)].hidden = True
    master, group_avg = "'Master Averages'", get_column_letter(GROUP_AVG_COL)
    count, average, spread = (get_column_letter(c) for c in (COUNT_COL, AVG_COL, SD_COL))
    for j, code in enumerate(results):
        sh = f"'{code} Key Frame Only Metrics'"
        for b, label in enumerate(blocks):
            col = block_first[b] + j
            ws.cell(1, col, f"{code} {label} (helper)")
            ws.column_dimensions[get_column_letter(col)].hidden = True
        for i, (_, metric, _, _, name) in enumerate(METRICS):
            if metric == "Plant Foot Full Brace":
                continue
            row = FIRST_ROW + i
            n, avg, sd = f"{sh}!${count}{row}", f"{sh}!${average}{row}", f"{sh}!${spread}{row}"
            ga = f"{master}!${group_avg}{row}"
            d = f"(MOD({avg}-{ga}+180,360)-180)" if name == TOP_DOWN else f"({avg}-{ga})"
            ok = f"ISNUMBER({avg})"
            for b, value in enumerate([n, f"{n}*{d}", f"{n}*{d}^2", f"{n}^2",
                                       f"IF(ISNUMBER({sd}),({n}-1)*{sd}^2,0)"]):
                ws.cell(row, block_first[b] + j, f'=IF({ok},{value},"")')
    span = [(get_column_letter(f), get_column_letter(f + len(results) - 1))
            for f in block_first]
    for i, (_, metric, units, _, _) in enumerate(METRICS):
        row = FIRST_ROW + i
        cells = {c: ws.cell(row, c) for c in range(g_col, bf_col + 1)}
        if metric == "Plant Foot Full Brace":
            for cell in cells.values():
                cell.value = EVENT
        else:
            n_, nd, nd2, n2, var = (f"SUM(${a}{row}:${b}{row})" for a, b in span)
            g = f"${get_column_letter(g_col)}{row}"
            big_n = f"${get_column_letter(n_col)}{row}"
            msw, msb, k0 = (f"${get_column_letter(c)}{row}" for c in (msw_col, msb_col, k0_col))
            ws.cell(row, msw_col, f"=IFERROR({var}/({big_n}-{g}),\"N/A\")")
            ws.cell(row, msb_col, f"=IFERROR(({nd2}-{nd}^2/{big_n})/({g}-1),\"N/A\")")
            ws.cell(row, k0_col, f"=IFERROR(({big_n}-{n2}/{big_n})/({g}-1),\"N/A\")")
            f_ratio = f"({msb}/{msw})"
            lo = f"({f_ratio}/FINV(0.025,{g}-1,{big_n}-{g}))"
            hi = f"({f_ratio}*FINV(0.025,{big_n}-{g},{g}-1))"
            ends = [f"({x}-1)/({x}+{k0}-1)" for x in (lo, hi)]
            cells[g_col].value = f"=COUNT(${span[0][0]}{row}:${span[0][1]}{row})"
            cells[n_col].value = f"={n_}"
            cells[sw_col].value = f'=IFERROR(SQRT({msw}),"N/A")'
            cells[sb_col].value = f'=IFERROR(SQRT(MAX(0,({msb}-{msw})/{k0})),"N/A")'
            cells[icc_col].value = f'=IFERROR(({msb}-{msw})/({msb}+({k0}-1)*{msw}),"N/A")'
            cells[ci_col].value = (f'=IFERROR(TEXT({ends[0]},"0.00")&" to "&'
                                   f'TEXT({ends[1]},"0.00"),"N/A")')
            cells[rel_col].value = f'=IFERROR(1-{msw}/{msb},"N/A")'
            # The same analysis with the thrower who contributes most to the within-thrower
            # sum of squares left out: subtract that thrower's terms from every sum.
            var_rng = f"${span[4][0]}{row}:${span[4][1]}{row}"
            pos = f"${get_column_letter(pos_col)}{row}"
            ws.cell(row, pos_col, f"=IFERROR(MATCH(MAX({var_rng}),{var_rng},0),\"N/A\")")
            one = [f"INDEX(${a}{row}:${b}{row},{pos})" for a, b in span]
            n_wo = f"({big_n}-{one[0]})"
            g_wo = f"({g}-1)"
            ws.cell(row, msw_wo_col, f'=IFERROR(({var}-{one[4]})/({n_wo}-{g_wo}),"N/A")')
            ws.cell(row, msb_wo_col, f'=IFERROR((({nd2}-{one[2]})-({nd}-{one[1]})^2/{n_wo})'
                                     f'/({g_wo}-1),"N/A")')
            ws.cell(row, k0_wo_col, f'=IFERROR(({n_wo}-({n2}-{one[3]})/{n_wo})/({g_wo}-1),'
                                    f'"N/A")')
            msw_wo, msb_wo, k0_wo = (f"${get_column_letter(c)}{row}"
                                     for c in (msw_wo_col, msb_wo_col, k0_wo_col))
            names = (f"'Master Averages'!${get_column_letter(FIRST_COL)}$1:"
                     f"${get_column_letter(FIRST_COL + len(results) - 1)}$1")
            cells[dom_col].value = (f'=IFERROR(TEXT({one[4]}/{var},"0%")&", "&'
                                    f'INDEX({names},{pos}),"N/A")')
            cells[sw_wo_col].value = f'=IFERROR(SQRT({msw_wo}),"N/A")'
            cells[icc_wo_col].value = (f'=IFERROR(({msb_wo}-{msw_wo})/({msb_wo}+({k0_wo}-1)'
                                       f'*{msw_wo}),"N/A")')
            boot, bf_p, dominant = fixed[row]
            cells[boot_col].value, cells[bf_col].value = boot, bf_p
            note, flagged = caution_comment(results[dominant]["trials"], METRICS[i])
            if flagged:
                add_comment(cells[dom_col], f"{results[dominant]['name']}: {note} The row's "
                            "within-thrower variance and ICC therefore largely reflect a "
                            "poorly defined measurement; see the columns without that "
                            "thrower.")
        for c, cell in cells.items():
            fmt = {g_col: "0", n_col: "0", sw_col: FORMATS[units], sb_col: FORMATS[units],
                   sw_wo_col: FORMATS[units], bf_col: "0.0000"}
            style(cell, top=phase_top(i), fmt=fmt.get(c, "0.00"))
    notes(ws, LAST_ROW + 2, [
        "Each row splits the metric's trial-to-trial variance into a part between throwers "
        "(how far the throwers' averages sit apart) and a part within throwers (drive-to-drive "
        "scatter around a thrower's own average), using a one-way random-effects analysis of "
        "variance with throwers as groups (unequal trial counts allowed). Values are read live "
        "from the Count, Average and Standard Deviation columns of the key frame sheets, "
        "through hidden helper columns to the right of the table.",
        "Within-Thrower SD = square root of the within-thrower mean square; it equals the "
        "Pooled Within-Thrower SD on the Consistency Ratios sheet. Between-Thrower SD = square "
        "root of the between-thrower variance component, (between mean square - within mean "
        "square) / k0, set to 0 when negative. k0 is the effective number of trials per "
        "thrower, (N - sum of n^2 / N) / (throwers - 1).",
        "ICC(1) = (between mean square - within mean square) / (between mean square + (k0 - 1)"
        " x within mean square): the share of the total variance that lies between throwers, "
        "from 0 (throwers are indistinguishable; all the variation is drive to drive) to 1 "
        "(every drive of a thrower is the same; all the variation is between throwers). It "
        "can come out slightly negative when the averages are closer together than drive-to-"
        "drive scatter alone would predict.",
        "95% confidence interval: the standard F-distribution interval for ICC(1) (Shrout and "
        "Fleiss, 1979), with k0 in place of a common trial count. With 12 or 13 throwers the "
        "intervals are wide. The interval assumes every thrower has the same drive-to-drive "
        "scatter, which the Brown-Forsythe column rejects on most rows, so it is too narrow "
        "there.",
        f"ICC(1) 95% Interval From Resampling Throwers: the 2.5th to 97.5th percentile of "
        f"ICC(1) over {BOOT_SAMPLES:,} data sets made by drawing throwers (with all their "
        f"drives) at random with replacement from the throwers on that row (fixed random "
        f"seed). It does not assume equal scatter, so it is the more honest interval here. "
        "Equal Drive-to-Drive Scatter? Brown-Forsythe p: the p-value of the Brown-Forsythe "
        "test that every thrower has the same drive-to-drive spread (each drive's distance "
        "from its thrower's median; Top-Down drives wrapped around the thrower's average); "
        "p < 0.05 means the spreads differ. These two columns are fixed values computed when "
        "the workbook was built (resampling and this test cannot be written as live "
        "formulas); they do not update if drive values are edited.",
        "ICC(1,k) = 1 - within mean square / between mean square: the reliability of one "
        "thrower's average over about k0 trials (the values on the Master Averages sheet) "
        "against drive-to-drive scatter within one recording session. It is higher than "
        "ICC(1) because averaging many drives cancels much of that scatter. It does not "
        "include day-to-day changes (setup, calibration, form on the day), which the "
        "Two-Session Repeatability sheet shows can exist, so it overstates how stable a "
        "thrower's average is across sessions. It also assumes about k0 drives per thrower: "
        "an average over fewer drives is less reliable, k x ICC(1) / (1 + (k - 1) x ICC(1)) "
        f"for k drives ({small_k_example(results)}).",
        "The analysis assumes every thrower has a similar drive-to-drive scatter. Where one "
        "thrower's scatter is much larger, that thrower dominates the within-thrower variance "
        "and the ICC: Largest Single-Thrower Share of Within-Thrower Variance gives that "
        "thrower's share of the within-thrower sum of squares, and the last two columns "
        "repeat the analysis without that thrower (their terms removed from every sum), to "
        "show whether the row's result depends on one thrower.",
        "Throwers: the 13 on the Master Averages sheet, Throwers 9 and 12 (two sessions of "
        "one participant) counted as two throwers, which slightly understates between-person "
        "variance if the two sessions are alike. A thrower without a value for a metric is "
        "left out (Thrower 5: plant step and drive line metrics). For the Top-Down Angle rows "
        "each thrower's average is taken as "
        "its difference from the Group Average the short way round (across +-180) and the "
        "SDs are the wrapped SDs of the key frame sheets.",
        "Reading: ICC(1) describes this sample of throwers (mixed skill); it is not a "
        "significance test. A high ICC(1) means the metric separates these throwers well; a "
        "low one means a thrower's single drive says little about which thrower it came from. "
        "Low values at the power pocket and release also reflect key-frame timing error, "
        "which adds to the within-thrower scatter.",
        "Elbow flexion rows: drives at exactly 0 deg (the model's lower limit) are cut off at "
        "that floor, which shrinks those throwers' scatter and distorts this row's variance "
        "split; see the comments on the Master Averages elbow cells.",
        "A comment on the Largest Single-Thrower Share cell means that thrower's drives on "
        "this metric are mostly flagged read-with-caution on the key frame sheet.",
        "Plant Foot Full Brace is an event time within each recording, so it is not analyzed.",
        SIGN_NOTE,
    ])


BOOT_SAMPLES = 2000
BOOT_SEED = 20261118


def metric_groups(results, key, name):
    """Each thrower's drive values of one metric, {code: array}; for the Top-Down Angle each
    drive is wrapped to lie within 180 deg of its thrower's wrapped average, and each thrower's
    values are placed beside the others (the thrower average wrapped around the group's), as
    the workbook's formulas do."""
    def center(x):
        c = np.degrees(np.arctan2(np.sin(np.radians(x)).mean(), np.cos(np.radians(x)).mean()))
        return c + wrap_deg(x - c).mean()

    groups = {}
    for code, r in results.items():
        x = np.array([v for t in r["trials"].values() if not isinstance(t, str)
                      for v in [key_frame_value(t, key, name)] if isinstance(v, (int, float))])
        if len(x):
            groups[code] = x
    if name == TOP_DOWN and groups:
        means = {c: center(x) for c, x in groups.items()}
        ga = center(np.array(list(means.values())))
        groups = {c: ga + wrap_deg(means[c] - ga) + wrap_deg(x - means[c])
                  for c, x in groups.items()}
    return groups


def wrap_deg(x):
    return (np.asarray(x, float) + 180.0) % 360.0 - 180.0


def icc1(groups):
    """One-way random-effects ICC(1) with unequal group sizes (k0)."""
    n = np.array([len(x) for x in groups])
    g, big_n = len(groups), n.sum()
    grand = np.concatenate(groups).mean()
    msb = sum(len(x) * (x.mean() - grand) ** 2 for x in groups) / (g - 1)
    msw = sum(((x - x.mean()) ** 2).sum() for x in groups) / (big_n - g)
    k0 = (big_n - (n ** 2).sum() / big_n) / (g - 1)
    return (msb - msw) / (msb + (k0 - 1) * msw)


def icc_fixed_values(results):
    """Per metric row: (thrower-resampled 95% interval of ICC(1) as text, Brown-Forsythe p,
    code of the thrower with the largest within-thrower sum of squares)."""
    rng = np.random.default_rng(BOOT_SEED)
    out = {}
    for i, (_, metric, _, key, name) in enumerate(METRICS):
        if metric == "Plant Foot Full Brace":
            continue
        groups = metric_groups(results, key, name)
        codes, arrays = list(groups), list(groups.values())
        draws = []
        for _ in range(BOOT_SAMPLES):
            pick = rng.integers(0, len(arrays), len(arrays))
            draws.append(icc1([arrays[k] for k in pick]))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        spread = [x - np.median(x) for x in arrays]
        p = float(stats.levene(*spread, center="median").pvalue)
        ss = [((x - x.mean()) ** 2).sum() for x in arrays]
        out[FIRST_ROW + i] = (f"{lo:.2f} to {hi:.2f}", p, codes[int(np.argmax(ss))])
    return out


def small_k_example(results):
    """Example of ICC(1,k) for the smallest drive count behind a thrower average."""
    best = None
    for _, metric, _, key, name in METRICS:
        if metric == "Plant Foot Full Brace":
            continue
        groups = metric_groups(results, key, name)
        k = min(len(x) for x in groups.values())
        if best is None or k < best[0]:
            code = min(groups, key=lambda c: len(groups[c]))
            best = (k, icc1(list(groups.values())), metric, results[code]["name"])
    k, rho, metric, who = best
    return (f"e.g. {who}'s {metric} average over {k} drives: "
            f"{k * rho / (1 + (k - 1) * rho):.2f}")


def session_sheet(ws, results, first="T9", second="T12"):
    """One thrower recorded on two days: session averages, their difference, and how that
    difference compares with trial-to-trial noise (Welch t-test, uncorrected and with Holm's
    correction across the metrics), with the thrower's own scatter and with the spread between
    throwers. Read live from the two key frame sheets and the master."""
    names = results[first]["name"], results[second]["name"]
    header(ws, ["Phase", "Metric of Interest", "Units", "Sign Convention",
                f"{names[0]} Average", f"{names[1]} Average",
                f"Difference ({names[1]} - {names[0]})",
                "Critical Difference (Welch t-Test, 5%)",
                "95% Confidence Interval of the Difference",
                "Smallest Difference Detectable With 80% Power", "Welch p-Value",
                "Beyond Trial Noise? (Uncorrected)", "Holm-Adjusted p-Value",
                "Beyond Trial Noise After Holm Correction?", "Effect Size (Cohen's d)",
                "Difference / Group SD"])
    label_columns(ws)
    cols = list(range(SIGN_COL + 1, SIGN_COL + 13))
    (a_col, b_col, diff_col, crit_col, ci_col, power_col, p_col, yes_col, holm_col,
     holm_yes_col, d_col, gsd_col) = cols
    D, T = DATA_WIDTH, TEXT_WIDTH
    for col, width in zip(cols, (D, D, D, D, T, D, D, D, D, D, D, D), strict=True):
        ws.column_dimensions[get_column_letter(col)].width = width
    # Hidden helper after a blank column: Holm's factor (m - rank + 1) x p for each row.
    factor_col = gsd_col + 2
    ws.column_dimensions[get_column_letter(gsd_col + 1)].hidden = True
    ws.column_dimensions[get_column_letter(factor_col)].hidden = True
    ws.cell(1, factor_col, "Holm factor (m - rank + 1) x p (helper)")
    p_letter, f_letter = get_column_letter(p_col), get_column_letter(factor_col)
    p_rng = f"${p_letter}${FIRST_ROW}:${p_letter}${LAST_ROW}"
    f_rng = f"${f_letter}${FIRST_ROW}:${f_letter}${LAST_ROW}"
    a_sh, b_sh = (f"'{c} Key Frame Only Metrics'" for c in (first, second))
    count, average, spread = (get_column_letter(c) for c in (COUNT_COL, AVG_COL, SD_COL))
    group_sd = f"'Master Averages'!${get_column_letter(GROUP_SD_COL)}"
    for i, (_, metric, units, _, name) in enumerate(METRICS):
        row = FIRST_ROW + i
        cells = {c: ws.cell(row, c) for c in cols}
        if metric == "Plant Foot Full Brace":
            for cell in cells.values():
                cell.value = EVENT
        else:
            a, b = f"{a_sh}!${average}{row}", f"{b_sh}!${average}{row}"
            na, nb = f"{a_sh}!${count}{row}", f"{b_sh}!${count}{row}"
            sa, sb = f"{a_sh}!${spread}{row}", f"{b_sh}!${spread}{row}"
            diff_cell, crit_cell, p_cell, holm_cell = (
                f"${get_column_letter(c)}{row}" for c in (diff_col, crit_col, p_col, holm_col))
            va, vb = f"({sa}^2/{na})", f"({sb}^2/{nb})"
            welch_df = f"(({va}+{vb})^2/({va}^2/({na}-1)+{vb}^2/({nb}-1)))"
            pooled = f"SQRT((({na}-1)*{sa}^2+({nb}-1)*{sb}^2)/({na}+{nb}-2))"
            diff = f"MOD({b}-{a}+180,360)-180" if name == TOP_DOWN else f"{b}-{a}"
            cells[a_col].value = f"={a}"
            cells[b_col].value = f"={b}"
            cells[diff_col].value = f'=IFERROR({diff},"N/A")'
            cells[crit_col].value = f'=IFERROR(TINV(0.05,{welch_df})*SQRT({va}+{vb}),"N/A")'
            fmt = FORMATS[units]
            cells[ci_col].value = (f'=IFERROR(TEXT({diff_cell}-{crit_cell},"{fmt}")&" to "&'
                                   f'TEXT({diff_cell}+{crit_cell},"{fmt}"),"N/A")')
            # two-sided 5% test, 80% power: (t(0.975) + t(0.80)) x standard error
            cells[power_col].value = (f'=IFERROR((TINV(0.05,{welch_df})+TINV(0.4,{welch_df}))'
                                      f'*SQRT({va}+{vb}),"N/A")')
            cells[p_col].value = (f'=IFERROR(TDIST(ABS({diff_cell})/SQRT({va}+{vb}),'
                                  f'{welch_df},2),"N/A")')
            cells[yes_col].value = (f'=IF(AND(ISNUMBER({diff_cell}),ISNUMBER({crit_cell})),'
                                    f'IF(ABS({diff_cell})>{crit_cell},"Yes","No"),"N/A")')
            ws.cell(row, factor_col, f'=IF(ISNUMBER({p_cell}),(COUNT({p_rng})'
                                     f'-COUNTIF({p_rng},"<"&{p_cell}))*{p_cell},"")')
            cells[holm_col].value = (f'=IF(ISNUMBER({p_cell}),MIN(1,_xlfn.MAXIFS({f_rng},'
                                     f'{p_rng},"<="&{p_cell})),"N/A")')
            cells[holm_yes_col].value = (f'=IF(ISNUMBER({holm_cell}),'
                                         f'IF({holm_cell}<0.05,"Yes","No"),"N/A")')
            cells[d_col].value = f'=IFERROR({diff_cell}/{pooled},"N/A")'
            cells[gsd_col].value = f'=IFERROR({diff_cell}/{group_sd}{row},"N/A")'
        for c, cell in cells.items():
            fmt = {p_col: "0.0000", holm_col: "0.0000"}.get(
                c, FORMATS[units] if c <= power_col else "0.00")
            style(cell, top=phase_top(i), fmt=fmt)
    notes(ws, LAST_ROW + 2, [
        f"{names[0]} and {names[1]} are the same thrower recorded on two days. Averages are "
        "read live from the Average columns of the two key frame sheets; the difference is the "
        "second session minus the first (for the Top-Down Angle, the short way round across "
        "+-180).",
        "Critical Difference (Welch t-Test, 5%) = t x square root of (SD1^2 / n1 + SD2^2 / "
        "n2), with each session's Standard Deviation and Count and t the two-sided 5% value "
        "of Student's t on the Welch-Satterthwaite degrees of freedom (Excel's TINV and TDIST "
        "round them down to a whole number). It is the smallest difference between the two "
        "session averages that drive-to-drive scatter alone would produce less than 5% of the "
        "time. It is not the minimal detectable change of measurement studies (1.96 x square "
        "root of 2 x SEM, for one person's single score), which needs several people measured "
        "twice.",
        "95% Confidence Interval of the Difference = difference +- Critical Difference: the "
        "range of day-to-day shifts consistent with these drives. Smallest Difference "
        "Detectable With 80% Power = (two-sided 5% t + one-sided 20% t) x standard error of "
        "the difference: a true shift this large would be found (uncorrected Yes) 4 times in "
        "5. So a No does not show that the sessions agree: a shift smaller than about that "
        "size cannot be ruled out, and after Holm's correction the detectable shift is "
        "larger still.",
        "Welch p-Value: the two-sided p-value of the Welch t-test of the two session averages. "
        "Beyond Trial Noise? (Uncorrected) reads Yes when p < 0.05 (equivalently, the "
        "difference exceeds the Critical Difference). With 26 metrics tested, about 1 Yes is "
        "expected by chance alone.",
        "Holm-Adjusted p-Value: Holm's step-down correction across the 26 metrics (p-values "
        "ranked smallest first; the k-th smallest is multiplied by 26 - k + 1, and each "
        "adjusted value is at least the one before it, capped at 1). Beyond Trial Noise After "
        "Holm Correction? reads Yes when it is below 0.05; this keeps the chance of any false "
        "Yes across all 26 metrics below 5%. Ties share a rank.",
        "Effect Size (Cohen's d) = difference / pooled within-session SD: the difference in "
        "units of this thrower's own drive-to-drive scatter (about 0.2 small, 0.5 medium, 0.8 "
        "large by Cohen's conventions).",
        "Difference / Group SD = difference / Group SD on the Master Averages sheet (the SD of "
        "the thrower averages; 13 throwers, 12 on the plant step and drive line rows): how "
        "large the day-to-day change (Thrower 9 to Thrower 12) is compared with how far throwers "
        "sit apart. This participant is among the most consistent throwers (Consistency "
        "Ratios sheet), so throwers with more drive-to-drive scatter may shift more between "
        "days.",
        "Metrics measured against the drive line (Shoulder Line to Drive Line Angle, Spine "
        "Tilt Along the Drive Line, the plant foot and wrist offsets) also depend on the "
        "direction of each session's run-up, so a shift in them can reflect the setup as well "
        "as the throw.",
        "Limits: one thrower and two sessions. The comparison shows whether this thrower's "
        "averages shifted between days beyond what trial-to-trial scatter explains (technique "
        "change, setup or calibration differences, or both, which these data cannot separate), "
        "but it is not a test-retest reliability estimate for throwers in general; that needs "
        "several throwers recorded on two days.",
        "Plant Foot Full Brace is an event time within each recording, so it is not compared.",
        SIGN_NOTE,
    ])


def sensitivity_sheet(ws, results, last_cols):
    """Thrower averages with the out-of-sequence drives left out (drives whose Throw in Proper
    Sequence? cell starts "No,"), their difference from the all-drives averages, and that
    difference in units of the scatter expected from leaving out that many drives at random.
    Read live from the key frame sheets."""
    n_thr = len(results)
    labels = (["Phase", "Metric of Interest", "Units", "Sign Convention"]
              + [r["name"] for r in results.values()])
    first_col = SIGN_COL + 1
    t1 = table_title(ws, 1, "Averages Without Out-of-Sequence Drives", labels)
    kept_row = t1 + len(METRICS)
    t2 = table_title(ws, kept_row + 2, "Difference: All-Drives Average - Average Without "
                     "Out-of-Sequence Drives", labels)
    t3 = table_title(ws, t2 + len(METRICS) + 1, "Difference in Units of Expected Noise "
                     "(difference / its standard error if the same number of drives were "
                     "left out at random)", labels)
    for top in (t1, t2, t3):
        label_columns(ws, top)
    ws.freeze_panes = ws.cell(t1, first_col)
    trial = get_column_letter(TRIAL_COL)
    style(ws.cell(kept_row, 2, "Drives Kept (n), top table"), align=WRAP)
    style(ws.cell(kept_row, 3, "Trials"), align=CENTER)
    style(ws.cell(kept_row, SIGN_COL))
    # Hidden helpers after a blank column: drives kept per thrower and metric, on the top
    # table's rows (blank text when the thrower has no value for the metric).
    k_first = first_col + n_thr + 1
    ws.column_dimensions[get_column_letter(k_first - 1)].hidden = True
    count, spread = get_column_letter(COUNT_COL), get_column_letter(SD_COL)
    for j, code in enumerate(results):
        col = first_col + j
        ws.column_dimensions[get_column_letter(col)].width = DATA_WIDTH
        ws.cell(1, k_first + j, f"{code} drives kept (helper)")
        ws.column_dimensions[get_column_letter(k_first + j)].hidden = True
        sheet = f"'{code} Key Frame Only Metrics'"
        last = last_cols[code]
        seq = f"{sheet}!${trial}${SEQ_ROW}:${last}${SEQ_ROW}"
        kept = f'(LEFT({seq},3)<>"No,")'
        for i, (_, metric, units, _, name) in enumerate(METRICS):
            src = FIRST_ROW + i
            rng = f"{sheet}!${trial}{src}:${last}{src}"
            every = f"{sheet}!${get_column_letter(AVG_COL)}{src}"
            n_all, sd = f"{sheet}!${count}{src}", f"{sheet}!${spread}{src}"
            cell, diff, noise = (ws.cell(top + i, col) for top in (t1, t2, t3))
            if metric == "Plant Foot Full Brace":
                cell.value = diff.value = noise.value = EVENT
            else:
                keep = f"{kept}*ISNUMBER({rng})"
                k = ws.cell(t1 + i, k_first + j,
                            f'=IF(ISNUMBER({every}),SUMPRODUCT({keep}),"")').coordinate
                if name == TOP_DOWN:
                    mean = (f"MOD({every}+AVERAGE(IF({keep},MOD({rng}-{every}+180,360)-180))"
                            f"+180,360)-180")
                    gap = f"MOD({every}-{cell.coordinate}+180,360)-180"
                else:
                    mean = f"AVERAGE(IF({keep},{rng}))"
                    gap = f"{every}-{cell.coordinate}"
                cell.value = ArrayFormula(cell.coordinate, f'=IF(ISNUMBER({every}),IFERROR('
                                                           f'{mean},"All Out of Sequence"),'
                                                           f'{every})')
                diff.value = (f"=IF(AND(ISNUMBER({every}),ISNUMBER({cell.coordinate})),{gap},"
                              f"{cell.coordinate})")
                d = diff.coordinate
                noise.value = (f'=IF(ISNUMBER({d}),IF({k}={n_all},"None Left Out",IFERROR('
                               f'{d}/({sd}*SQRT(({n_all}-{k})/({n_all}*{k}))),"N/A")),{d})')
            style(cell, top=phase_top(i), fmt=FORMATS[units])
            style(diff, top=phase_top(i), fmt=FORMATS[units])
            style(noise, top=phase_top(i), fmt="0.00")
        n = ws.cell(kept_row, col, f"=SUMPRODUCT({kept}*ISNUMBER({sheet}!${trial}{LAST_ROW}"
                                   f":${last}{LAST_ROW}))")
        style(n, fmt="0")
    mark_cells(ws, results, (t1, t2, t3), first_col)
    a, z = get_column_letter(first_col), get_column_letter(first_col + n_thr - 1)
    span = len(METRICS) - 1
    ws.conditional_formatting.add(
        f"{a}{t3}:{z}{t3 + span}",
        FormulaRule(formula=[f"IF(ISNUMBER({a}{t3}),ABS({a}{t3})>{NOISE_Z},FALSE)"],
                    fill=BLUE_FILL))
    k_cell = f"{get_column_letter(k_first)}{t1}"
    for top in (t1, t2, t3):
        ws.conditional_formatting.add(
            f"{a}{top}:{z}{top + span}",
            FormulaRule(formula=[f"IF(ISNUMBER({k_cell}),{k_cell}<{MIN_KEPT},FALSE)"],
                        fill=GREY_FILL))
    notes(ws, t3 + len(METRICS) + 1, [
        "Top table: each thrower's average with the out-of-sequence drives left out, i.e. the "
        "drives whose Throw in Proper Sequence? cell on the key frame sheet starts with \"No,\" "
        "(power pocket before plant, key frames on the same frame, and so on). Drives judged "
        "Yes, standstill drives (not judged; no plant step) and a drive whose reach back was a "
        "bad recording are kept; bad trials are excluded as everywhere else. Read live from "
        "the key frame sheets; for the Top-Down Angle the values are wrapped around the "
        "thrower's all-drives average first, as for the other Top-Down statistics.",
        "All Out of Sequence: every drive with a value for that metric was out of sequence, so "
        "there is no average without them (the thrower's drives are consistently out of the "
        "proper order). Other text (N/A, NA - Standstill Drive) passes through from the key "
        "frame sheet.",
        "Drives Kept (n): the drives kept for the top table, counted on the Release wrist "
        "height row; metrics that use fewer trials (plant step metrics for throwers without a "
        "valid plant on some drives, a bad reach back recording) keep fewer. The counts per "
        "metric are in hidden helper columns to the right.",
        "Middle table: the all-drives average (the key frame sheet's Average, as on the "
        "Master Averages sheet) minus the average without out-of-sequence drives, in the "
        "metric's units (the short way round for the Top-Down Angle). 0 = leaving the "
        "out-of-sequence drives out changes nothing.",
        "Bottom table: the middle table's difference divided by its standard error if the "
        "same number of drives had been left out at random: thrower SD x square root of "
        "((n - k) / (n x k)), with n the thrower's drives (Count) and k the drives kept. "
        f"Values beyond +-{NOISE_Z} (light blue) are larger than drive-to-drive scatter "
        "would usually produce (about 1 cell in 20 by chance alone), so there the out-of-"
        "sequence drives differ from the rest and the all-drives average mixes two kinds of "
        "drive. Values within +-2 are not evidence of a difference, however large the raw "
        "difference looks. None Left Out: no drive was out of sequence. Compare throwers "
        "here, not by the raw size of the middle table.",
        f"Grey (all three tables): fewer than {MIN_KEPT} drives kept for that metric, so the "
        "top table's \"average\" rests on very few drives (Throwers 4 and 10 keep 1, Thrower 7 keeps 4), "
        "and its difference from the all-drives average mostly measures how unusual those "
        "few drives are, not a sequence effect.",
        "Light orange fill with a comment (red corner): at least half of the thrower's drives "
        "for that metric are flagged read-with-caution on the key frame sheet; comments "
        "without the fill note drives at the 0 deg elbow floor or a value built from fewer "
        f"than {FEW_DRIVES} drives.",
        "Plant Foot Full Brace is an event time within each recording, so it is not averaged.",
        SIGN_NOTE,
    ])


def main(pickle_path, out):
    with open(pickle_path, "rb") as fh:
        results = pickle.load(fh)
    wb = Workbook()
    master = wb.active
    master.title = "Master Averages"
    last_cols = {}
    for code, r in results.items():
        last_cols[code] = key_frame_sheet(wb.create_sheet(f"{code} Key Frame Only Metrics"),
                                          code, r["trials"])
        raw_sheet(wb.create_sheet(f"{code} Raw Data"), code, r["trials"])
    master_sheet(master, results, last_cols)
    zscore_sheet(wb.create_sheet("Z-Scores", index=1), results)
    consistency_sheet(wb.create_sheet("Consistency Ratios", index=2), results)
    icc_sheet(wb.create_sheet("Variance Share (ICC)", index=3), results)
    session_sheet(wb.create_sheet("Two-Session Repeatability", index=4), results)
    sensitivity_sheet(wb.create_sheet("Sequence Sensitivity", index=5), results, last_cols)
    wb.save(out)
    print("sheets:", len(wb.sheetnames))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

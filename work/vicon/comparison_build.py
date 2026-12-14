"""Build the OpenCap vs Vicon comparison workbook.

Sheets:
  Read Me              what the workbook holds and how each value is defined
  Key Frames           every metric at every key frame, both systems, one row per value;
                       differences and the helper columns the other sheets add up are formulas
  Agreement Aligned    bias, limits of agreement, MAE, RMSE, ICC(A,1) per metric and key frame,
                       both throwers pooled, Vicon in OpenCap's frame (body tracking only)
  Agreement Own Frame  the same with Vicon in its own frame (adds floor and vertical)
  <Name> Agreement     the same two sheets for one thrower's drives
  T3 vs T6          the two throwers' means per system, their difference in each system,
                       and whether OpenCap shows the gap Vicon shows
  Whole Swing          reach back to release: mean and RMS difference and correlation per metric
  Sync and QA          every Vicon trial: sync to its OpenCap drive, labeling and gap checks
  Vicon Trial Review   every Vicon trial: in the comparison or not, marker frames dropped
  Sensitivity sheets   (orange, optional) a second Vicon processing of the same drives

Usage: python -I comparison_build.py RESULTS.json QA_T3.json QA_T6.json EXCLUSIONS.json
           OUT.xlsx [--processing TEXT] [--sensitivity RESULTS.json
           --sensitivity-label TEXT]
"""
import argparse
import json
from pathlib import Path

from openpyxl import Workbook
from openpyxl.comments import Comment
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter as col
from openpyxl.worksheet.datavalidation import DataValidation

FONT = Font(name="Times New Roman", size=12)
BOLD = Font(name="Times New Roman", size=12, bold=True)
TITLE = Font(name="Times New Roman", size=14, bold=True)
GREY_FONT = Font(name="Times New Roman", size=12, color="808080")
WRAP = Alignment(vertical="top", wrap_text=True)
CENTER = Alignment(horizontal="center", vertical="center", wrap_text=True)
HEAD_FILL = PatternFill(start_color="D9D9D9", end_color="D9D9D9", fill_type="solid")
HELPER_FILL = PatternFill(start_color="F2F2F2", end_color="F2F2F2", fill_type="solid")
EXCLUDED_FILL = PatternFill(start_color="FFF2CC", end_color="FFF2CC", fill_type="solid")
THIN = Side(style="thin", color="A6A6A6")
BOX = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)

KEY_FRAMES = ("reach back", "plant", "power pocket", "release")
KEY_LABEL = {"reach back": "Reach Back", "plant": "Plant", "power pocket": "Power Pocket",
             "release": "Release", "plant step": "Plant Step"}
THROWERS = ("T3", "T6")
THROWER_NAME = {"T3": "T3", "T6": "T6"}
FIRST = 2                                   # first data row under the header


def units(metric):
    return "m" if "(m)" in metric else "deg"


def fmt(metric):
    return "0.000" if "(m)" in metric else "0.0"


def header(ws, names, widths, row=1, fill=HEAD_FILL):
    for c, (name, width) in enumerate(zip(names, widths, strict=True), 1):
        cell = ws.cell(row, c, name)
        cell.font, cell.alignment, cell.fill, cell.border = BOLD, CENTER, fill, BOX
        ws.column_dimensions[col(c)].width = width
    ws.row_dimensions[row].height = 48


def put(ws, row, c, value, number_format=None, font=FONT, align=None):
    cell = ws.cell(row, c, value)
    cell.font, cell.border = font, BOX
    cell.alignment = align or Alignment(vertical="top", wrap_text=isinstance(value, str))
    if number_format:
        cell.number_format = number_format
    return cell


# ------------------------------------------------------------------ Key Frames
KF_COLS = ["Thrower", "Drive", "Key Frame", "Metric", "Units", "OpenCap Time (s)",
           "Vicon Time (s)", "OpenCap", "Vicon (Own Frame)", "Vicon (Aligned)",
           "Difference, Own Frame (OpenCap - Vicon)", "Difference, Aligned (OpenCap - Vicon)",
           "Vicon IK Fit at the Instant (mm)", "Vicon Markers Filled from the Skeleton",
           "Include in Statistics", "Note"]
KF_WIDTHS = [9, 7, 13, 44, 7, 10, 10, 10, 10, 10, 13, 13, 11, 13, 11, 40]
# helper columns: per frame of reference: counted, d, d^2, |d|, OpenCap + Vicon, its square
HELPERS = ["Counted", "Diff", "Diff Squared", "Abs Diff", "Sum of Both", "Sum Squared"]
OWN_H = len(KF_COLS) + 2                    # one blank column, then the helpers
T4_H = OWN_H + len(HELPERS)
# between-thrower helpers, on the Own Frame rows that count: each system's value and its square
BT_HELPERS = ["OpenCap (Counted)", "OpenCap Squared", "Vicon Own (Counted)", "Vicon Own Squared"]
BT_H = T4_H + len(HELPERS)


def key_frames_sheet(wb, results, name="Key Frames"):
    ws = wb.create_sheet(name)
    header(ws, KF_COLS, KF_WIDTHS)
    for i, name in enumerate(HELPERS):
        for start, tag in ((OWN_H, "Own"), (T4_H, "Aligned")):
            c = start + i
            cell = ws.cell(1, c, f"{name} ({tag})")
            cell.font, cell.alignment, cell.fill, cell.border = BOLD, CENTER, HELPER_FILL, BOX
            ws.column_dimensions[col(c)].width = 10
    for i, name in enumerate(BT_HELPERS):
        cell = ws.cell(1, BT_H + i, name)
        cell.font, cell.alignment, cell.fill, cell.border = BOLD, CENTER, HELPER_FILL, BOX
        ws.column_dimensions[col(BT_H + i)].width = 10
    ws.column_dimensions[col(OWN_H - 1)].width = 3
    ws.cell(1, OWN_H).comment = Comment(
        "Helper columns, filled by formula: the Agreement sheets add these up. A row counts "
        "when Include is Yes and both values exist; otherwise its helpers are 0.", "Author")
    row = FIRST
    for res in results:
        include = "Yes" if res["include"] else "No"
        rows = [dict(r, key_frame=r["key_frame"]) for r in res["rows"]]
        rows += [dict(r, key_frame="plant step", time=None, vicon_time=None, vicon_ik_rms=None,
                      filled="") for r in res["plant_step"]]
        for r in rows:
            m = r["metric"]
            values = [res["thrower"], res["drive"], KEY_LABEL[r["key_frame"]], m, units(m),
                      r.get("time"), r.get("vicon_time"), r["opencap"], r["vicon_own"],
                      r["vicon_aligned"]]
            for c, v in enumerate(values, 1):
                nf = "0.000" if c in (6, 7) else fmt(m) if c >= 8 else None
                put(ws, row, c, v, nf)
            oc, own, al = (f"{col(c)}{row}" for c in (8, 9, 10))
            put(ws, row, 11, f'=IF(AND(ISNUMBER({oc}),ISNUMBER({own})),{oc}-{own},"")', fmt(m))
            put(ws, row, 12, f'=IF(AND(ISNUMBER({oc}),ISNUMBER({al})),{oc}-{al},"")', fmt(m))
            fit = r.get("vicon_ik_rms")
            put(ws, row, 13, None if fit is None else round(fit * 1000, 1), "0")
            put(ws, row, 14, r.get("filled") or "")
            put(ws, row, 15, include, align=CENTER)
            put(ws, row, 16, res["note"] if not res["include"] else r.get("note", ""))
            if not res["include"]:
                for c in range(1, 17):
                    ws.cell(row, c).fill = EXCLUDED_FILL
            for start, dcol, vcol in ((OWN_H, 11, own), (T4_H, 12, al)):
                d = f"{col(dcol)}{row}"
                n = f"{col(start)}{row}"
                formulas = [f'=IF(AND($O{row}="Yes",ISNUMBER({d})),1,0)',
                            f"=IF({n}=1,{d},0)", f"={col(start + 1)}{row}^2",
                            f"=ABS({col(start + 1)}{row})",
                            f"=IF({n}=1,{oc}+{vcol},0)", f"={col(start + 4)}{row}^2"]
                for k, f in enumerate(formulas):
                    cell = put(ws, row, start + k, f, "0" if k == 0 else "0.0000")
                    cell.fill = HELPER_FILL
            n = f"{col(OWN_H)}{row}"
            formulas = [f"=IF({n}=1,{oc},0)", f"={col(BT_H)}{row}^2",
                        f"=IF({n}=1,{own},0)", f"={col(BT_H + 2)}{row}^2"]
            for k, f in enumerate(formulas):
                put(ws, row, BT_H + k, f, "0.0000").fill = HELPER_FILL
            row += 1
    dv = DataValidation(type="list", formula1='"Yes,No"', allow_blank=False)
    ws.add_data_validation(dv)
    dv.add(f"O{FIRST}:O{row - 1}")
    ws.freeze_panes = "E2"
    ws.auto_filter.ref = f"A1:{col(len(KF_COLS))}{row - 1}"
    return row - 1


# ------------------------------------------------------------------ Agreement
AG_COLS = ["Metric", "Key Frame", "Units", "Drives (n)", "Throwers", "Bias (Mean Difference)",
           "SD of Differences", "Limit of Agreement, Lower", "Limit of Agreement, Upper",
           "Mean Absolute Difference", "RMS Difference", "ICC(A,1)",
           "Within-Thrower SD", "Between-Thrower SD", "Total SD (Repeated Drives)",
           "Limit of Agreement, Lower (Repeated Drives)",
           "Limit of Agreement, Upper (Repeated Drives)"]
AG_WIDTHS = [44, 13, 7, 8, 9, 11, 11, 11, 11, 11, 11, 9, 11, 11, 11, 13, 13]


def agreement_sheet(wb, name, helper_start, metrics, last, kf_name="Key Frames", thrower=None):
    """One row per metric and key frame; every statistic a formula over the key frame sheet.
    thrower: a code from THROWERS to use that thrower's drives only (the repeated-drives
    columns then stay blank); None pools both."""
    ws = wb.create_sheet(name)
    header(ws, AG_COLS, AG_WIDTHS)
    # per-thrower helpers right of the table: n, sum of d, sum of d^2 for each thrower
    hstart = len(AG_COLS) + 2
    ws.column_dimensions[col(hstart - 1)].width = 3
    hnames = []
    for code in THROWERS:
        hnames += [f"n ({code})", f"Sum Diff ({code})", f"Sum Diff Squared ({code})"]
    for i, h in enumerate(hnames):
        cell = ws.cell(1, hstart + i, h)
        cell.font, cell.alignment, cell.fill, cell.border = BOLD, CENTER, HELPER_FILL, BOX
        ws.column_dimensions[col(hstart + i)].width = 10
    ws.cell(1, hstart).comment = Comment(
        "Per-thrower helpers for the repeated-drives limits of agreement (Bland & Altman "
        "2007, one-way analysis of variance of the differences by thrower). The thrower code "
        "is read from the header in parentheses.", "Author")

    kf = f"'{kf_name}'!"
    rng = {k: f"{kf}${col(c)}${FIRST}:${col(c)}${last}"
           for k, c in (("thrower", 1), ("kf", 3), ("metric", 4))}
    h = {k: f"{kf}${col(helper_start + i)}${FIRST}:${col(helper_start + i)}${last}"
         for i, k in enumerate(("n", "d", "d2", "ad", "s", "s2"))}
    row = FIRST
    for metric, key in metrics:
        r = row
        cond = f'{rng["metric"]},$A{r},{rng["kf"]},$B{r}'
        if thrower:
            cond += f',{rng["thrower"]},"{thrower}"'
        put(ws, r, 1, metric)
        put(ws, r, 2, KEY_LABEL[key])
        put(ws, r, 3, units(metric))
        f = fmt(metric)
        n, bias, sd = f"$D{r}", f"$F{r}", f"$G{r}"
        sumifs = {k: f"SUMIFS({h[k]},{cond})" for k in h}
        put(ws, r, 4, f"={sumifs['n']}", "0")
        thrower_n = [f"{col(hstart + 3 * i)}{r}" for i in range(len(THROWERS))]
        put(ws, r, 5, "=" + "+".join(f"({t}>0)" for t in thrower_n), "0")
        put(ws, r, 6, f'=IF({n}>0,{sumifs["d"]}/{n},"")', f)
        put(ws, r, 7, f'=IF({n}>1,SQRT(MAX(0,({sumifs["d2"]}-{n}*{bias}^2)/({n}-1))),"")', f)
        put(ws, r, 8, f'=IF(ISNUMBER({sd}),{bias}-1.96*{sd},"")', f)
        put(ws, r, 9, f'=IF(ISNUMBER({sd}),{bias}+1.96*{sd},"")', f)
        put(ws, r, 10, f'=IF({n}>0,{sumifs["ad"]}/{n},"")', f)
        put(ws, r, 11, f'=IF({n}>0,SQRT({sumifs["d2"]}/{n}),"")', f)
        var_s = f'(({sumifs["s2"]})-({sumifs["s"]})^2/{n})/({n}-1)'
        var_d = f"{sd}^2"
        put(ws, r, 12, f'=IF({n}>2,({var_s}-{var_d})/({var_s}+{var_d}+2*{bias}^2'
                       f'-2*{var_d}/{n}),"")', "0.00")
        # repeated drives (Bland & Altman 2007): within- and between-thrower variance
        g = f"$E{r}"
        ss_w, msb = [], []
        k_terms = []
        for i, code in enumerate(THROWERS):
            nc, sc, qc = (f"{col(hstart + 3 * i + j)}{r}" for j in range(3))
            hcond = f'{cond},{rng["thrower"]},"{code}"'
            put(ws, r, hstart + 3 * i, f"=SUMIFS({h['n']},{hcond})", "0").fill = HELPER_FILL
            put(ws, r, hstart + 3 * i + 1, f"=SUMIFS({h['d']},{hcond})", "0.0000").fill = \
                HELPER_FILL
            put(ws, r, hstart + 3 * i + 2, f"=SUMIFS({h['d2']},{hcond})", "0.0000").fill = \
                HELPER_FILL
            ss_w.append(f"IF({nc}>0,{qc}-{sc}^2/{nc},0)")
            msb.append(f"IF({nc}>0,{nc}*({sc}/{nc}-{bias})^2,0)")
            k_terms.append(f"{nc}^2")
        msw = f"(({'+'.join(ss_w)})/({n}-{g}))"
        msb_ = f"(({'+'.join(msb)})/({g}-1))"
        k = f"(({n}^2-({'+'.join(k_terms)}))/(({g}-1)*{n}))"
        ok = f"AND({g}>1,{n}>{g})"
        put(ws, r, 13, f'=IF({ok},SQRT({msw}),"")', f)
        put(ws, r, 14, f'=IF({ok},SQRT(MAX(0,({msb_}-{msw})/{k})),"")', f)
        put(ws, r, 15, f'=IF({ok},SQRT(M{r}^2+N{r}^2),"")', f)
        put(ws, r, 16, f'=IF(ISNUMBER(O{r}),{bias}-1.96*O{r},"")', f)
        put(ws, r, 17, f'=IF(ISNUMBER(O{r}),{bias}+1.96*O{r},"")', f)
        row += 1
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{col(len(AG_COLS))}{row - 1}"
    notes = [
        "Differences are OpenCap minus Vicon (Vicon is the reference), in the metric's units, "
        "over the Key Frames rows with Include = Yes and both values present.",
        "Limits of agreement: bias +- 1.96 x SD of differences, treating every drive as "
        "independent. ICC(A,1): two-way, absolute agreement, single measurement (McGraw & "
        "Wong 1996), computed from the drive-level sums and differences; it needs 3 or more "
        "drives and depends on how much the drives differ from one another.",
        "Repeated drives: the within- and between-thrower SDs come from a one-way analysis "
        "of variance of the differences by thrower (Bland & Altman 2007, true value varying); "
        "they need drives from both throwers. With two throwers the between-thrower SD rests "
        "on one degree of freedom.",
        "A blank cell means too few drives for that statistic.",
    ]
    if thrower:
        notes[2] = (f"{THROWER_NAME[thrower]}'s drives only. The repeated-drives columns "
                    "(Within-, Between-Thrower and Total SD and their limits) need both "
                    "throwers and stay blank here; the pooled Agreement sheets have them.")
    r0 = row + 1
    for i, text in enumerate(notes):
        ws.merge_cells(start_row=r0 + i, start_column=1, end_row=r0 + i, end_column=9)
        c = ws.cell(r0 + i, 1, text)
        c.font, c.alignment = FONT, WRAP
        ws.row_dimensions[r0 + i].height = 48
    return ws


# ------------------------------------------------------------------ T3 vs T6
BT_COLS = ["Metric", "Key Frame", "Units", "Drives, T3 (n)", "Drives, T6 (n)",
           "Vicon Mean, T3", "Vicon SD, T3", "Vicon Mean, T6", "Vicon SD, T6",
           "Vicon Difference (T6 - T3)", "Vicon Welch p",
           "OpenCap Mean, T3", "OpenCap SD, T3", "OpenCap Mean, T6", "OpenCap SD, T6",
           "OpenCap Difference (T6 - T3)", "OpenCap Welch p",
           "Difference of Differences (OpenCap - Vicon)", "Same Direction"]
BT_WIDTHS = [44, 13, 7, 8, 8, 10, 10, 10, 10, 12, 9, 10, 10, 10, 10, 12, 9, 14, 10]


def between_throwers_sheet(wb, metrics, last, kf_name="Key Frames"):
    """T3 vs T6 per metric and key frame, Vicon (Own Frame) and OpenCap, over the same
    counted drives as the Own Frame agreement."""
    ws = wb.create_sheet("T3 vs T6")
    header(ws, BT_COLS, BT_WIDTHS)
    kf = f"'{kf_name}'!"

    def rng(c):
        return f"{kf}${col(c)}${FIRST}:${col(c)}${last}"

    thrower, kfr, metric, counted = rng(1), rng(3), rng(4), rng(OWN_H)
    sums = {k: rng(BT_H + i) for i, k in enumerate(("oc", "oc2", "vi", "vi2"))}
    row = FIRST
    for m, key in metrics:
        r = row
        f = fmt(m)
        put(ws, r, 1, m)
        put(ws, r, 2, KEY_LABEL[key])
        put(ws, r, 3, units(m))
        n = {}
        for code, c in (("T3", 4), ("T6", 5)):
            cond = f'{metric},$A{r},{kfr},$B{r},{thrower},"{code}"'
            put(ws, r, c, f"=SUMIFS({counted},{cond})", "0")
            n[code] = (f"$D{r}" if code == "T3" else f"$E{r}", cond)
        # mean and SD columns: (system, thrower) -> (mean col, sd col)
        layout = {("vi", "T3"): (6, 7), ("vi", "T6"): (8, 9),
                  ("oc", "T3"): (12, 13), ("oc", "T6"): (14, 15)}
        for (sysk, code), (mc, sc) in layout.items():
            nn, cond = n[code]
            s1, s2 = f"SUMIFS({sums[sysk]},{cond})", f"SUMIFS({sums[sysk + '2']},{cond})"
            mean = f"{col(mc)}{r}"
            put(ws, r, mc, f'=IF({nn}>0,{s1}/{nn},"")', f)
            put(ws, r, sc, f'=IF({nn}>1,SQRT(MAX(0,({s2}-{nn}*{mean}^2)/({nn}-1))),"")', f)
        nj, nb = n["T3"][0], n["T6"][0]
        for dc, pc, (mj, sj, mb, sb) in ((10, 11, ("F", "G", "H", "I")),
                                        (16, 17, ("L", "M", "N", "O"))):
            mj, sj, mb, sb = (f"{x}{r}" for x in (mj, sj, mb, sb))
            put(ws, r, dc, f'=IF(AND(ISNUMBER({mj}),ISNUMBER({mb})),{mb}-{mj},"")', f)
            se2 = f"({sj}^2/{nj}+{sb}^2/{nb})"
            df = (f"{se2}^2/(({sj}^2/{nj})^2/({nj}-1)+({sb}^2/{nb})^2/({nb}-1))")
            put(ws, r, pc, f'=IF(AND(ISNUMBER({sj}),ISNUMBER({sb}),{se2}>0),'
                           f'TDIST(ABS({col(dc)}{r})/SQRT({se2}),{df},2),"")', "0.000")
        put(ws, r, 18, f'=IF(AND(ISNUMBER(J{r}),ISNUMBER(P{r})),P{r}-J{r},"")', f)
        put(ws, r, 19, f'=IF(AND(ISNUMBER(J{r}),ISNUMBER(P{r})),'
                       f'IF(SIGN(J{r})=SIGN(P{r}),"Yes","No"),"")', align=CENTER)
        row += 1
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{col(len(BT_COLS))}{row - 1}"
    notes = [
        "Vicon vs Vicon and OpenCap vs OpenCap between the two throwers, over the Key Frames "
        "rows with Include = Yes and both systems' values present (the same drives as the Own "
        "Frame agreement). Vicon values are in Vicon's own lab frame; OpenCap values are "
        "OpenCap's.",
        "Welch p: two-sided Welch t-test of the two throwers' means, treating drives as "
        "independent (TDIST rounds the Welch degrees of freedom down to a whole number). It "
        "describes these drives, not throwers in general.",
        "Difference of Differences: OpenCap's between-thrower difference minus Vicon's, "
        "equal to Thrower 6's Own Frame bias minus Thrower 3's. Near zero means OpenCap shows the same "
        "gap between the throwers that Vicon does. Same Direction: whether both systems put "
        "the same thrower higher.",
    ]
    r0 = row + 1
    for i, text in enumerate(notes):
        ws.merge_cells(start_row=r0 + i, start_column=1, end_row=r0 + i, end_column=11)
        c = ws.cell(r0 + i, 1, text)
        c.font, c.alignment = FONT, WRAP
        ws.row_dimensions[r0 + i].height = 48
    return ws


# ------------------------------------------------------------------ Whole Swing
def whole_swing_sheet(wb, results):
    ws = wb.create_sheet("Whole Swing")
    names = ["Thrower", "Drive", "Metric", "Units", "Frame of Reference", "Frames Compared",
             "Mean Difference (OpenCap - Vicon)", "RMS Difference", "Correlation (r)",
             "Include in Statistics", "Note"]
    header(ws, names, [9, 7, 44, 7, 11, 9, 13, 11, 11, 11, 40])
    row = FIRST
    for res in results:
        for s in res["swing"]:
            m = s["metric"]
            vals = [res["thrower"], res["drive"], m, units(m),
                    "Aligned" if s["frame_of_reference"] == "aligned" else "Own Frame",
                    s["n"], s["mean_diff"], s["rms_diff"], s["r"],
                    "Yes" if res["include"] else "No", "" if res["include"] else res["note"]]
            for c, v in enumerate(vals, 1):
                nf = "0" if c == 6 else fmt(m) if c in (7, 8) else "0.00" if c == 9 else None
                cell = put(ws, row, c, v, nf)
                if not res["include"]:
                    cell.fill = EXCLUDED_FILL
            row += 1
    ws.freeze_panes = "D2"
    ws.auto_filter.ref = f"A1:{col(len(names))}{row - 1}"
    r0 = row + 1
    ws.merge_cells(start_row=r0, start_column=1, end_row=r0, end_column=9)
    c = ws.cell(r0, 1, "From reach back to release on OpenCap's 60 Hz frames, Vicon resampled "
                       "at the same instants. Computed by compare.py (values, not formulas).")
    c.font, c.alignment = FONT, WRAP
    ws.row_dimensions[r0].height = 32


# ------------------------------------------------------------------ Sync and QA
def pct(x):
    return None if x is None else x


def qa_rows(code, qa):
    out = []
    for trial, q in qa["trials"].items():
        gaps = sorted((c, m) for m, c in q.get("throw_coverage", {}).items() if c < 1)
        out.append([
            code, trial, q["seconds"], q["pig_markers"], q["unlabeled"],
            q["opencap"] or "none", q.get("lag"), None if q.get("sync_rms") is None
            else q["sync_rms"] * 1000, None if q.get("runner_up") is None
            else q["runner_up"] * 1000, q.get("vertical_tilt"),
            pct(q.get("arms_reversed")), q.get("jump_frames"),
            ", ".join(f"{a}-{b}" for a, b in q.get("label_swaps", [])),
            "; ".join(f"{a}-{b}: {d} vs {s} mm" for a, b, d, s in q.get("distances_off", [])),
            "" if not q.get("throw_frames") else f"{q['throw_frames'][0]}-{q['throw_frames'][1]}",
            ", ".join(f"{m} {c:.0%}" for c, m in gaps),
        ])
    return out


def sync_qa_sheet(wb, qas):
    ws = wb.create_sheet("Sync and QA")
    names = ["Thrower", "Vicon Trial", "Length (s)", "Plug-in Gait Markers Labeled",
             "Other Trajectories", "OpenCap Drive", "Lag (s)", "Sync RMS (mm)",
             "Best Other Lag RMS (mm)", "Vertical Tilt (deg)",
             "Arms Reversed (Share of Frames)", "Jump Frames", "Likely Label Swaps",
             "Fixed Distances Off (Trial vs Static)", "Throw Window (Nexus Frames)",
             "Markers with Gaps in the Throw (Share Recorded)"]
    header(ws, names, [9, 15, 8, 10, 10, 13, 8, 9, 9, 9, 10, 8, 13, 30, 12, 40])
    formats = {3: "0.0", 7: "0.000", 8: "0", 9: "0", 10: "0.0", 11: "0%", 12: "0"}
    row = FIRST
    for code, qa in qas:
        for vals in qa_rows(code, qa):
            for c, v in enumerate(vals, 1):
                put(ws, row, c, v, formats.get(c))
            row += 1
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{col(len(names))}{row - 1}"
    notes = [
        "Lag: OpenCap time (from its first frame) = Vicon time - lag, found by fitting the "
        "matched markers with a rigid transform at every lag (sync.py). A Sync RMS near the "
        "Best Other Lag RMS means the lag is not identified.",
        "Automatic checks on the whole .c3d as saved, before opensim_setup.py drops the "
        "marker frames listed on Vicon Trial Review; each matched trial was also reviewed "
        "by eye in Nexus. Gaps count frames Nexus left empty in an automatically found "
        "throw window; Lag here uses the whole trial (T6 Drive 14's comparison stops at "
        "frame 2294).",
        "Arms reversed: share of frames whose shoulder line points against the pelvis line "
        "seen from above (left and right arm labels exchanged).",
        "Fixed distances: marker pairs whose distance anatomy fixes, trial median vs static "
        "trial, listed when off by more than 40 mm; Likely Label Swaps are pairs whose "
        "exchange brings every affected distance back.",
        "Static trials: " + "; ".join(
            f"{name}: steadiest 0.5 s at {s['window_s'][0]:.2f}-{s['window_s'][1]:.2f} s, "
            + ("all scaling markers recorded in it" if not s["missing"] else
               "missing in it: " + ", ".join(s["missing"]))
            for _, qa in qas for name, s in qa["static"].items()),
    ]
    r0 = row + 1
    for i, text in enumerate(notes):
        ws.merge_cells(start_row=r0 + i, start_column=1, end_row=r0 + i, end_column=10)
        c = ws.cell(r0 + i, 1, text)
        c.font, c.alignment = FONT, WRAP
        ws.row_dimensions[r0 + i].height = 48


# ------------------------------------------------------------------ Vicon Trial Review
def spans_text(spans):
    return ", ".join(f"{a}-{b}" if a != b else f"{a}" for a, b in spans)


def review_sheet(wb, results, qas, exclusions):
    """Every Vicon trial: whether it is in the comparison, the marker frames dropped before
    OpenSim, the last frame used, and the review note."""
    ws = wb.create_sheet("Vicon Trial Review")
    names = ["Thrower", "Vicon Trial", "OpenCap Drive", "In the Comparison",
             "Marker Frames Dropped Before OpenSim (Nexus Frames)", "Last Frame Used",
             "Vicon Values Left Blank", "Note"]
    header(ws, names, [9, 15, 13, 11, 50, 10, 34, 50])
    used = {(r["thrower"], r["drive"]): r for r in results}
    row = FIRST
    for code, qa in qas:
        for trial, q in qa["trials"].items():
            num = "".join(ch for ch in trial.split()[-1] if ch.isdigit())
            res = used.get((code, int(num))) if num else None
            ex = exclusions.get(trial, {})
            dropped = "; ".join(f"{m} {spans_text(v)}" for m, v in ex.items()
                                if not m.startswith("_"))
            omit = (res or {}).get("omit_metrics") or {}
            if res:
                note = ex.get("_note", "") or ("" if res["include"] else res["note"])
            elif q["opencap"]:
                note = "Not in the comparison."
            else:
                note = "No OpenCap drive with this number."
            vals = [code, trial, q["opencap"] or "none", "Yes" if res else "No", dropped,
                    ex.get("_last_frame"), ", ".join(omit.get("metrics", [])), note]
            for c, v in enumerate(vals, 1):
                put(ws, row, c, v, "0" if c == 6 else None,
                    align=CENTER if c == 4 else WRAP)
            row += 1
    ws.freeze_panes = "C2"
    ws.auto_filter.ref = f"A1:{col(len(names))}{row - 1}"
    r0 = row + 1
    ws.merge_cells(start_row=r0, start_column=1, end_row=r0, end_column=8)
    c = ws.cell(r0, 1, exclusions.get("_note", ""))
    c.font, c.alignment = FONT, WRAP
    ws.row_dimensions[r0].height = 64


def read_me(wb, results, processing="", sensitivity=""):
    ws = wb.active
    ws.title = "Read Me"
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 100
    ws.cell(1, 1, "OpenCap vs Vicon Agreement").font = TITLE
    included = [f"{r['thrower']} drive {r['drive']}" for r in results if r["include"]]
    pending = [f"{r['thrower']} drive {r['drive']}" for r in results if not r["include"]]
    rows = [
        ("Purpose", "How closely OpenCap's metrics agree with Vicon (Plug-in Gait markers, "
                    "the same LaiUhlrich2022 model, OpenSim inverse kinematics) at the same "
                    "instants of the same drives."),
        ("Drives in the statistics", ", ".join(included) or "none yet"),
        ("Drives pending", (", ".join(pending) + ": their values are listed (shaded) but "
                            "left out of the statistics.")
         if pending else "none"),
        ("Instants", "OpenCap's key frames, moved onto the Vicon recording by the time lag "
                     "(Sync and QA). Vicon is resampled at OpenCap's 60 Hz frame times, so "
                     "both are read at the same instant. Key frames are not re-detected in "
                     "the Vicon data."),
        ("Definitions", "Every metric uses the thesis definitions (throw_metrics.py) on both "
                        "systems: angles on each inverse-kinematics skeleton, distances from "
                        "the markers. Elbow Flexion is the model's elbow coordinate in both."),
        ("Frames of reference", "Own Frame: Vicon in its own lab frame (its own vertical and "
                                "its own drive line over the same frames); differences include "
                                "any difference between the two systems' floors. Aligned: "
                                "Vicon rotated and moved into OpenCap's frame and measured "
                                "against OpenCap's vertical and drive line; differences are "
                                "body tracking only. Joint angles are the same either way."),
        ("Sign", "Difference = OpenCap - Vicon. Vicon is the reference."),
        ("Comparisons", "Agreement Aligned and Agreement Own Frame pool both throwers' drives "
                        "(OpenCap against Vicon over every drive, with the repeated-drives "
                        "limits of agreement). T3 Agreement and T6 Agreement sheets use "
                        "one thrower's drives. T3 vs T6 compares the throwers within each "
                        "system (Vicon against Vicon, OpenCap against OpenCap) and asks "
                        "whether OpenCap shows the same gap between them that Vicon does."),
        ("Include in Statistics", "Key Frames column O. Set a row to No to drop it from every "
                                  "Agreement sheet and T3 vs T6; the formulas update."),
        ("Markers filled", "A Vicon marker missing at an instant is taken from the fitted "
                           "skeleton (a rigid-body fill), listed in Key Frames column N."),
        ("Vicon processing", processing or "See opensim_setup.py."),
        ("Sensitivity check", ("Orange tabs (Sensitivity Key Frames, Sensitivity Agreement "
                               "Aligned and Own, Processing Comparison) hold a second Vicon "
                               "processing, not the primary result: " + sensitivity)
         if sensitivity else "none"),
        ("Code", "vicon/qa.py (QA), sync.py (lag), opensim_setup.py and run_opensim.py "
                 "(scaling and IK), compare.py and comparison_run.py (values), "
                 "comparison_build.py (this workbook)."),
    ]
    for i, (k, v) in enumerate(rows, 3):
        a, b = ws.cell(i, 1, k), ws.cell(i, 2, v)
        a.font, a.alignment = BOLD, WRAP
        b.font, b.alignment = FONT, WRAP
        ws.row_dimensions[i].height = max(18, 16 * (len(v) // 95 + 1))


SENS_FILL = "F4B183"                     # orange tab: sensitivity sheets
SENS_KF, SENS_T4, SENS_OWN = ("Sensitivity Key Frames", "Sensitivity Agreement Aligned",
                              "Sensitivity Agreement Own")


def mark_sensitivity(ws, label):
    """Orange tab, title-cell comment, and a banner under the table: not the primary result."""
    ws.sheet_properties.tabColor = SENS_FILL
    ws.cell(1, 1).comment = Comment(f"SENSITIVITY CHECK, not the primary result. {label}",
                                    "Author")
    r = ws.max_row + 2
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=9)
    c = ws.cell(r, 1, f"SENSITIVITY CHECK, not the primary result. {label}")
    c.font, c.alignment = BOLD, WRAP
    c.fill = PatternFill(start_color=SENS_FILL, end_color=SENS_FILL, fill_type="solid")
    ws.row_dimensions[r].height = 36


def processing_sheet(wb, metrics, label, primary="Agreement Aligned"):
    """Primary minus sensitivity, Aligned frame: how much the Vicon processing moves each
    agreement statistic. Live links to both Agreement sheets (same row order); primary is the
    sheet holding the same drives as the sensitivity run."""
    ws = wb.create_sheet("Processing Comparison")
    ws.sheet_properties.tabColor = SENS_FILL
    names = ["Metric", "Key Frame", "Units", "Bias, Primary", "Bias, Sensitivity",
             "Bias Change", "SD, Primary", "SD, Sensitivity", "SD Change"]
    header(ws, names, [44, 13, 7, 11, 11, 11, 11, 11, 11])
    a, b = f"'{primary}'!", f"'{SENS_T4}'!"
    for i, (metric, key) in enumerate(metrics):
        r = FIRST + i
        f = fmt(metric)
        put(ws, r, 1, metric)
        put(ws, r, 2, KEY_LABEL[key])
        put(ws, r, 3, units(metric))
        put(ws, r, 4, f"={a}F{r}", f)
        put(ws, r, 5, f"={b}F{r}", f)
        put(ws, r, 6, f'=IF(AND(ISNUMBER(D{r}),ISNUMBER(E{r})),D{r}-E{r},"")', f)
        put(ws, r, 7, f"={a}G{r}", f)
        put(ws, r, 8, f"={b}G{r}", f)
        put(ws, r, 9, f'=IF(AND(ISNUMBER(G{r}),ISNUMBER(H{r})),G{r}-H{r},"")', f)
    ws.freeze_panes = "C2"
    r = FIRST + len(metrics) + 1
    ws.merge_cells(start_row=r, start_column=1, end_row=r, end_column=9)
    c = ws.cell(r, 1, f"Primary = {primary}; Sensitivity = " + SENS_T4 + " (" + label +
                "). Change = primary minus sensitivity: how much the Vicon processing alone "
                "moves each statistic.")
    c.font, c.alignment = FONT, WRAP
    ws.row_dimensions[r].height = 48


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("results")
    ap.add_argument("qa_t3")
    ap.add_argument("qa_t6")
    ap.add_argument("exclusions", help="vicon_exclusions.json")
    ap.add_argument("out")
    ap.add_argument("--processing", default="", help="how the primary Vicon run was processed")
    ap.add_argument("--sensitivity", help="results JSON of a second Vicon processing, shown on "
                    "orange sensitivity sheets")
    ap.add_argument("--sensitivity-label", default="", help="how that run was processed")
    args = ap.parse_args()
    results = json.loads(Path(args.results).read_text())
    qas = [("T3", json.loads(Path(args.qa_t3).read_text())),
           ("T6", json.loads(Path(args.qa_t6).read_text()))]
    exclusions = json.loads(Path(args.exclusions).read_text())
    wb = Workbook()
    read_me(wb, results, args.processing, args.sensitivity_label
            if args.sensitivity else "")
    last = key_frames_sheet(wb, results)
    metrics = []
    for r in results[0]["rows"]:
        if (r["metric"], r["key_frame"]) not in metrics:
            metrics.append((r["metric"], r["key_frame"]))
    names = list(dict.fromkeys(m for m, _ in metrics))
    metrics.sort(key=lambda mk: (KEY_FRAMES.index(mk[1]), names.index(mk[0])))
    metrics += [(r["metric"], "plant step") for r in results[0]["plant_step"]]
    agreement_sheet(wb, "Agreement Aligned", T4_H, metrics, last)
    agreement_sheet(wb, "Agreement Own Frame", OWN_H, metrics, last)
    for code in THROWERS:
        if any(r["thrower"] == code for r in results):
            who = THROWER_NAME[code]
            agreement_sheet(wb, f"{who} Agreement Aligned", T4_H, metrics, last, thrower=code)
            agreement_sheet(wb, f"{who} Agreement Own Frame", OWN_H, metrics, last,
                            thrower=code)
    if {r["thrower"] for r in results} >= set(THROWERS):
        between_throwers_sheet(wb, metrics, last)
    whole_swing_sheet(wb, results)
    sync_qa_sheet(wb, qas)
    review_sheet(wb, results, qas, exclusions)
    if args.sensitivity:
        sens = json.loads(Path(args.sensitivity).read_text())
        label = args.sensitivity_label
        s_last = key_frames_sheet(wb, sens, SENS_KF)
        mark_sensitivity(wb[SENS_KF], label)
        for name, start in ((SENS_T4, T4_H), (SENS_OWN, OWN_H)):
            mark_sensitivity(agreement_sheet(wb, name, start, metrics, s_last, SENS_KF), label)
        codes = {r["thrower"] for r in sens}
        primary = (f"{THROWER_NAME[codes.pop()]} Agreement Aligned"
                   if len(codes) == 1 and len({r["thrower"] for r in results}) > 1
                   else "Agreement Aligned")
        processing_sheet(wb, metrics, label, primary)
    for ws in wb.worksheets:
        ws.sheet_view.zoomScale = 90
    wb.save(args.out)


if __name__ == "__main__":
    main()

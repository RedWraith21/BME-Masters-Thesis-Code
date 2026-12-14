"""Evaluate the light orange flag rules in LibreOffice and compare with Python.
Usage: python3 -I flag_rule_check.py write SRC TEST | compare TEST PKL"""
import pickle
import re
import sys

import numpy as np

sys.path.insert(0, "/path/to/project/work")
from openpyxl import load_workbook  # noqa: E402
from openpyxl.utils import get_column_letter, range_boundaries  # noqa: E402
from openpyxl.worksheet.formula import ArrayFormula  # noqa: E402

import metrics_export_build as b  # noqa: E402

OFFSET = {"FFCC99": 60, "FF9966": 120}


def write(src, test):
    wb = load_workbook(src)
    for ws in wb.worksheets:
        if not ws.title.endswith("Key Frame Only Metrics"):
            continue
        for cf in ws.conditional_formatting:
            for rule in cf.rules:
                color = rule.dxf.fill.fgColor.rgb[-6:]
                if color not in OFFSET:
                    continue
                c1, r1, c2, r2 = range_boundaries(str(cf.sqref))
                base = get_column_letter(c1)
                for col in range(c1, c2 + 1):
                    for row in range(r1, r2 + 1):
                        f = re.sub(rf"(?<![$A-Z]){base}(\d+)", rf"{get_column_letter(col)}\1",
                                   rule.formula[0])
                        cell = ws.cell(row, col + OFFSET[color])
                        cell.value = ArrayFormula(cell.coordinate, "=" + f)
    wb.save(test)


def tukey(t_all, key, name, value, avg):
    nums = np.array([v for v in (b.key_frame_value(t, key, name) for t in t_all
                                 if not isinstance(t, str)) if isinstance(v, (int, float))])
    if len(nums) < 4 or (name == b.ELBOW and (nums == 0).any()):
        return False
    x, arr = value, nums
    if name == b.TOP_DOWN:
        x, arr = (value - avg + 180) % 360 - 180, (nums - avg + 180) % 360 - 180
    q1, q3 = np.percentile(arr, [25, 75])
    return bool(q3 > q1 and (x < q1 - 1.5 * (q3 - q1) or x > q3 + 1.5 * (q3 - q1)))


def compare(test, pkl):
    wb = load_workbook(test, data_only=True)
    results = pickle.load(open(pkl, "rb"))
    mism = light = dark = 0
    for code, r in results.items():
        ws = wb[f"{code} Key Frame Only Metrics"]
        trials = list(r["trials"].values())
        for j, (d, t) in enumerate(r["trials"].items()):
            col = b.TRIAL_COL + j
            for i, (_, metric, _, key, name) in enumerate(b.METRICS):
                row = b.FIRST_ROW + i
                exp = False
                v = None if isinstance(t, str) else b.key_frame_value(t, key, name)
                if not isinstance(t, str):
                    if name == b.TOP_DOWN:
                        sv = b.key_frame_value(t, key, b.SIDE_VIEW)
                        exp = isinstance(v, float) and isinstance(sv, float) and sv < -60
                    elif name == b.PLANT_ANGLE:
                        al = b.key_frame_value(t, key, b.PLANT_ALONG)
                        exp = isinstance(v, float) and isinstance(al, float) and abs(al) < 0.1
                    elif name == b.ELBOW and key == "release":
                        pp = b.key_frame_value(t, "power pocket", b.ELBOW)
                        exp = isinstance(v, float) and isinstance(pp, float) and v > pp + 10
                    if key == "reach back" and b.early_reach_back(t) is not None:
                        exp = True
                exp_dark = bool(exp and isinstance(v, (int, float)) and tukey(
                    trials, key, name, v, ws.cell(row, b.AVG_COL).value))
                got = ws.cell(row, col + OFFSET["FFCC99"]).value
                got_dark = ws.cell(row, col + OFFSET["FF9966"]).value
                light += exp
                dark += exp_dark
                if bool(got) != exp or bool(got_dark) != exp_dark:
                    mism += 1
                    print("MISMATCH", code, d, metric, got, exp, got_dark, exp_dark)
    print("flag mismatches:", mism, "| light orange cells:", light, "| dark orange:", dark)


if __name__ == "__main__":
    {"write": write, "compare": compare}[sys.argv[1]](*sys.argv[2:])

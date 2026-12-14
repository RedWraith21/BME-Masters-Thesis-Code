"""Check the outlier highlight rule by evaluating it in LibreOffice on a test copy.

Writes each key frame sheet's conditional-format formula into helper cells (one per trial
cell, as array formulas) of a throwaway copy, to be recalculated in LibreOffice; then
compares those results with Tukey's rule computed in numpy.

Usage: python3 -I outlier_rule_check.py write SRC_XLSX TEST_XLSX
       python3 -I outlier_rule_check.py compare TEST_XLSX ALL_TRIALS_PICKLE
"""
import pickle
import re
import sys

sys.path.insert(0, "/path/to/project/work")
import numpy as np  # noqa: E402
from openpyxl import load_workbook  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from openpyxl.worksheet.formula import ArrayFormula  # noqa: E402

import metrics_export_build as B  # noqa: E402

HELP_OFFSET = 40          # helper block starts this many columns right of the first trial


def rows():
    for i, (_, metric, _, key, name) in enumerate(B.METRICS):
        if metric != "Plant Foot Full Brace":
            yield B.FIRST_ROW + i, key, name


def write(src, test):
    wb = load_workbook(src)
    for ws in wb.worksheets:
        if not ws.title.endswith("Key Frame Only Metrics"):
            continue
        ncol = ws.max_column - B.TRIAL_COL + 1
        first = get_column_letter(B.TRIAL_COL)
        last = get_column_letter(B.TRIAL_COL + ncol - 1)
        for row, _, name in rows():
            rule = B.outlier_rule(first, last, row, name == B.TOP_DOWN,
                                  floor=name == B.ELBOW)
            for j in range(ncol):
                target = get_column_letter(B.TRIAL_COL + j)
                f = re.sub(rf"(?<![$A-Z]){first}{row}(?!\d)", f"{target}{row}", rule)
                cell = ws.cell(row, B.TRIAL_COL + HELP_OFFSET + j)
                cell.value = ArrayFormula(cell.coordinate, "=" + f)
    wb.save(test)


def compare(test, pkl):
    wb = load_workbook(test, data_only=True)
    with open(pkl, "rb") as fh:
        results = pickle.load(fh)
    flagged, mismatches = [], 0
    for code, r in results.items():
        ws = wb[f"{code} Key Frame Only Metrics"]
        trials = list(r["trials"].items())
        for row, key, name in rows():
            vals = [None if isinstance(t, str) else B.key_frame_value(t, key, name)
                    for _, t in trials]
            nums = np.array([v for v in vals if isinstance(v, (int, float))], float)
            avg = ws.cell(row, B.AVG_COL).value
            for j, (d, _) in enumerate(trials):
                got = ws.cell(row, B.TRIAL_COL + HELP_OFFSET + j).value
                v = vals[j]
                exp = False
                floor = name == B.ELBOW and (nums == 0).any()
                if isinstance(v, (int, float)) and len(nums) >= 4 and not floor:
                    x, arr = v, nums
                    if name == B.TOP_DOWN:
                        x = (v - avg + 180) % 360 - 180
                        arr = (nums - avg + 180) % 360 - 180
                    q1, q3 = np.percentile(arr, [25, 75])
                    exp = bool(q3 > q1 and (x < q1 - 1.5 * (q3 - q1)
                                            or x > q3 + 1.5 * (q3 - q1)))
                if bool(got) != exp:
                    mismatches += 1
                    print("MISMATCH", code, d, row, v, got, exp)
                if exp:
                    flagged.append((code, d, ws.cell(row, 2).value, v))
    print("mismatches:", mismatches, "| flagged cells:", len(flagged))
    with open("/path/to/project/work/outliers_flagged.pkl", "wb") as fh:
        pickle.dump(flagged, fh)


if __name__ == "__main__":
    {"write": write, "compare": compare}[sys.argv[1]](*sys.argv[2:])

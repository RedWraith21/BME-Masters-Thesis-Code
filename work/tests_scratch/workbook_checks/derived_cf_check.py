"""Evaluate the conditional formats of the summary sheets in LibreOffice and compare with Python.

Usage: python3 -I derived_cf_check.py write SRC TEST | compare TEST PKL
"""
import math
import pickle
import sys

from openpyxl import load_workbook
from openpyxl.formula.translate import Translator
from openpyxl.utils import get_column_letter, range_boundaries
from openpyxl.worksheet.formula import ArrayFormula
from scipy import stats

sys.path.insert(0, "/path/to/project/work")
import metrics_export_build as b  # noqa: E402

SHEETS = ("Z-Scores", "Consistency Ratios", "Sequence Sensitivity")
OFFSET = 200


def key(rule):
    if rule.dxf.font is not None and rule.dxf.font.i:
        return "grey italic"
    return rule.dxf.fill.fgColor.rgb[-6:]


def write(src, test):
    wb = load_workbook(src)
    for name in SHEETS:
        ws = wb[name]
        colors = []
        for cf in ws.conditional_formatting:
            for rule in cf.rules:
                k = key(rule)
                if k not in colors:
                    colors.append(k)
                c1, r1, c2, r2 = range_boundaries(str(cf.sqref))
                origin = f"{get_column_letter(c1)}{r1}"
                for col in range(c1, c2 + 1):
                    for row in range(r1, r2 + 1):
                        f = Translator("=" + rule.formula[0], origin).translate_formula(
                            f"{get_column_letter(col)}{row}")[1:]
                        target = ws.cell(row, col + OFFSET + 20 * colors.index(k))
                        target.value = ArrayFormula(target.coordinate, "=" + f)
        ws.cell(1, OFFSET - 1, "|".join(colors))
    wb.save(test)


def compare(test, pkl):
    wb = load_workbook(test, data_only=True)
    R = pickle.load(open(pkl, "rb"))
    codes = list(R)
    for name in SHEETS:
        ws = wb[name]
        colors = ws.cell(1, OFFSET - 1).value.split("|")
        counts = {}
        for k, color in enumerate(colors):
            cells = set()
            for row in ws.iter_rows(min_col=OFFSET + 20 * k, max_col=OFFSET + 20 * k + 19):
                for c in row:
                    if c.value is True or c.value == 1:
                        cells.add((c.row, c.column - OFFSET - 20 * k))
            counts[color] = cells
        print(name, {c: len(v) for c, v in counts.items()})
        yield_check(name, wb, counts, codes, R)


def yield_check(name, wb, counts, codes, R):
    bad = 0
    if name == "Z-Scores":
        for i in range(len(b.METRICS)):
            for j, c in enumerate(codes):
                kf = wb[f"{c} Key Frame Only Metrics"]
                se = kf.cell(2 + i, b.SE_COL).value
                gsd = wb["Master Averages"].cell(2 + i, b.GROUP_SD_COL).value
                exp = isinstance(se, float) and isinstance(gsd, float) and se / gsd > 0.5
                for top in (2, b.LAST_ROW + 4):
                    bad += ((top + i, 5 + j) in counts["grey italic"]) != exp
    if name == "Consistency Ratios":
        second = b.LAST_ROW + 4
        for i in range(len(b.METRICS)):
            for j, c in enumerate(codes):
                v = wb[name].cell(second + i, 6 + j).value
                n = wb[f"{c} Key Frame Only Metrics"].cell(2 + i, b.COUNT_COL).value
                lo = hi = False
                if isinstance(v, float) and n and n > 1:
                    lo = v < math.sqrt(stats.chi2.ppf(0.025, n - 1) / (n - 1))
                    hi = v > math.sqrt(stats.chi2.ppf(0.975, n - 1) / (n - 1))
                bad += ((second + i, 6 + j) in counts["C6EFCE"]) != lo
                bad += ((second + i, 6 + j) in counts["FFC7CE"]) != hi
    if name == "Sequence Sensitivity":
        t3 = 3 + 27 + 4 + 27 + 3
        for i in range(len(b.METRICS)):
            for j in range(len(codes)):
                v = wb[name].cell(t3 + i, 5 + j).value
                exp = isinstance(v, (int, float)) and abs(v) > 2
                bad += ((t3 + i, 5 + j) in counts["BDD7EE"]) != exp
                k = wb[name].cell(3 + i, 5 + len(codes) + 1 + j).value
                for top in (3, 34, t3):
                    exp = isinstance(k, (int, float)) and k < 5
                    bad += ((top + i, 5 + j) in counts["D9D9D9"]) != exp
    orange = counts.get("FFCC99", set())
    print("   mismatches:", bad, "| orange cells:", len(orange))


if __name__ == "__main__":
    {"write": write, "compare": compare}[sys.argv[1]](*sys.argv[2:])

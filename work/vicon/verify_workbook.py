"""Check the recalculated comparison workbook against a direct computation from the results.

Usage: python -I verify_workbook.py RESULTS.json WORKBOOK.xlsx
"""
import json
import sys
from pathlib import Path

import numpy as np
from openpyxl import load_workbook

sys.path.insert(0, str(Path(__file__).resolve().parent))
from comparison_build import KEY_LABEL  # noqa: E402


def values(results):
    """{(metric, key label): [(thrower, opencap, own, aligned)]} over counted drives."""
    out = {}
    for res in results:
        if not res["include"]:
            continue
        rows = res["rows"] + [dict(r, key_frame="plant step") for r in res["plant_step"]]
        for r in rows:
            out.setdefault((r["metric"], KEY_LABEL[r["key_frame"]]), []).append(
                (res["thrower"], r["opencap"], r["vicon_own"], r["vicon_aligned"]))
    return out


def close(a, b, tol=1e-6):
    if a in (None, "") and b is None:
        return True
    return a not in (None, "") and b is not None and abs(a - b) <= tol * max(1, abs(b))


def main(results_path, xlsx):
    results = json.loads(Path(results_path).read_text())
    wb = load_workbook(xlsx, data_only=True)
    vals = values(results)
    bad, checked = [], 0
    sheets = [("Agreement Aligned", None, 3), ("Agreement Own Frame", None, 2)]
    sheets += [(f"{n} Agreement {f}", code, k) for code, n in (("T3", "T3"), ("T6", "T6"))
               for f, k in (("Aligned", 3), ("Own Frame", 2))]
    for name, code, k in sheets:
        if name not in wb.sheetnames:
            continue
        ws = wb[name]
        for row in ws.iter_rows(min_row=2):
            key = (row[0].value, row[1].value)
            if key not in vals:
                continue
            d = np.array([v[1] - v[k] for v in vals[key] if v[1] is not None
                          and v[k] is not None and (code is None or v[0] == code)])
            exp = {4: len(d), 6: d.mean() if len(d) else None,
                   7: d.std(ddof=1) if len(d) > 1 else None,
                   10: np.abs(d).mean() if len(d) else None,
                   11: np.sqrt((d ** 2).mean()) if len(d) else None}
            for c, e in exp.items():
                checked += 1
                if not close(row[c - 1].value, e):
                    bad.append((name, key, c, row[c - 1].value, e))
    if "T3 vs T6" in wb.sheetnames:
        for row in wb["T3 vs T6"].iter_rows(min_row=2):
            key = (row[0].value, row[1].value)
            if key not in vals:
                continue
            pick = {}
            for code in ("T3", "T6"):
                v = [(o, w) for t, o, w, _ in vals[key] if t == code and o is not None
                     and w is not None]
                pick[code] = np.array(v).reshape(-1, 2)
            exp = {4: len(pick["T3"]), 5: len(pick["T6"]),
                   6: pick["T3"][:, 1].mean(), 8: pick["T6"][:, 1].mean(),
                   12: pick["T3"][:, 0].mean(), 14: pick["T6"][:, 0].mean(),
                   7: pick["T3"][:, 1].std(ddof=1), 15: pick["T6"][:, 0].std(ddof=1)}
            exp[10] = exp[8] - exp[6]
            exp[16] = exp[14] - exp[12]
            exp[18] = exp[16] - exp[10]
            for c, e in exp.items():
                checked += 1
                if not close(row[c - 1].value, e):
                    bad.append(("T3 vs T6", key, c, row[c - 1].value, e))
    print(f"{checked} values checked, {len(bad)} mismatches")
    for b in bad[:20]:
        print(" ", b)
    return not bad


if __name__ == "__main__":
    sys.exit(0 if main(*sys.argv[1:3]) else 1)

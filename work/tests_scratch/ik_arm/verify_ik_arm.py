"""Workbook check for the IK upper-arm switch: every cell that differs from the previous
workbook must sit on an Elbow-Shoulder Line row (or be a note/comment text that names those
angles), and every arm-angle drive cell must equal the pipeline value."""
import pickle
import sys
from collections import Counter

import openpyxl

sys.path.insert(0, "/path/to/project/work")
import metrics_export_build as b  # noqa: E402

new = openpyxl.load_workbook(sys.argv[1], data_only=True)
old = openpyxl.load_workbook(sys.argv[2], data_only=True)
R = pickle.load(open(sys.argv[3], "rb"))
ARM = "Elbow-Shoulder Line"


def row_label(ws, r):
    return " ".join(str(ws.cell(r, c).value) for c in (1, 2) if ws.cell(r, c).value)


allowed, unexpected = Counter(), []
for name in new.sheetnames:
    wn, wo = new[name], old[name]
    for r in range(1, max(wn.max_row, wo.max_row) + 1):
        label = row_label(wn, r)
        for c in range(1, max(wn.max_column, wo.max_column) + 1):
            a, o = wn.cell(r, c).value, wo.cell(r, c).value
            if a == o or (isinstance(a, float) and isinstance(o, float) and abs(a - o) < 1e-9):
                continue
            text = f"{a}"
            if ARM in label or "Top-Down" in text or "Side View" in text or "acromion" in text:
                allowed[name.split(" ")[-1] if "Key Frame" not in name else "key frame"] += 1
            else:
                unexpected.append((name, wn.cell(r, c).coordinate, label[:50], o, a))

# arm-angle drive cells vs the pipeline
bad = 0
for code, d in R.items():
    ws = new[f"{code} Key Frame Only Metrics"]
    for i, (_, _, _, key, name) in enumerate(b.METRICS):
        if ARM not in name:
            continue
        for j, (dn, t) in enumerate(d["trials"].items()):
            cell = ws.cell(b.FIRST_ROW + i, b.TRIAL_COL + j).value
            if isinstance(t, str):
                continue
            want = t["per_frame"][key][name]
            if key == "reach back" and t.get("rb_bad"):
                continue
            if isinstance(want, (int, float)) and abs(cell - want) > 1e-9:
                bad += 1
print("changed cells on arm-angle rows / arm notes, by sheet:", dict(allowed))
print("unexpected changed cells:", len(unexpected))
for u in unexpected[:25]:
    print("  ", u)
print("arm-angle drive cells not matching the pipeline:", bad)

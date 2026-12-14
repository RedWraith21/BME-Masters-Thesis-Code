"""Run the current pipeline on every valid trial and save what the metrics workbook needs.
Every angle is measured on the OpenCap IK skeleton: each thrower folder holds its session's
scaled model (MODEL_FILE) next to the .trc/.mot files.

Usage: python3 -I metrics_export_analyze.py DATA_DIR OUT_PICKLE
"""
import pickle
import sys

sys.path.insert(0, "/path/to/project/work")
import numpy as np  # noqa: E402

import throw_events as te  # noqa: E402
import throw_metrics as tm  # noqa: E402
from ik_model import Model  # noqa: E402

MODEL_FILE = "LaiUhlrich2022_scaled.osim"      # each thrower folder's OpenCap scaled model

# code, data folder, display name (drive_report.py reads the code back from its parentheses),
# number of drives, bad trials, reach back bad recording
THROWERS = [
    ("T9", "T9", "Thrower 9 (T9)", 15, set(), set()),
    ("T12", "T12", "Thrower 12 (T12)", 20, {20}, set()),
    ("T6", "T6", "Thrower 6 (T6)", 16, {3}, set()),
    ("T13", "T13", "Thrower 13 (T13)", 18, set(), set()),
    ("T1", "T1", "Thrower 1 (T1)", 16, {13}, set()),
    ("T2", "T2", "Thrower 2 (T2)", 15, {4, 5}, set()),
    ("T4", "T4", "Thrower 4 (T4)", 16, {13}, set()),
    ("T5", "T5", "Thrower 5 (T5)", 15, {4, 5, 9}, set()),
    ("T7", "T7", "Thrower 7 (T7)", 16, {8, 11}, set()),
    ("T3", "T3", "Thrower 3 (T3)", 15, {2, 5, 12}, {9}),
    ("T8", "T8", "Thrower 8 (T8)", 15, {4, 14}, set()),
    ("T10", "T10", "Thrower 10 (T10)", 15, set(), set()),
    ("T11", "T11", "Thrower 11 (T11)", 16, {6}, set()),
]


def analyze_trial(trc, model):
    """(per_frame, plant_step, qa, time, series, extra) for one trial; `series` is every
    per-frame metric over the whole recording, as computed inside the pipeline.
    model: the session's scaled ik_model.Model (every angle from the IK skeleton)."""
    captured = {}
    original = tm.per_frame_metrics

    def capture(L, drive, lateral, plant, side="r", ik=None):
        series = original(L, drive, lateral, plant, side, ik)
        captured.update(series=series, L=L, drive=drive, lateral=lateral)
        return series

    tm.per_frame_metrics = capture
    try:
        per_frame, plant_step, qa = tm.analyze(trc, mot=trc[:-4] + ".mot", model=model)
    finally:
        tm.per_frame_metrics = original
    time, fs, _ = te.load_trc(trc)
    L, drive, lateral = captured["L"], captured["drive"], captured["lateral"]
    feet = L["plant heel"] - L["trail heel"]            # per frame, for the stride series
    extra = {"feet along": feet @ drive, "feet perp": feet @ lateral, "fs": fs}
    return per_frame, plant_step, qa, np.asarray(time), captured["series"], extra


def main(data_dir, out):
    results = {}
    for code, folder, name, n, bad, rb_bad in THROWERS:
        model = Model(f"{data_dir}/{folder}/{MODEL_FILE}")
        trials = {}
        for d in range(1, n + 1):
            if d in bad:
                trials[d] = "BAD TRIAL"
                continue
            trc = f"{data_dir}/{folder}/{code}_Drive{d}.trc"
            per_frame, plant_step, qa, time, series, extra = analyze_trial(trc, model)
            trials[d] = dict(per_frame=per_frame, plant_step=plant_step, qa=qa, time=time,
                             series=series, extra=extra, rb_bad=d in rb_bad)
        results[code] = dict(name=name, trials=trials)
        print(code, "done:", sum(not isinstance(t, str) for t in trials.values()), "trials")
    with open(out, "wb") as fh:
        pickle.dump(results, fh)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

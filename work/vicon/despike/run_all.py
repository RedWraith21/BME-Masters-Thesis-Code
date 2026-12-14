"""All 13 sessions, current pipeline (OpenCap's .mot and scaled model), with the elbow despike
installed. Saves per-trial per_frame / plant_step and the despike flags.
Usage: python run_all.py OUT.pkl [half nsig floor]"""
import pickle
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon",
                "/path/to/project/work/vicon/despike"]
import despike  # noqa: E402

if len(sys.argv) > 2:
    despike.install(half=int(sys.argv[2]), nsig=float(sys.argv[3]), floor=float(sys.argv[4]))
else:
    despike.install()
import throw_metrics as tm  # noqa: E402
from ik_model import Model  # noqa: E402
from metrics_export_analyze import MODEL_FILE, THROWERS  # noqa: E402

DATA = "/path/to/project/data"
out = {}
for code, folder, _, n, bad, rb_bad in THROWERS:
    model = Model(f"{DATA}/{folder}/{MODEL_FILE}")
    for d in range(1, n + 1):
        if d in bad:
            continue
        trc = f"{DATA}/{folder}/{code}_Drive{d}.trc"
        despike.FLAGGED.clear()
        per_frame, step, _ = tm.analyze(trc, mot=trc[:-4] + ".mot", model=model)
        flags = {}
        for kind, f in despike.FLAGGED:
            flags[kind] = flags.get(kind, np.zeros(len(f), bool)) | f
        out[(code, d)] = dict(per_frame=per_frame, plant_step=step, flags=flags,
                              rb_bad=d in rb_bad)
    print(code, "done", flush=True)
pickle.dump(out, open(sys.argv[1], "wb"))

"""Run compare.py on every matched drive listed in a JSON config; write one results JSON.

Config: {"drives": [{"thrower": "T3", "drive": 1, "opencap_trc": ..., "opencap_mot": ...,
                     "opencap_osim": ..., "vicon_c3d": ..., "vicon_trc": ..., "vicon_mot": ...,
                     "vicon_osim": ..., "vicon_ik_trc": ... (optional), "recipe": "video" or
                     "mocap" (optional, default video), "vicon_last_frame": n (optional; the
                     time sync ignores later Vicon frames), "omit_metrics": {"reason": ...,
                     "metrics": [...]} (optional; those Vicon values are left blank),
                     "include": true, "note": ""}, ...]}
"include": false keeps a drive's values in the workbook but out of the agreement statistics
(the note says why).

Usage: python -I comparison_run.py CONFIG.json OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare import compare  # noqa: E402

KEYS = ("opencap_trc", "opencap_mot", "opencap_osim", "vicon_c3d", "vicon_trc", "vicon_mot",
        "vicon_osim")


def clean(x):
    """JSON-safe: NaN -> None, numpy scalars -> Python."""
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.integer):
        return int(x)
    return x


def main(config, out):
    drives = json.loads(Path(config).read_text())["drives"]
    results = []
    for d in drives:
        res = compare(*(d[k] for k in KEYS), vicon_ik_trc=d.get("vicon_ik_trc"),
                      recipe=d.get("recipe", "video"),
                      vicon_last_frame=d.get("vicon_last_frame"))
        omit = d.get("omit_metrics") or {}
        for r in res["rows"] + res["plant_step"]:
            if r["metric"] in omit.get("metrics", []):
                r.update(vicon_own=None, vicon_aligned=None, note=omit["reason"])
        res["swing"] = [s for s in res["swing"] if s["metric"] not in omit.get("metrics", [])]
        res.update(thrower=d["thrower"], drive=d["drive"], include=d.get("include", True),
                   note=d.get("note", ""), recipe=d.get("recipe", "video"),
                   omit_metrics=omit or None)
        results.append(clean(res))
        print(f"{d['thrower']} drive {d['drive']}: lag {res['lag']:.3f} s, sync RMS "
              f"{res['sync_rms'] * 1000:.0f} mm, {len(res['rows'])} key-frame values")
    Path(out).write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""Accuracy verdicts for base OpenCap (OpenCap's own IK) against Vicon, per metric.

Error of one throw = OpenCap - Vicon (Vicon on OpenCap's frame grid; Top-Down wrapped to
+-180). Per thrower (Throwers 3 and 6): offset = mean error, RMSE = root mean square error (offset and
drive-to-drive error together). Each verdict uses the worse of the two throwers, because the goal
is accuracy for each thrower, not on average.
  single throw    from RMSE      reliable <= A1, marginal <= A2, unreliable above
  session average from |offset| (what remains after averaging many throws), same bands
Bands (set before the results): angles A1 = 5 deg, A2 = 10 deg (5 deg is where McGinley et al.
2009 put measurement error of concern for gait; 10 deg is a provisional outer band); distances
A1 = 2 cm, A2 = 5 cm (provisional; no published band found).
Usage: python accuracy_verdicts.py RESULTS.json OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/armlen"]
from metrics_export_build import METRICS  # noqa: E402

PLAN = [(p, kf, m) for _, p, _, kf, m in METRICS if p not in ("Plant Foot Full Brace",
                                                                 "Plant to Pull Timing")]
TOP_DOWN = "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)"
BANDS = {"deg": (5.0, 10.0), "m": (0.02, 0.05)}


def label(x, bands):
    return "reliable" if x <= bands[0] else "marginal" if x <= bands[1] else "unreliable"


def main(path, out):
    res = [r for r in json.load(open(path)) if r["include"]]
    table = []
    for p, kf, m in PLAN:
        unit = "m" if m.endswith("(m)") else "deg"
        err = {}
        for r in res:
            rows = r["plant_step"] if kf == "plant step" else [
                x for x in r["rows"] if x["key_frame"] == kf]
            for x in rows:
                if x["metric"] == m and x["opencap"] is not None and \
                        x["vicon_aligned"] is not None:
                    d = x["opencap"] - x["vicon_aligned"]
                    if m == TOP_DOWN:
                        d = (d + 180) % 360 - 180
                    err.setdefault(r["thrower"], []).append(d)
        stats = {t: dict(n=len(v), offset=float(np.mean(v)), sd=float(np.std(v, ddof=1)),
                         rmse=float(np.sqrt(np.mean(np.square(v))))) for t, v in err.items()}
        worst_rmse = max(s["rmse"] for s in stats.values())
        worst_off = max(abs(s["offset"]) for s in stats.values())
        table.append(dict(metric=p, unit=unit, throwers=stats, worst_rmse=worst_rmse,
                          worst_offset=worst_off,
                          single_throw=label(worst_rmse, BANDS[unit]),
                          session_average=label(worst_off, BANDS[unit])))
    json.dump(table, open(out, "w"), indent=1)
    for row in table:
        f = 100 if row["unit"] == "m" else 1
        u = "cm" if row["unit"] == "m" else "deg"
        s = row["throwers"]
        print(f"{row['metric'][:58]:58s} {u:3s} T6 off {s['T6']['offset'] * f:+6.1f} rmse "
              f"{s['T6']['rmse'] * f:5.1f} | T3 off {s['T3']['offset'] * f:+6.1f} rmse "
              f"{s['T3']['rmse'] * f:5.1f} | throw {row['single_throw']:10s} average "
              f"{row['session_average']}")
    for kind in ("single_throw", "session_average"):
        labs = [r[kind] for r in table]
        print(kind, {x: labs.count(x) for x in ("reliable", "marginal", "unreliable")})


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

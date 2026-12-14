"""How well the Vicon rescaled model's arm reproduces the Vicon arm markers during the throws:
per frame, experimental minus model distance for marker pairs spanning the upper arm and the
forearm, at the Vicon IK pose, from reach back to release and within 0.05 s of each key frame.
Wrist = midpoint of RWRA and RWRB.
Usage: python length_check.py"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work/vicon/rescale", "/path/to/project/work/vicon", "/path/to/project/work"]
from fk import Model, load_mot  # noqa: E402
from throw_events import load_trc  # noqa: E402

V = "/path/to/project/work/vicon"
PAIRS = {"RSHO-RELB": ("RSHO", "RELB"), "RELB-wrist": ("RELB", "W"), "RSHO-wrist": ("RSHO", "W")}


def main():
    cfg = {(d["thrower"], d["drive"]): d for f in ("comparison_config_t6_rescale.json",
                                                   "comparison_config_t3_rescale.json")
           for d in json.load(open(f"{V}/{f}"))["drives"]}
    out, near = {}, {}
    for r in json.load(open(f"{V}/comparison_results_both_rescale.json")):
        if not r["include"]:
            continue
        d = cfg[(r["thrower"], r["drive"])]
        times = {x["key_frame"]: x["vicon_time"] for x in r["rows"]}
        if "reach back" not in times or "release" not in times:
            continue
        model = Model(d["vicon_osim"])
        q = load_mot(d["vicon_mot"])
        t = q.pop("time")
        t0 = t[0]
        tt, _, mk = load_trc(d["vicon_ik_trc"])
        if any(m not in mk for m in ("RSHO", "RELB", "RWRA", "RWRB")):
            print(f"{r['thrower']} drive {r['drive']}: arm marker missing, skipped")
            continue
        keep = [i for i, x in enumerate(t - t0) if times["reach back"] <= x <= times["release"]]
        for i in keep:
            world = model.pose({k: v[i] for k, v in q.items()})
            exp = {m: np.array([np.interp(t[i] - t0, tt - tt[0], mk[m][:, k]) for k in range(3)])
                   for m in ("RSHO", "RELB", "RWRA", "RWRB")}
            mod = {m: model.marker(world, m) for m in exp}
            for s in (exp, mod):
                s["W"] = (s["RWRA"] + s["RWRB"]) / 2
            for name, (a, b) in PAIRS.items():
                e = np.linalg.norm(exp[a] - exp[b])
                m = np.linalg.norm(mod[a] - mod[b])
                if np.isfinite(e):
                    out.setdefault((r["thrower"], name), []).append((e - m) * 1000)
                    for kf in ("reach back", "power pocket", "release"):
                        if kf in times and abs(t[i] - t0 - times[kf]) <= 0.05:
                            near.setdefault((r["thrower"], name, kf), []).append((e - m) * 1000)
    for (th, name), v in sorted(out.items()):
        v = np.array(v)
        print(f"{th} {name:11s} exp - model (mm): median {np.median(v):6.1f}  IQR "
              f"{np.percentile(v, 25):6.1f} to {np.percentile(v, 75):6.1f}  n {len(v)}  | "
              + "  ".join(f"{kf} {np.median(near[(th, name, kf)]):6.1f}"
                          for kf in ("reach back", "power pocket", "release")))


if __name__ == "__main__":
    main()

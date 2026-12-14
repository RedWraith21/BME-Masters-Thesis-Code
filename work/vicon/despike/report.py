"""Despike test report: power-pocket changes in all 13 sessions; Throwers 3 and 6 against Vicon;
both reliability rules (each version's own SDs over the 13 sessions where it exists).
Usage: python report.py"""
import json
import pickle
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon/armlen"]
from metrics_export_build import METRICS  # noqa: E402
from no_ik_test import TOP_DOWN, ba2007, group, wrap  # noqa: E402

W, V = "/path/to/project/work", "/path/to/project/work/vicon"
PLAN = [(p, kf, m) for _, p, _, kf, m in METRICS if p not in ("Plant Foot Full Brace",
                                                                 "Plant to Pull Timing")]
FLEX = "Elbow Flexion (deg)"


def trial_table(path):
    data = pickle.load(open(path, "rb"))
    if "trials" in next(iter(data.values())):                 # all_trials.pkl layout
        return {(c, d): dict(per_frame=t["per_frame"], plant_step=t["plant_step"],
                             rb_bad=t["rb_bad"])
                for c, th in data.items() for d, t in th["trials"].items()
                if not isinstance(t, str)}
    return data


def sds(trials):
    out = {}
    for p, kf, m in PLAN:
        vals = {}
        for (code, _), t in trials.items():
            if kf == "reach back" and t["rb_bad"]:
                continue
            x = t["plant_step"][m] if kf == "plant step" else t["per_frame"][kf].get(m)
            if isinstance(x, (int, float)):
                vals.setdefault(code, []).append(x)
        out[p] = group(vals, m == TOP_DOWN)
    return out


def rules(results, sd):
    res, verdict = [], {}
    for path in results:
        res += json.load(open(path))
    for p, kf, m in PLAN:
        pairs = []
        for r in res:
            if not r["include"]:
                continue
            rows = r["plant_step"] if kf == "plant step" else [
                x for x in r["rows"] if x["key_frame"] == kf]
            for x in rows:
                if x["metric"] == m and x["opencap"] is not None and \
                        x["vicon_aligned"] is not None:
                    d = x["opencap"] - x["vicon_aligned"]
                    pairs.append((r["thrower"], float(wrap(d)) if m == TOP_DOWN else d))
        sw, sb = ba2007(pairs)
        pooled, gsd = sd[p]
        d2d, btw = 1.96 * sw < pooled, np.sqrt(sb ** 2 + sw ** 2 / 15) < 0.5 * gsd
        verdict[p] = ("reliable" if d2d and btw else "marginal" if d2d or btw else "unreliable",
                      {t: float(np.mean([d for c, d in pairs if c == t])) for t in ("T6", "T3")})
    return verdict


def main():
    cur, dsp = trial_table(f"{W}/all_trials.pkl"), trial_table("all_despiked.pkl")
    print("Power pocket, current pipeline -> with despike (all valid drives)")
    print(f"{'':4s} {'n':>3s} {'PP frame moved':>15s} {'PP elbow changed':>17s} "
          f"{'mean change':>12s} {'largest':>8s}")
    for code in dict.fromkeys(c for c, _ in cur):
        keys = [k for k in cur if k[0] == code]
        moved = sum(cur[k]["per_frame"]["power pocket"]["frame"] !=
                    dsp[k]["per_frame"]["power pocket"]["frame"] for k in keys)
        ch = np.array([dsp[k]["per_frame"]["power pocket"][FLEX] -
                       cur[k]["per_frame"]["power pocket"][FLEX] for k in keys])
        print(f"{code:4s} {len(keys):3d} {moved:15d} {np.sum(np.abs(ch) > 0.05):17d} "
              f"{ch.mean():+12.1f} {ch[np.argmax(np.abs(ch))]:+8.1f}")
    sd_cur, sd_dsp = sds(cur), sds(dsp)
    versions = {
        "current": rules([f"{V}/comparison_results_both_rescale.json"], sd_cur),
        "current+despike": rules(["res_cur_t6.json", "res_cur_t3.json"], sd_dsp),
        "c3": rules([f"{V}/candidates/results_c3_combo.json"], sd_cur),
        "c3+despike": rules(["res_c3_t6.json", "res_c3_t3.json"], sd_dsp),
    }
    print("\n(c3 rows use the current pipeline's 13-session SDs: c3 exists for 4 sessions only)")
    for name, v in versions.items():
        labs = [x[0] for x in v.values()]
        print(f"{name:16s} reliable {labs.count('reliable'):2d}  marginal "
              f"{labs.count('marginal'):2d}  unreliable {labs.count('unreliable'):2d}")
    print(f"\n{'metric':52s}" + "".join(f"{n:>26s}" for n in versions))
    for p, _, _m in PLAN:
        if "Elbow" not in p and "elbow" not in p and "Forearm" not in p:
            continue
        cells = "".join(f"{v[p][1]['T6']:+7.1f}{v[p][1]['T3']:+6.1f} {v[p][0]:>11s}"
                        for v in versions.values())
        print(f"{p[:52]:52s}{cells}")
    changed = [(p, versions['current'][p][0], versions['current+despike'][p][0]) for p, _, _ in PLAN
               if versions['current'][p][0] != versions['current+despike'][p][0]]
    print("\nverdict changes current -> current+despike:", changed)


if __name__ == "__main__":
    main()

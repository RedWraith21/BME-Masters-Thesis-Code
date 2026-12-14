"""Test only (not adopted): power-pocket elbow and reach with OpenCap's IK rerun on
LaiUhlrich2022 (replication) and LaiUhlrich2022_shoulder, against OpenCap's original .mot and
the rescaled Vicon IK.

Shoulder model in ik_model: scapula translations (sh_t*) are lengths in the .mot; the shoulder
joint center is glenohumeral_* (acromial_* in the original model).
Usage: python analyze_shoulder.py TEST_DIR OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
import ik_model  # noqa: E402
from decompose import angle  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402

ik_model.TRANSLATIONAL = set(ik_model.TRANSLATIONAL) | {
    f"sh_t{a}_{s}" for a in "xyz" for s in "rl"}
WHO = {"T6": "T6", "T3": "T3"}
GH = {"LaiUhlrich2022": "acromial_r", "LaiUhlrich2022_shoulder": "glenohumeral_r"}


def arm(model, q, i, gh):
    _, c = model.pose({k: np.atleast_1d(v[i]) for k, v in q.items()})
    s, e, w = (c[n][0] for n in (gh, "elbow_r", "radius_hand_r"))
    return float(angle(s, e, w)), float(np.linalg.norm(s - w) * 1000)


def marker_fit(model, q, trc_markers, i):
    bodies, _ = model.pose({k: np.atleast_1d(v[i]) for k, v in q.items()})
    d = [np.linalg.norm(model.marker(bodies, n)[0] - trc_markers[n][i]) * 1000
         for n in model.markers if n in trc_markers]
    return float(np.median(d))


def main(test_dir, out_path):
    cfg = {(d["thrower"], d["drive"]): d for d in
           json.load(open("/path/to/project/work/vicon/elbow_pp/config_both_rescale.json"))["drives"]}
    dec = {(o["thrower"], o["drive"]): o for o in
           json.load(open("/path/to/project/work/vicon/elbow_pp/decompose_rescale.json"))}
    reach = {(o["thrower"], o["drive"]): o for o in
             json.load(open("/path/to/project/work/vicon/elbow_pp/fix/reach.json"))}
    models = {}
    rows = []
    for key in sorted(dec):
        t, dnum = key
        d = cfg[key]
        x = next(x for r in json.load(open(
            "/path/to/project/work/vicon/comparison_results_both_rescale.json"))
            if (r["thrower"], r["drive"]) == key for x in r["rows"]
            if x["metric"] == "Elbow Flexion (deg)" and x["key_frame"] == "power pocket")
        i = x["frame"]
        _, _, mk = load_trc(d["opencap_trc"])
        rec = dict(thrower=t, drive=dnum, vicon_ik=dec[key]["ik_v"], vicon_sk=dec[key]["sk_v"],
                   vicon_reach=reach[key]["v_model_GH_W"] if key in reach else None)
        tq, q0 = load_mot(d["opencap_mot"])
        m0 = models.setdefault(d["opencap_osim"], ik_model.Model(d["opencap_osim"]))
        rec["orig_ik"] = float(q0["elbow_flex_r"][i])
        rec["orig_sk"], rec["orig_reach"] = arm(m0, q0, i, "acromial_r")
        for name, gh in GH.items():
            base = f"{test_dir}/{name}/{WHO[t]}"
            osim = f"{base}/{name}_scaled.osim"
            m = models.setdefault(osim, ik_model.Model(osim))
            tm, q = load_mot(f"{base}/Kinematics/{t}_Drive{dnum}.mot")
            assert len(tm) == len(tq) and abs(tm - tq).max() < 1e-4, (key, name)
            tag = "rep" if name == "LaiUhlrich2022" else "sh"
            rec[f"{tag}_ik"] = float(q["elbow_flex_r"][i])
            rec[f"{tag}_sk"], rec[f"{tag}_reach"] = arm(m, q, i, gh)
            rec[f"{tag}_fit_mm"] = marker_fit(m, q, mk, i)
            if tag == "rep":
                common = [c for c in q0 if c in q]
                rot = [c for c in common if not c.endswith(("tx", "ty", "tz"))]
                rec["rep_max_coord_diff_deg"] = float(max(
                    np.max(np.abs(q[c] - q0[c])) for c in rot))
            else:
                rec["sh_scap_mm"] = [float(q[f"sh_t{a}_r"][i] * 1000) for a in "xyz"]
        rows.append(rec)
    json.dump(rows, open(out_path, "w"), indent=1)
    for t in ("T6", "T3"):
        a = [r for r in rows if r["thrower"] == t]

        def st(f, a=a):
            v = np.array([f(r) for r in a], float)
            return f"{np.nanmean(v):+6.1f} (SD {np.nanstd(v, ddof=1):4.1f})"
        print(f"{t} n={len(a)}")
        print("  replication: elbow rerun - OpenCap", st(lambda r: r["rep_ik"] - r["orig_ik"]),
              " max coordinate diff (deg) median",
              round(float(np.median([r["rep_max_coord_diff_deg"] for r in a])), 2))
        print("  IK elbow - Vicon IK: original", st(lambda r: r["orig_ik"] - r["vicon_ik"]),
              " shoulder model", st(lambda r: r["sh_ik"] - r["vicon_ik"]))
        print("  skeleton angle - Vicon skeleton: original",
              st(lambda r: r["orig_sk"] - r["vicon_sk"]),
              " shoulder", st(lambda r: r["sh_sk"] - r["vicon_sk"]))
        print("  GH-wrist reach - Vicon (mm): original",
              st(lambda r: r["orig_reach"] - (r["vicon_reach"] or np.nan)),
              " shoulder", st(lambda r: r["sh_reach"] - (r["vicon_reach"] or np.nan)))
        print("  model marker fit at PP, median mm: replication",
              st(lambda r: r["rep_fit_mm"]), " shoulder", st(lambda r: r["sh_fit_mm"]))
        print("  scapula translation at PP (mm, x y z):",
              np.round(np.mean([r["sh_scap_mm"] for r in a], 0), 1))


if __name__ == "__main__":
    main(*sys.argv[1:3])

"""Power-pocket elbow flexion, OpenCap vs Vicon, split into its sources.

For each drive at the power pocket (OpenCap's frame; Vicon at the synced instant):
  IK coordinate     elbow_flex_r from each .mot (what the metric reports)
  skeleton angle    3-D angle at the elbow joint center between the shoulder (GH) and wrist
                    joint centers of each IK skeleton (independent of how the model splits
                    rotation between arm rotation, elbow and forearm)
  marker angle      angle at the elbow from each system's own markers: OpenCap shoulder /
                    mid-elbow / mid-wrist study markers; Vicon RSHO / RELB / mid wrist bar
  peak timing       each system's IK elbow peak within +-0.10 s of the power pocket
Usage: python decompose.py CONFIG.json RESULTS.json OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from compare import vicon_landmarks  # noqa: E402
from ik_model import Model  # noqa: E402
from sync import vicon_markers  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402


def angle(s, e, w):
    a, b = s - e, w - e
    c = (a * b).sum(-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    return 180 - np.degrees(np.arccos(np.clip(c, -1, 1)))


def main(cfg_path, res_path, out_path):
    cfg = {(d["thrower"], d["drive"]): d for d in json.load(open(cfg_path))["drives"]}
    out = []
    for r in json.load(open(res_path)):
        if not r["include"]:
            continue
        x = next((x for x in r["rows"] if x["metric"] == "Elbow Flexion (deg)"
                  and x["key_frame"] == "power pocket"), None)
        if x is None or x["opencap"] is None or x["vicon_own"] is None:
            continue
        d = cfg[(r["thrower"], r["drive"])]
        i, tv = x["frame"], x["vicon_time"]
        # OpenCap
        t_o, fs, oc = load_trc(d["opencap_trc"])
        _, qo = load_mot(d["opencap_mot"])
        ik_o, _ = ik_landmarks(Model(d["opencap_osim"]), qo, len(t_o), "r")
        sk_o = angle(ik_o["shoulder"][i], ik_o["elbow"][i], ik_o["wrist"][i])
        mk_o = angle(oc["r_shoulder_study"][i], (oc["r_lelbow_study"][i] + oc["r_melbow_study"][i]) / 2,
                     (oc["r_lwrist_study"][i] + oc["r_mwrist_study"][i]) / 2)
        win = slice(max(i - int(0.1 * fs), 0), i + int(0.1 * fs) + 1)
        flex_o = np.asarray(qo["elbow_flex_r"], float)
        # Vicon (IK at its own 200 Hz rate, index nearest the synced instant)
        tm, qv = load_mot(d["vicon_mot"])
        tm = tm - tm[0]
        j = int(np.argmin(abs(tm - tv)))
        vm_model = Model(d["vicon_osim"])
        t_trc, _, vmk = load_trc(d["vicon_trc"])
        vmk = {k: np.array([np.interp(tm, t_trc - t_trc[0], v[:, c]) for c in range(3)]).T
               for k, v in vmk.items()}
        _, ik_v, _ = vicon_landmarks(vm_model, qv, vmk)
        sk_v = angle(ik_v["shoulder"][j], ik_v["elbow"][j], ik_v["wrist"][j])
        tvc, raw = vicon_markers(d["vicon_c3d"])
        k = int(round(tv * 200))
        mk_v = angle(raw["RSHO"][k], raw["RELB"][k], (raw["RWRA"][k] + raw["RWRB"][k]) / 2) \
            if all(m in raw for m in ("RSHO", "RELB", "RWRA", "RWRB")) else np.nan
        flex_v = np.asarray(qv["elbow_flex_r"], float)
        wv = slice(max(j - 20, 0), j + 21)
        out.append(dict(thrower=r["thrower"], drive=r["drive"], ik_oc=x["opencap"], ik_v=x["vicon_own"],
                        sk_oc=float(sk_o), sk_v=float(sk_v), mk_oc=float(mk_o), mk_v=float(mk_v),
                        peak_oc=float(np.nanmax(flex_o[win])), peak_v=float(np.nanmax(flex_v[wv])),
                        peak_dt_oc=float((np.nanargmax(flex_o[win]) + win.start - i) / fs),
                        peak_dt_v=float((np.nanargmax(flex_v[wv]) + wv.start - j) / 200)))
    Path(out_path).write_text(json.dumps(out, indent=1))
    for t in ("T6", "T3"):
        a = [o for o in out if o["thrower"] == t]
        f = lambda k1, k2: np.nanmean([o[k1] - o[k2] for o in a])
        s = lambda k1, k2: np.nanstd([o[k1] - o[k2] for o in a], ddof=1)
        print(f"{t} n={len(a)}  OpenCap - Vicon:  IK coordinate {f('ik_oc','ik_v'):+5.1f} (SD {s('ik_oc','ik_v'):4.1f})"
              f" | skeleton angle {f('sk_oc','sk_v'):+5.1f} ({s('sk_oc','sk_v'):4.1f})"
              f" | markers {f('mk_oc','mk_v'):+5.1f} ({s('mk_oc','mk_v'):4.1f})"
              f" | peak +-0.1 s {f('peak_oc','peak_v'):+5.1f}")
        print(f"      within system: OpenCap IK-markers {f('ik_oc','mk_oc'):+5.1f}, Vicon IK-markers {f('ik_v','mk_v'):+5.1f};"
              f" coordinate-skeleton OpenCap {f('ik_oc','sk_oc'):+5.1f}, Vicon {f('ik_v','sk_v'):+5.1f};"
              f" mean values IK OC {np.mean([o['ik_oc'] for o in a]):.0f} V {np.mean([o['ik_v'] for o in a]):.0f};"
              f" peak offset OC {np.mean([o['peak_dt_oc'] for o in a])*1000:+.0f} ms, V {np.mean([o['peak_dt_v'] for o in a])*1000:+.0f} ms")


if __name__ == "__main__":
    main(*sys.argv[1:4])

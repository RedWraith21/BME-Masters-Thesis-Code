"""Test only: shoulder-to-wrist distance at the power pocket in each system (frame-free, so no
sync error). Elbow flexion of a two-segment arm follows from this distance and the segment
lengths. Usage: python reach.py OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/elbow_pp"]
from compare import vicon_landmarks  # noqa: E402
from ik_model import Model  # noqa: E402
from kp_match import BODY25, trc_keypoints  # noqa: E402
from sync import vicon_markers  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402

NAMES = list(BODY25)


def dist(a, b):
    return float(np.linalg.norm(a - b) * 1000)


def main(out_path):
    cfg = {(d["thrower"], d["drive"]): d
           for d in json.load(open("../config_both_rescale.json"))["drives"]}
    out = []
    for r in json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json")):
        x = next((x for x in r["rows"] if x["metric"] == "Elbow Flexion (deg)"
                  and x["key_frame"] == "power pocket"), None)
        if not r["include"] or x is None or x["vicon_own"] is None:
            continue
        d, i, tv = cfg[(r["thrower"], r["drive"])], x["frame"], x["vicon_time"]
        _, _, oc = load_trc(d["opencap_trc"])
        _, qo = load_mot(d["opencap_mot"])
        jo, _ = ik_landmarks(Model(d["opencap_osim"]), qo, len(oc["r_shoulder_study"]), "r")
        K = trc_keypoints(d["opencap_trc"])[i]
        tm, qv = load_mot(d["vicon_mot"])
        j = int(np.argmin(abs(tm - tm[0] - tv)))
        t_trc, _, vmk = load_trc(d["vicon_trc"])
        vmk = {k: np.array([np.interp(tm - tm[0], t_trc - t_trc[0], v[:, c])
                            for c in range(3)]).T for k, v in vmk.items()}
        _, jv, _ = vicon_landmarks(Model(d["vicon_osim"]), qv, vmk)
        _, raw = vicon_markers(d["vicon_c3d"])
        k = int(round(tv * 200))
        wo = (oc["r_lwrist_study"][i] + oc["r_mwrist_study"][i]) / 2
        out.append(dict(
            thrower=r["thrower"], drive=r["drive"],
            oc_model_GH_W=dist(jo["shoulder"][i], jo["wrist"][i]),
            oc_keypoint_S_W=dist(K[NAMES.index("RShoulder")], K[NAMES.index("RWrist")]),
            oc_marker_S_W=dist(oc["r_shoulder_study"][i], wo),
            v_model_GH_W=dist(jv["shoulder"][j], jv["wrist"][j]),
            v_marker_S_W=dist(raw["RSHO"][k], (raw["RWRA"][k] + raw["RWRB"][k]) / 2)
            if "RWRA" in raw else None))
    json.dump(out, open(out_path, "w"), indent=1)
    for t in ("T6", "T3"):
        a = [o for o in out if o["thrower"] == t]
        print(t, len(a), " ".join(f"{k} {np.nanmean([o[k] or np.nan for o in a]):.0f}"
                                  for k in a[0] if k not in ("thrower", "drive")))


main(*sys.argv[1:])

"""Power-pocket arm from OpenCap's own 2D keypoints: detection confidence, and the elbow angle
re-triangulated with OpenCap's calibration and with the corrected one (Cam1 rotated 2.36 deg).

Usage: python retri.py RESULTS.json DECOMPOSE.json OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixcal import corrected  # noqa: E402
from kp_match import BODY25, detections, match, trc_keypoints  # noqa: E402
from tri import cams, triangulate  # noqa: E402

U = "/path/to/project/source_data/Corrected Drive Data"
WHO = {"T6": "T6", "T3": "T3"}
ARM = ("RShoulder", "RElbow", "RWrist")


def angle(s, e, w):
    a, b = s - e, w - e
    return 180 - np.degrees(np.arccos(np.clip(a @ b / np.linalg.norm(a) / np.linalg.norm(b), -1, 1)))


def main(res_path, dec_path, out_path):
    orig, fixed = cams("T3"), corrected(1)
    dec = {(o["thrower"], o["drive"]): o for o in json.load(open(dec_path))}
    out = []
    for r in json.load(open(res_path)):
        key = (r["thrower"], r["drive"])
        if key not in dec:
            continue
        who, tag = WHO[r["thrower"]], f"{r['thrower']}_Drive{r['drive']}"
        X = trc_keypoints(f"{U}/{who}/{tag}.trc")
        m = [match(orig[c], X, detections(f"{U}/{who}/Cam{c}/OutputPkl/{tag}_keypoints.pkl"),
                   shifts=np.arange(-0.5, 2.51, 0.05)) for c in (0, 1)]
        pp = next(x["frame"] for x in r["rows"] if x["key_frame"] == "power pocket")
        rec = dict(thrower=r["thrower"], drive=r["drive"], offsets=[mm["offset"] for mm in m],
                   reproj=[round(mm["err"], 1) for mm in m])
        ang = {"trc": [], "orig": [], "fixed": []}
        gaps = {"orig": [], "fixed": []}
        conf = []
        for f in (pp - 1, pp, pp + 1):           # power pocket +- 1 frame, medians below
            P = {lab: {} for lab in ("orig", "fixed")}
            for n in ARM:
                j = BODY25[n]
                a, b = m[0]["kp"][f, j], m[1]["kp"][f, j]
                conf.append((n, f - pp, float(a[2]), float(b[2])))
                for lab, cs in (("orig", orig), ("fixed", fixed)):
                    if np.isfinite(a).all() and np.isfinite(b).all():
                        P[lab][n], g = triangulate(cs, a[:2], b[:2]); gaps[lab].append(g)
            t = X[f]
            ang["trc"].append(angle(*(t[list(BODY25).index(n)] for n in ARM)))
            for lab in ("orig", "fixed"):
                if len(P[lab]) == 3:
                    ang[lab].append(angle(*(P[lab][n] for n in ARM)))
        rec.update({f"angle_{k}": float(np.median(v)) if v else None for k, v in ang.items()})
        rec.update({f"gap_{k}": float(np.median(v)) if v else None for k, v in gaps.items()})
        rec["conf_min"] = {n: [round(min(c[2] for c in conf if c[0] == n), 2),
                               round(min(c[3] for c in conf if c[0] == n), 2)] for n in ARM}
        rec["vicon_markers"] = dec[key]["mk_v"]
        rec["ik_gap"] = dec[key]["ik_oc"] - dec[key]["ik_v"]
        out.append(rec)
        print(f"{tag:12s} offsets {rec['offsets']} reproj {rec['reproj']} | angle trc {rec['angle_trc']:5.1f} "
              f"orig {rec['angle_orig']:5.1f} fixed {rec['angle_fixed']:5.1f} | gap mm {rec['gap_orig']:5.0f}->{rec['gap_fixed']:4.0f} | "
              f"min conf (cam0, cam1) {rec['conf_min']}", flush=True)
    Path(out_path).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])

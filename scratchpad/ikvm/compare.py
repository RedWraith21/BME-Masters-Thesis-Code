"""Compare the marker (.trc) and IK (.mot + scaled model) versions of each angle with a
manual reference: joint centers marked by hand on both calibrated camera views at the key
frames and triangulated. Every method's angles are computed by the pipeline's own
per_frame_metrics from that method's landmark positions, so only the landmarks differ."""
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, "/path/to/project/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402

import throw_events as te  # noqa: E402
import throw_metrics as tm  # noqa: E402
from camproj import TRC_FROM_CHECKER, camera  # noqa: E402
from fk import Model, load_mot  # noqa: E402
from prep import BODY25, DATA, SESSION, VID, project, to_checker  # noqa: E402
from safe_pickle import load  # noqa: E402

DIGIT = sys.argv[1]
KEYMAP = {"RS": "RShoulder", "LS": "LShoulder", "RE": "RElbow", "RW": "RWrist",
          "RH": "RHip", "LH": "LHip", "RHEEL": "RHeel"}
ANGLES = ["Elbow Flexion (deg)",
          "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)",
          "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)",
          "Forearm Vertical Angle (deg)", "X-Factor (deg)",
          "Shoulder Line to Drive Line Angle (deg)",
          "Spine Tilt from Vertical Along the Drive Line (deg)",
          "Plant Foot to Drive Line Angle (deg)"]
CIRC = {"Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)", "X-Factor (deg)",
        "Shoulder Line to Drive Line Angle (deg)", "Plant Foot to Drive Line Angle (deg)"}


def read_marks():
    marks = defaultdict(dict)
    for line in open(f"{DIGIT}/marks.txt"):
        if line.startswith("#") or not line.strip():
            continue
        img, pt, X, Y = line.split()
        marks[img][pt] = (float(X), float(Y))
    return marks


def triangulate(cams, uv):
    """Linear triangulation (DLT) of one point from {view: pixel}; returns (point in
    checkerboard mm, ray gap mm)."""
    A, rays = [], []
    for v, (u, w) in uv.items():
        c = cams[v]
        n = cv2.undistortPoints(np.array([[[u, w]]], float), c["intrinsicMat"], c["distortion"]).ravel()
        P = np.hstack([c["rotation"], c["translation"].reshape(3, 1)])
        A += [n[0] * P[2] - P[0], n[1] * P[2] - P[1]]
        center = -c["rotation"].T @ c["translation"].ravel()
        d = c["rotation"].T @ np.array([n[0], n[1], 1.0])
        rays.append((center, d / np.linalg.norm(d)))
    X = np.linalg.svd(np.array(A))[2][-1]
    X = X[:3] / X[3]
    (c1, d1), (c2, d2) = rays
    n = np.cross(d1, d2)
    gap = abs((c2 - c1) @ n) / np.linalg.norm(n)
    return X, gap


def pipeline_capture(trc):
    captured = {}
    original = tm.per_frame_metrics

    def capture(L, drive, lateral, plant, side="r", arm=None):
        series = original(L, drive, lateral, plant, side, arm)
        captured.update(L=L, drive=drive, lateral=lateral, plant=plant)
        return series
    tm.per_frame_metrics = capture
    try:
        per_frame, _, _ = tm.analyze(trc, mot=trc[:-4] + ".mot")
    finally:
        tm.per_frame_metrics = original
    return per_frame, captured


def angles_from(L1, drive, lateral, elbow_flex):
    """The pipeline's angle definitions from one frame of landmarks (arrays of shape (1, 3))."""
    s = tm.per_frame_metrics(L1, drive, lateral, 0, "r", None)
    out = {a: float(np.asarray(s[a])[0]) for a in ANGLES if a in s and s[a] is not None}
    out["Elbow Flexion (deg)"] = elbow_flex
    return out


def flex(sh, el, wr):
    u, f = el - sh, wr - el
    return float(np.degrees(np.arccos(np.clip(u @ f / np.linalg.norm(u) / np.linalg.norm(f), -1, 1))))


def main():
    marks = read_marks()
    rows, checks = [], defaultdict(list)
    for fn in sorted(f for f in os.listdir(DIGIT) if f.endswith("_info.json")):
        info = json.load(open(f"{DIGIT}/{fn}"))
        trial = info["trial"]
        code = trial.split("_")[0]
        sess, ddir = SESSION[code]
        trc = f"{DATA}/{ddir}/{trial}.trc"
        t, fs, M = te.load_trc(trc)
        per_frame, cap = pipeline_capture(trc)
        Lm, drive, lateral = cap["L"], cap["drive"], cap["lateral"]
        cams = {v: camera(f"{VID}/{sess}/Videos/{v}/cameraIntrinsicsExtrinsics.pickle") for v in ("Cam0", "Cam1")}
        shift = np.array(info["shift"])
        model = Model(f"{VID}/{sess}/OpenSimData/Model/LaiUhlrich2022_scaled.osim")
        mot = load_mot(trc[:-4] + ".mot")
        plant_k = per_frame["plant"]["frame"] if isinstance(per_frame.get("plant", {}).get("frame"), int) else None
        for label, k in info["key_frames"].items():
            assert per_frame[{"RB": "reach back", "PP": "power pocket", "REL": "release"}[label]]["frame"] == k
            # manual points -> trc frame
            uv = defaultdict(dict)
            for view in ("Cam0", "Cam1"):
                name = f"{trial}_{label}_{view}"
                x0, y0, _, _, s = info["crops"][name + ".png"]
                kp = load(f"{VID}/{sess}/Videos/{view}/OutputPkl/{trial}_keypoints.pkl")
                det = kp[info["views"][view]["offset"] + k]
                det = np.array(det[0]["pose_keypoints_2d"]).reshape(-1, 3) if det else None
                for pt, (X, Y) in marks.get(name, {}).items():
                    px = (x0 + X / s, y0 + Y / s)
                    uv[pt][view] = px
                    if det is not None and det[BODY25[KEYMAP[pt]], 2] > 0.3:
                        checks[pt].append(np.hypot(*(np.array(px) - det[BODY25[KEYMAP[pt]], :2])))
            P = {}
            for pt, views in uv.items():
                if len(views) == 2:
                    X, gap = triangulate(cams, views)
                    checks["gap_" + pt].append(gap)
                    P[pt] = TRC_FROM_CHECKER @ (X / 1000.0) - shift
            # IK landmarks at frame k
            w = model.pose({n: mot[n][k] for n in mot if n != "time"})
            ik = {"shoulder": w["humerus_r"][1], "other shoulder": w["humerus_l"][1],
                  "elbow": w["ulna_r"][1], "wrist": w["hand_r"][1],
                  "pelvis": np.mean([model.marker(w, m) for m in ("r.ASIS_study", "L.ASIS_study", "r.PSIS_study", "L.PSIS_study")], axis=0),
                  "pelvis line": model.marker(w, "r.ASIS_study") - model.marker(w, "L.ASIS_study"),
                  "C7": model.marker(w, "C7_study"),
                  "plant heel": model.marker(w, "r_calc_study"), "trail heel": model.marker(w, "L_calc_study")}
            ik["right shoulder line"] = ik["shoulder"] - ik["other shoulder"]
            mk = {key: Lm[key][k] for key in ik}
            # plant heel for the plant angle is fixed at the plant frame in the pipeline
            if plant_k is not None:
                mk["plant heel"] = Lm["plant heel"][plant_k]
                wp = model.pose({n: mot[n][plant_k] for n in mot if n != "time"})
                ik["plant heel"] = model.marker(wp, "r_calc_study")
            ref = {}
            if all(p in P for p in ("RS", "LS")):
                ref["shoulder"], ref["other shoulder"] = P["RS"], P["LS"]
                ref["right shoulder line"] = P["RS"] - P["LS"]
                ref["C7"] = (P["RS"] + P["LS"]) / 2              # spine top proxy
            for a, b in (("RE", "elbow"), ("RW", "wrist"), ("RHEEL", "plant heel")):
                if a in P:
                    ref[b] = P[a]
            if all(p in P for p in ("RH", "LH")):
                ref["pelvis"] = (P["RH"] + P["LH"]) / 2
                ref["pelvis line"] = P["RH"] - P["LH"]
            one = lambda d: {key: np.asarray(v, float).reshape(1, 3) for key, v in d.items()}
            a_mk = angles_from(one(mk), drive, lateral, flex(mk["shoulder"], mk["elbow"], mk["wrist"]))
            a_ik = angles_from(one(ik), drive, lateral, float(mot["elbow_flex_r"][k]))
            a_pipe = {a: per_frame[{"RB": "reach back", "PP": "power pocket", "REL": "release"}[label]].get(a) for a in ANGLES}
            # reference: compute only angles whose landmarks exist
            need = {"Elbow Flexion (deg)": ("shoulder", "elbow", "wrist"),
                    "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)": ("shoulder", "elbow"),
                    "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)": ("shoulder", "other shoulder", "elbow"),
                    "Forearm Vertical Angle (deg)": ("elbow", "wrist"),
                    "X-Factor (deg)": ("right shoulder line", "pelvis line"),
                    "Shoulder Line to Drive Line Angle (deg)": ("right shoulder line",),
                    "Spine Tilt from Vertical Along the Drive Line (deg)": ("C7", "pelvis"),
                    "Plant Foot to Drive Line Angle (deg)": ("plant heel", "pelvis")}
            filled = dict(mk)
            filled.update(ref)
            a_ref_all = angles_from(one(filled), drive, lateral,
                                    flex(ref["shoulder"], ref["elbow"], ref["wrist"]) if all(x in ref for x in ("shoulder", "elbow", "wrist")) else np.nan)
            for a in ANGLES:
                ok = all(x in ref for x in need[a]) and (a != "Plant Foot to Drive Line Angle (deg)" or label != "RB")
                rows.append({"trial": trial, "kf": label, "angle": a, "ref": a_ref_all.get(a) if ok else None,
                             "marker": a_mk.get(a), "ik": a_ik.get(a), "workbook": a_pipe.get(a)})
    json.dump(rows, open(f"{DIGIT}/compare_rows.json", "w"), indent=0, default=float)
    print("marking vs OpenCap 2D keypoints (full-res px), median / 90th:")
    for pt in KEYMAP:
        if checks[pt]:
            print(f"  {pt:6s} n={len(checks[pt]):2d} {np.median(checks[pt]):5.1f} / {np.percentile(checks[pt], 90):5.1f}"
                  f"   ray gap mm median {np.median(checks['gap_' + pt]):5.0f}")


if __name__ == "__main__":
    main()

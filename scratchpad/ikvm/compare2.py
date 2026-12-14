"""Marker (.trc) vs IK (.mot + scaled model) angles against a manual video reference, over
every marked key frame.

Reference: joint centers marked by hand on both calibrated views and triangulated. A marked
point is used only when its two camera rays pass within GATE_MM of each other. The reference
elbow is placed on the circle allowed by the upper-arm and forearm lengths (measured from the
reach-back marks, where the arm is fully visible) at the point that best reprojects onto the
marked elbow in both views; reference elbow flexion follows from the shoulder-wrist distance.

Usage: python -I compare2.py OUT.json [raw-elbow] [gate mm]
raw-elbow: use the triangulated elbow mark as is (sensitivity check)."""
import json
import os
import sys
from collections import defaultdict

ARGS = sys.argv[1:]
OUT, RAW_ELBOW = ARGS[0], len(ARGS) > 1 and ARGS[1] == "raw-elbow"
sys.argv = sys.argv[:1] + ["digit"]
sys.path.insert(0, "/path/to/project/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np  # noqa: E402

import throw_events as te  # noqa: E402
from camproj import TRC_FROM_CHECKER, camera  # noqa: E402
from compare import ANGLES, angles_from, flex, pipeline_capture, triangulate  # noqa: E402
from fk import Model, load_mot  # noqa: E402
from prep import DATA, SESSION, VID, project, to_checker  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DIRS = [f"{HERE}/digit", f"{HERE}/digit2"]
GATE_MM = float(ARGS[2]) if len(ARGS) > 2 else 100.0
LABEL = {"RB": "reach back", "PP": "power pocket", "REL": "release"}
NEED = {"Elbow Flexion (deg)": ("RS", "RW"),
        "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)": ("RS", "RW"),
        "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)": ("RS", "LS", "RW"),
        "Forearm Vertical Angle (deg)": ("RS", "RW"),
        "X-Factor (deg)": ("RS", "LS", "RH", "LH"),
        "Shoulder Line to Drive Line Angle (deg)": ("RS", "LS"),
        "Spine Tilt from Vertical Along the Drive Line (deg)": ("RS", "LS", "RH", "LH"),
        "Plant Foot to Drive Line Angle (deg)": ("RHEEL", "RH", "LH")}


def read_marks():
    """{(trial, label): {point: {view: (x, y) original pixels}}} from both marking rounds."""
    marks = defaultdict(lambda: defaultdict(dict))
    for line in open(f"{DIRS[0]}/marks.txt"):         # display coordinates (2x crops)
        if line.startswith("#") or not line.strip():
            continue
        img, pt, X, Y = line.split()
        trial, label, view = img.rsplit("_", 2)
        x0, y0, _, _, s = json.load(open(f"{DIRS[0]}/{trial}_info.json"))["crops"][img + ".png"]
        marks[(trial, label)][pt][view] = (x0 + float(X) / s, y0 + float(Y) / s)
    for line in open(f"{DIRS[1]}/marks_orig.txt"):     # original pixel coordinates
        if line.startswith("#") or not line.strip():
            continue
        img, view, pt, x, y = line.split()
        trial, label = img.rsplit("_", 1)
        marks[(trial, label)][pt][view] = (float(x), float(y))
    return marks


def to_trc(X_mm, shift):
    return TRC_FROM_CHECKER @ (X_mm / 1000.0) - shift


def constrained_elbow(S, W, Lu, Lf, uv, cams, shift):
    """Elbow on the circle |E-S| = Lu, |E-W| = Lf nearest (in both images) to the marked elbow;
    S, W in trc metres. Returns (elbow, flexion deg)."""
    d_vec = W - S
    d = np.linalg.norm(d_vec)
    axis = d_vec / d
    if d >= Lu + Lf:
        return S + axis * Lu, 0.0
    a = (Lu ** 2 - Lf ** 2 + d ** 2) / (2 * d)
    r = np.sqrt(max(Lu ** 2 - a ** 2, 0.0))
    u = np.cross(axis, [0.0, 0.0, 1.0])
    u = u / np.linalg.norm(u)
    v = np.cross(axis, u)
    phi = np.radians(np.arange(0, 360, 0.5))
    E = S + a * axis + r * (np.cos(phi)[:, None] * u + np.sin(phi)[:, None] * v)
    cost = np.zeros(len(phi))
    for view, px in uv.items():
        cost += np.sum((project(cams[view], to_checker(E, shift)) - np.array(px)) ** 2, axis=1)
    inner = np.degrees(np.arccos(np.clip((Lu ** 2 + Lf ** 2 - d ** 2) / (2 * Lu * Lf), -1, 1)))
    return E[int(np.argmin(cost))], 180.0 - inner


def main():
    marks = read_marks()
    infos = {}
    for d in DIRS:
        for f in os.listdir(d):
            if f.endswith("_info.json"):
                info = json.load(open(f"{d}/{f}"))
                infos[info["trial"]] = info
    cams, tri = {}, {}
    for (trial, label), pts in marks.items():
        sess = SESSION[trial.split("_")[0]][0]
        cams.setdefault(sess, {v: camera(f"{VID}/{sess}/Videos/{v}/cameraIntrinsicsExtrinsics.pickle")
                               for v in ("Cam0", "Cam1")})
        shift = np.array(infos[trial]["shift"])
        for pt, views in pts.items():
            if len(views) == 2:
                X, gap = triangulate(cams[sess], views)
                tri[(trial, label, pt)] = (to_trc(X, shift), gap)

    # segment lengths from reach-back marks (arm fully visible), pooled over drives
    seg = defaultdict(list)
    for (trial, label) in marks:
        if label != "RB":
            continue
        got = {p: tri.get((trial, label, p)) for p in ("RS", "RE", "RW")}
        if all(g is not None and g[1] <= GATE_MM for g in got.values()):
            seg["upper"].append(np.linalg.norm(got["RE"][0] - got["RS"][0]))
            seg["fore"].append(np.linalg.norm(got["RW"][0] - got["RE"][0]))
    Lu, Lf = float(np.median(seg["upper"])), float(np.median(seg["fore"]))
    print(f"segment lengths from {len(seg['upper'])} reach-back frames: upper arm "
          f"{Lu * 1000:.0f} mm (IQR {np.subtract(*np.percentile(seg['upper'], [75, 25])) * 1000:.0f}),"
          f" forearm {Lf * 1000:.0f} mm (IQR {np.subtract(*np.percentile(seg['fore'], [75, 25])) * 1000:.0f})")

    rows, gaps = [], defaultdict(list)
    for trial in sorted({t for t, _ in marks}):
        code = trial.split("_")[0]
        sess, ddir = SESSION[code]
        trc = f"{DATA}/{ddir}/{trial}.trc"
        te.load_trc(trc)
        per_frame, cap = pipeline_capture(trc)
        Lm, drive, lateral = cap["L"], cap["drive"], cap["lateral"]
        info = infos[trial]
        shift = np.array(info["shift"])
        model = Model(f"{VID}/{sess}/OpenSimData/Model/LaiUhlrich2022_scaled.osim")
        mot = load_mot(trc[:-4] + ".mot")
        plant_k = per_frame["plant"]["frame"]
        for label, k in info["key_frames"].items():
            if (trial, label) not in marks:
                continue
            assert per_frame[LABEL[label]]["frame"] == k
            w = model.pose({n: mot[n][k] for n in mot if n != "time"})
            ik = {"shoulder": w["humerus_r"][1], "other shoulder": w["humerus_l"][1],
                  "elbow": w["ulna_r"][1], "wrist": w["hand_r"][1],
                  "pelvis": np.mean([model.marker(w, m) for m in
                                     ("r.ASIS_study", "L.ASIS_study", "r.PSIS_study", "L.PSIS_study")], axis=0),
                  "pelvis line": model.marker(w, "r.ASIS_study") - model.marker(w, "L.ASIS_study"),
                  "C7": model.marker(w, "C7_study")}
            ik["right shoulder line"] = ik["shoulder"] - ik["other shoulder"]
            wp = model.pose({n: mot[n][plant_k] for n in mot if n != "time"})
            ik["plant heel"] = model.marker(wp, "r_calc_study")
            mk = {key: Lm[key][k] for key in ik}
            mk["plant heel"] = Lm["plant heel"][plant_k]

            P = {}
            for pt in ("RS", "LS", "RE", "RW", "RH", "LH", "RHEEL"):
                got = tri.get((trial, label, pt))
                if got is not None:
                    gaps[pt].append(got[1])
                    if got[1] <= GATE_MM:
                        P[pt] = got[0]
            ref = {}
            ref_flex = np.nan
            if "RS" in P and "RW" in P:
                elbow_uv = marks[(trial, label)].get("RE", {})
                E, ref_flex = constrained_elbow(P["RS"], P["RW"], Lu, Lf, elbow_uv,
                                                cams[sess], shift)
                if RAW_ELBOW:
                    if "RE" not in P:
                        continue
                    E, ref_flex = P["RE"], flex(P["RS"], P["RE"], P["RW"])
                ref.update(shoulder=P["RS"], elbow=E, wrist=P["RW"])
            if "RS" in P and "LS" in P:
                ref["other shoulder"] = P["LS"]
                ref["right shoulder line"] = P["RS"] - P["LS"]
                ref["C7"] = (P["RS"] + P["LS"]) / 2
            if "RH" in P and "LH" in P:
                ref["pelvis"] = (P["RH"] + P["LH"]) / 2
                ref["pelvis line"] = P["RH"] - P["LH"]
            if "RHEEL" in P and label != "RB":
                ref["plant heel"] = P["RHEEL"]

            def one(dct):
                return {key: np.asarray(v, float).reshape(1, 3) for key, v in dct.items()}
            a_mk = angles_from(one(mk), drive, lateral, flex(mk["shoulder"], mk["elbow"], mk["wrist"]))
            a_ik = angles_from(one(ik), drive, lateral, float(mot["elbow_flex_r"][k]))
            filled = dict(mk)
            filled.update(ref)
            a_ref = angles_from(one(filled), drive, lateral, ref_flex)
            for a in ANGLES:
                ok = all(p in P for p in NEED[a])
                if a == "Plant Foot to Drive Line Angle (deg)":
                    ok = ok and label != "RB"
                rows.append({"trial": trial, "kf": label, "angle": a,
                             "ref": a_ref.get(a) if ok else None,
                             "marker": a_mk.get(a), "ik": a_ik.get(a),
                             "workbook": per_frame[LABEL[label]].get(a)})
    json.dump({"rows": rows, "Lu": Lu, "Lf": Lf, "gate_mm": GATE_MM,
               "gaps": {k: list(map(float, v)) for k, v in gaps.items()}},
              open(OUT, "w"), indent=0, default=float)
    print("ray gap mm (median / 90th / share over gate):")
    for pt, g in gaps.items():
        print(f"  {pt:6s} n={len(g):3d} {np.median(g):5.0f} / {np.percentile(g, 90):5.0f} / "
              f"{np.mean(np.array(g) > GATE_MM):.0%}")


if __name__ == "__main__":
    main()

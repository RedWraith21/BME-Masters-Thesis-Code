"""Refit Vicon torso and pelvis scale factors so the scaled model's markers match the static trial.

The matched recipe scales the torso and pelvis from marker-pair distances, and the static fit of
those scaled markers missed by up to 150 mm (Thrower 6) before the marker placer moved every marker onto
the trial. Here the scaled-only model (the placer's starting point) is posed by the placer's
weighted marker fit, and extra scale factors on chosen bodies are fitted together with the pose.
A body's extra factor multiplies every joint offset frame and marker expressed in that body,
which is how OpenSim's ScaleTool applies a scale.

Usage: python rescale_fit.py SCALED_ONLY.osim STATIC.trc T0 T1 OUT.json [--bodies torso pelvis ...]
"""
import argparse
import copy
import json
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fk import Model  # noqa: E402
from opensim_setup import VIDEO_PLACER  # noqa: E402

TRANSLATIONAL = {"pelvis_tx", "pelvis_ty", "pelvis_tz"}
ARM_BODIES = {"forearm_r": ("ulna_r", "radius_r", "hand_r"), "forearm_l": ("ulna_l", "radius_l", "hand_l")}


def coordinates(path):
    """{name: (lo, hi)} for the independent coordinates (radians / m), patella coupling left out."""
    out = {}
    for c in ET.parse(path).getroot().iter("Coordinate"):
        name = c.get("name")
        if name.endswith("_beta"):
            continue
        lo, hi = (float(v) for v in c.findtext("range").split())
        clamped = (c.findtext("clamped") or "true").strip() == "true"
        out[name] = (lo, hi) if clamped else (-np.inf, np.inf)
    return out


def static_mean(path, t0, t1):
    lines = Path(path).read_text().splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n]
    data = np.array([[float(v) if v else np.nan for v in ln.split("\t")[:2 + 3 * len(names)]]
                     for ln in lines[5:] if ln.strip()])
    keep = (data[:, 1] >= t0 - 1e-9) & (data[:, 1] <= t1 + 1e-9)
    m = np.nanmean(data[keep, 2:], axis=0).reshape(-1, 3)
    return dict(zip(names, m))


def rescaled(base, factors):
    """Copy of a fk.Model with extra per-body scale factors {body: (3,)} applied."""
    m = copy.copy(base)
    joints = []
    for parent, child, pf, cf, kind, axes, name in base.joints:
        pf = (pf[0], pf[1] * factors.get(pf[0], 1.0), pf[2])
        cf = (cf[0], cf[1] * factors.get(cf[0], 1.0), cf[2])
        joints.append((parent, child, pf, cf, kind, axes, name))
    m.joints = joints
    m.markers = {k: (b, loc * factors.get(b, 1.0)) for k, (b, loc) in base.markers.items()}
    return m


def coordinate_tasks(setup):
    """Applied IKCoordinateTasks of a Scale setup's MarkerPlacer: {coordinate: (weight, target)}."""
    out = {}
    for t in ET.parse(setup).getroot().find(".//MarkerPlacer").iter("IKCoordinateTask"):
        if (t.findtext("apply") or "").strip() == "true":
            out[t.get("name")] = (float(t.findtext("weight")), float(t.findtext("value")))
    return out


def fit(base, coords, exp, weights, groups, ctasks=None):
    """Least-squares static pose (and extra log scale factors per group) for the weighted
    marker tasks plus the placer's coordinate tasks {coordinate: (weight, target rad)}, as in
    OpenSim IK (cost = sum w |marker error|^2 + sum w (q - target)^2). groups: [(label, [bodies],
    axes)] with axes 'xyz' (3 factors), 'xy' (one factor on X and Y) or 'u' (one factor)."""
    ctasks = ctasks or {}
    names = list(coords)
    tasks = [m for m, w in weights.items() if w > 0 and m in exp and np.all(np.isfinite(exp[m]))
             and m in base.markers]
    sw = np.sqrt(np.array([weights[m] for m in tasks]))
    target = np.array([exp[m] for m in tasks])
    nscale = sum(3 if ax == "xyz" else 1 for _, _, ax in groups)

    def unpack(x):
        q = {n: (v if n in TRANSLATIONAL else np.degrees(v)) for n, v in zip(names, x[:len(names)])}
        f, k = {}, len(names)
        for _, bodies, ax in groups:
            if ax == "xyz":
                s = np.exp(x[k:k + 3])
            elif ax == "xy":
                s = np.array([np.exp(x[k]), np.exp(x[k]), 1.0])
            else:
                s = np.full(3, np.exp(x[k]))
            k += 3 if ax == "xyz" else 1
            for b in bodies:
                f[b] = s
        return q, f

    def resid(x):
        q, f = unpack(x)
        model = rescaled(base, f) if f else base
        w = model.pose(q)
        pts = np.array([model.marker(w, m) for m in tasks])
        r = ((pts - target) * sw[:, None]).ravel()
        prior = [np.sqrt(wc) * (x[names.index(n)] - v) for n, (wc, v) in ctasks.items()]
        return np.concatenate([r, 1e-3 * x[:len(names)], prior])

    lo = [coords[n][0] for n in names] + [-0.7] * nscale
    hi = [coords[n][1] for n in names] + [0.7] * nscale
    x0 = np.zeros(len(names) + nscale)
    x0[names.index("pelvis_ty")] = float(np.mean([exp[m][1] for m in ("RHJC", "LHJC")]))
    x0[names.index("pelvis_tx")] = float(np.mean([exp[m][0] for m in ("RHJC", "LHJC")]))
    x0[names.index("pelvis_tz")] = float(np.mean([exp[m][2] for m in ("RHJC", "LHJC")]))
    # heading from the ASIS line
    d = exp["RASI"] - exp["LASI"]
    x0[names.index("pelvis_rotation")] = np.arctan2(-d[0], d[2])
    x0 = np.clip(x0, np.array(lo) + 1e-9, np.array(hi) - 1e-9)
    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale="jac", max_nfev=4000)
    q, f = unpack(sol.x)
    model = rescaled(base, f) if f else base
    w = model.pose(q)
    err = {m: float(np.linalg.norm(model.marker(w, m) - exp[m]) * 1000) for m in tasks}
    return q, f, err, model, w


def joint_center(model, world, joint):
    for parent, child, pf, cf, kind, axes, name in model.joints:
        if name == joint:
            Rc, pc = world[child]
            return pc + Rc @ cf[1]
    raise KeyError(joint)


def checks(model, w, q, exp):
    """Anatomical checks of the posed model against the static markers (mm, deg)."""
    jc = {k: joint_center(model, w, j) * 1000 for k, j in (
        ("RGH", "acromial_r"), ("LGH", "acromial_l"), ("RKnee", "walker_knee_r"),
        ("LKnee", "walker_knee_l"), ("RAnkle", "ankle_r"), ("LAnkle", "ankle_l"),
        ("RHip", "hip_r"), ("LHip", "hip_l"), ("RElbow", "elbow_r"), ("LElbow", "elbow_l"))}
    e = {k: v * 1000 for k, v in exp.items()}
    out = {}
    for s in "RL":
        out[f"{s} GH below {s}SHO (mm)"] = e[f"{s}SHO"][1] - jc[f"{s}GH"][1]
        out[f"{s} knee center minus {s}KNE height (mm)"] = jc[f"{s}Knee"][1] - e[f"{s}KNE"][1]
        out[f"{s} knee center height (mm)"] = jc[f"{s}Knee"][1]
        out[f"{s} ankle center height (mm)"] = jc[f"{s}Ankle"][1]
        out[f"{s} GH height (mm)"] = jc[f"{s}GH"][1]
        out[f"{s} GH to knee, vertical (mm)"] = jc[f"{s}GH"][1] - jc[f"{s}Knee"][1]
        out[f"{s} knee to ankle (mm)"] = float(np.linalg.norm(jc[f"{s}Knee"] - jc[f"{s}Ankle"]))
        out[f"{s} elbow flexion, model (deg)"] = q[f"elbow_flex_{s.lower()}"]
        wr = (e[f"{s}WRA"] + e[f"{s}WRB"]) / 2
        a, b = e[f"{s}SHO"] - e[f"{s}ELB"], wr - e[f"{s}ELB"]
        out[f"{s} elbow flexion, markers (deg)"] = 180 - np.degrees(
            np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))
    out["GH spacing (mm)"] = float(np.linalg.norm(jc["RGH"] - jc["LGH"]))
    out["SHO-SHO markers (mm)"] = float(np.linalg.norm(e["RSHO"] - e["LSHO"]))
    out["hip center spacing (mm)"] = float(np.linalg.norm(jc["RHip"] - jc["LHip"]))
    return {k: round(float(v), 1) for k, v in out.items()}


GROUPS = {"torso": ("torso", ["torso"], "xyz"), "pelvis": ("pelvis", ["pelvis"], "xyz"),
          "pelvis_u": ("pelvis", ["pelvis"], "u"),
          "pelvis_xy": ("pelvis", ["pelvis"], "xy"),
          "humerus": ("humerus", ["humerus_r", "humerus_l"], "u"),
          "forearm": ("forearm", list(ARM_BODIES["forearm_r"] + ARM_BODIES["forearm_l"]), "u")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("osim"); ap.add_argument("static"); ap.add_argument("t0", type=float)
    ap.add_argument("t1", type=float); ap.add_argument("out")
    ap.add_argument("--bodies", nargs="*", default=["torso", "pelvis"])
    ap.add_argument("--drop", nargs="*", default=[], help="marker tasks left out of the fit")
    ap.add_argument("--setup", help="Scale setup whose placer coordinate tasks to apply")
    a = ap.parse_args()
    base, coords = Model(a.osim), coordinates(a.osim)
    exp = static_mean(a.static, a.t0, a.t1)
    weights = {m: (0 if m in a.drop else w) for m, w in VIDEO_PLACER.items()}
    res = {}
    full = {m: w for m, w in VIDEO_PLACER.items()}
    for label, groups, wts in (("current", [], full), ("refit", [GROUPS[g] for g in a.bodies], weights)):
        q, f, err, model, w = fit(base, coords, exp, wts, groups,
                                  coordinate_tasks(a.setup) if a.setup else None)
        v = np.array(list(err.values()))
        res[label] = dict(extra={k: np.round(s, 4).tolist() for k, s in f.items()},
                          rms=round(float(np.sqrt(np.mean(v ** 2))), 1),
                          max=round(float(v.max()), 1), worst=max(err, key=err.get),
                          errors={k: round(x, 1) for k, x in sorted(err.items())},
                          checks=checks(model, w, q, exp),
                          pose={k: round(float(x), 2) for k, x in q.items()})
        print(f"{label}: marker RMS {res[label]['rms']} mm, max {res[label]['max']} "
              f"({res[label]['worst']}); extra {res[label]['extra']}")
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

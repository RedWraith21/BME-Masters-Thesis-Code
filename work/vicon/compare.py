"""Agreement between OpenCap and Vicon on one drive, at the same instants, with the same
definitions.

Both systems are measured with throw_metrics.per_frame_metrics on the same model
(LaiUhlrich2022): OpenCap from its own .trc/.mot/scaled .osim, Vicon from the Plug-in Gait
markers and the OpenSim inverse kinematics run on them (opensim_setup.py). Angles come from
each inverse-kinematics skeleton; distances from the markers (as in throw_metrics' ANGLE
SOURCE).

Instants: OpenCap's key frames (throw_metrics.analyze), moved onto the Vicon recording by the
time lag from sync.align. Every Vicon landmark is resampled (linear interpolation) at the
OpenCap frame times plus the lag, so both systems are evaluated on OpenCap's frame grid.

Reference frames, reported both ways:
  own      Vicon in its own lab frame: its own vertical, and its own drive line computed
           from its pelvis over the same frames OpenCap's drive line uses. Differences
           include any difference between the two systems' floors.
  aligned  Vicon rotated and translated into OpenCap's frame (the rigid fit from sync.align)
           and measured against OpenCap's vertical and drive line. Differences are body
           tracking only.
Joint angles (Elbow Flexion) are identical both ways. Everything measured against vertical,
the horizontal plane or the drive line, and heights, can differ between the two.

Usage: python -I compare.py OPENCAP.trc OPENCAP.mot OPENCAP.osim VICON.c3d VICON.trc
           VICON.mot VICON.osim
"""
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from opensim_setup import RECIPES  # noqa: E402
from sync import align  # noqa: E402

from ik_model import Model  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import (  # noqa: E402
    analyze,
    drive_line,
    ik_landmarks,
    landmarks,
    lateral_axis,
    per_frame_metrics,
    plant_step_metrics,
)

# Vicon (Z up) -> OpenSim (Y up), as in opensim_setup.vicon_to_opensim: opensim = C @ vicon
C = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
VECTORS = {"pelvis line", "right shoulder line"}        # directions, not points
PLANT_STEP = ("Plant Foot Stride Length (m)",
              "Plant Foot Offset From Trail Foot Perpendicular to the Drive Line (m)")


def vicon_landmarks(model, coordinates, markers):
    """Landmarks keyed like throw_metrics.landmarks() (markers, already filtered at 12 Hz by
    opensim_setup) and ik_landmarks() (skeleton), right-handed thrower, Vicon time grid.

    A marker frame missing from the recording is filled with that marker on the fitted
    skeleton (a rigid-body fill from the segment's other markers). Returns (L, ik, filled):
    filled = {marker: boolean (n,) frames filled}."""
    bodies, centers = model.pose(coordinates)

    def mk(name):
        return model.marker(bodies, name)

    filled = {}
    markers = dict(markers)
    n = len(next(iter(markers.values())))
    for name in ("RWRA", "RWRB", "RASI", "LASI", "RPSI", "LPSI", "RHEE", "LHEE"):
        if name not in markers:                 # not recorded in the trial at all
            markers[name] = np.full((n, 3), np.nan)
        gap = ~np.isfinite(markers[name]).all(axis=1)
        if gap.any():
            markers[name] = np.where(gap[:, None], mk(name), markers[name])
            filled[name] = gap

    def mean(*names):
        return sum(markers[n] for n in names) / len(names)

    L = {"wrist": mean("RWRA", "RWRB"), "pelvis": mean("RASI", "LASI", "RPSI", "LPSI"),
         "plant heel": markers["RHEE"], "trail heel": markers["LHEE"]}
    ik = {"shoulder": centers["acromial_r"], "other shoulder": centers["acromial_l"],
          "elbow": centers["elbow_r"], "wrist": centers["radius_hand_r"],
          "pelvis": (mk("RASI") + mk("LASI") + mk("RPSI") + mk("LPSI")) / 4,
          "pelvis line": mk("RASI") - mk("LASI"),
          "right shoulder line": centers["acromial_r"] - centers["acromial_l"],
          "C7": mk("C7"), "plant heel": mk("RHEE"), "trail heel": mk("LHEE")}
    return L, ik, filled


def ik_fit(model, coordinates, markers, weights):
    """RMS distance (m) per frame between the skeleton's markers and the recorded markers,
    over the markers the inverse kinematics tracked (weight > 0) and recorded at that frame."""
    bodies, _ = model.pose(coordinates)
    d = np.stack([np.linalg.norm(model.marker(bodies, m) - markers[m], axis=1)
                  for m, w in weights.items() if w > 0 and m in markers and m in model.markers],
                 axis=1)
    return np.sqrt(np.nanmean(d ** 2, axis=1))


def resample(series, t, at):
    """Linear interpolation of {name: (n, 3) or (n,)} from times t to times at."""
    def one(x):
        x = np.asarray(x, float)
        if x.ndim == 1:
            return np.interp(at, t, x, left=np.nan, right=np.nan)
        return np.stack([np.interp(at, t, x[:, k], left=np.nan, right=np.nan)
                         for k in range(x.shape[1])], axis=1)
    return {k: one(v) for k, v in series.items()}


def transform(series, R, p):
    """Rigid transform of landmarks: points R x + p, direction vectors R x."""
    return {k: v @ R.T + (0 if k in VECTORS else p) for k, v in series.items()}


def compare(oc_trc, oc_mot, oc_osim, vicon_c3d, vicon_trc, vicon_mot, vicon_osim,
            vicon_ik_trc=None, recipe="video", vicon_last_frame=None):
    """Key-frame values and whole-swing differences (OpenCap - Vicon), Vicon own and aligned.

    vicon_trc holds the markers the measures use (12 Hz, as for OpenCap's); vicon_ik_trc, the
    inverse kinematics input the fit is judged against (default: vicon_trc); recipe, the
    opensim_setup recipe whose IK weights the fit uses; vicon_last_frame, the last Vicon frame
    (Nexus numbering) the time sync may use.

    Returns dict(frames, times, lag, sync_rms, rows, plant_step, swing, qa)."""
    per_frame, plant_step, qa = analyze(str(oc_trc), "r", mot=str(oc_mot), model=str(oc_osim))
    frames = OrderedDict((k, row["frame"]) for k, row in per_frame.items()
                         if isinstance(row["frame"], (int, np.integer)))
    start, line_end = qa["drive line frames"]
    pull = qa["pull onset frame"]

    # OpenCap: the same series analyze() reports from (checked below)
    t_o, fs, oc_markers = load_trc(oc_trc)
    _, oc_coords = load_mot(oc_mot)
    L_o = landmarks(oc_markers, fs, "r")
    ik_o, _ = ik_landmarks(Model(oc_osim), oc_coords, len(t_o), "r")
    drive_o = drive_line(L_o["pelvis"], start, line_end)
    lateral_o = lateral_axis(drive_o, "r")
    s_o = per_frame_metrics(L_o, drive_o, lateral_o, line_end, "r", ik_o)
    s_o["Elbow Flexion (deg)"] = np.asarray(oc_coords["elbow_flex_r"], float)

    # Vicon, resampled at OpenCap's frame times + lag
    sync = align(vicon_c3d, oc_trc, vicon_last_frame)
    at = (t_o - t_o[0]) + sync["lag"]
    t_v, _, v_markers = load_trc(vicon_trc)
    t_v = t_v - t_v[0]
    tm, v_coords = load_mot(vicon_mot)
    v_model = Model(vicon_osim)
    v_markers = resample(v_markers, t_v, tm - tm[0])
    L_v, ik_v, filled = vicon_landmarks(v_model, v_coords, v_markers)
    if vicon_ik_trc is None:
        ik_markers = v_markers
    else:
        t_k, _, ik_markers = load_trc(vicon_ik_trc)
        ik_markers = resample(ik_markers, t_k - t_k[0], tm - tm[0])
    fit_v = np.interp(at, tm - tm[0], ik_fit(v_model, v_coords, ik_markers,
                                             RECIPES[recipe]["ik"]))
    filled_at = {m: np.interp(at, tm - tm[0], g.astype(float)) > 0 for m, g in filled.items()}
    L_v, ik_v = resample(L_v, tm - tm[0], at), resample(ik_v, tm - tm[0], at)
    flex_v = np.interp(at, tm - tm[0], v_coords["elbow_flex_r"], left=np.nan, right=np.nan)

    drive_v = drive_line(L_v["pelvis"], start, line_end)
    s_own = per_frame_metrics(L_v, drive_v, lateral_axis(drive_v, "r"), line_end, "r", ik_v)
    R = sync["R"] @ C.T                     # OpenSim-frame Vicon -> OpenCap
    L_a, ik_a = transform(L_v, R, sync["p"]), transform(ik_v, R, sync["p"])
    s_al = per_frame_metrics(L_a, drive_o, lateral_o, line_end, "r", ik_a)
    for s in (s_own, s_al):
        s["Elbow Flexion (deg)"] = flex_v

    rows = []
    for key, f in frames.items():
        for metric, reported in per_frame[key].items():
            if metric in ("frame", "time (s)") or metric not in s_o:
                continue
            if reported is None or isinstance(reported, str):
                continue
            digits = 3 if "(m)" in metric else 1
            if abs(round(float(s_o[metric][f]), digits) - reported) > 10 ** -digits:
                raise RuntimeError(f"{metric} at {key}: recomputed OpenCap value "
                                   f"{s_o[metric][f]:.3f} differs from reported {reported}")
            rows.append(dict(key_frame=key, frame=int(f), time=float(t_o[f] - t_o[0]),
                             vicon_time=float(at[f]), metric=metric,
                             opencap=float(s_o[metric][f]), vicon_own=float(s_own[metric][f]),
                             vicon_aligned=float(s_al[metric][f]),
                             vicon_ik_rms=float(fit_v[f]),
                             filled=", ".join(m for m, g in filled_at.items() if g[f])))

    steps = {}
    p_frame = pull if isinstance(pull, (int, np.integer)) else frames["power pocket"]
    for name, L, drive in (("opencap", L_o, drive_o), ("vicon_own", L_v, drive_v),
                           ("vicon_aligned", L_a, drive_o)):
        vals = plant_step_metrics(L, drive, lateral_axis(drive, "r"), line_end, p_frame,
                                  t_o - t_o[0])
        steps[name] = {k: vals[k] for k in PLANT_STEP}
    plant_rows = [dict(metric=k, opencap=steps["opencap"][k], vicon_own=steps["vicon_own"][k],
                       vicon_aligned=steps["vicon_aligned"][k]) for k in PLANT_STEP]

    # whole swing, reach back to release: RMS difference and correlation per metric
    a, b = frames["reach back"], frames.get("release", max(frames.values()))
    swing = []
    for metric in s_o:
        o = np.asarray(s_o[metric][a:b + 1], float)
        for name, s in (("own", s_own), ("aligned", s_al)):
            v = np.asarray(s[metric][a:b + 1], float)
            ok = np.isfinite(o) & np.isfinite(v)
            d = o[ok] - v[ok]                          # OpenCap - Vicon (reference)
            swing.append(dict(metric=metric, frame_of_reference=name, n=int(ok.sum()),
                              mean_diff=float(d.mean()), rms_diff=float(np.sqrt(np.mean(d ** 2))),
                              r=float(np.corrcoef(o[ok], v[ok])[0, 1]) if ok.sum() > 2 else np.nan))

    vertical_tilt = float(np.degrees(np.arccos(np.clip(R[1, 1], -1, 1))))
    return dict(frames=dict(frames), times={k: float(t_o[f] - t_o[0]) for k, f in frames.items()},
                lag=float(sync["lag"]), sync_rms=float(sync["rms"]), vertical_tilt=vertical_tilt,
                drive_angle=float(np.degrees(np.arccos(np.clip(
                    (R @ drive_v) @ drive_o, -1, 1)))),
                rows=rows, plant_step=plant_rows, swing=swing,
                filled={m: float(g.mean()) for m, g in filled_at.items()})


if __name__ == "__main__":
    res = compare(*sys.argv[1:8])
    print(f"lag {res['lag']:.3f} s | sync RMS {res['sync_rms'] * 1000:.0f} mm | vertical tilt "
          f"{res['vertical_tilt']:.1f} deg | drive lines differ by {res['drive_angle']:.1f} deg")
    print("key frames (OpenCap frame, time s):",
          {k: (f, round(res["times"][k], 3)) for k, f in res["frames"].items()})
    for r in res["rows"]:
        print(f"{r['key_frame']:13s} {r['metric'][:58]:58s} OC {r['opencap']:8.3f}  "
              f"V own {r['vicon_own']:8.3f}  V aligned {r['vicon_aligned']:8.3f}  "
              f"V IK {r['vicon_ik_rms'] * 1000:3.0f} mm {r['filled']}")
    for r in res["plant_step"]:
        print(f"{'plant step':13s} {r['metric'][:58]:58s} OC {r['opencap']:8.3f}  "
              f"V own {r['vicon_own']:8.3f}  V aligned {r['vicon_aligned']:8.3f}")

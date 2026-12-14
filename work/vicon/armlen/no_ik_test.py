"""Test only (not adopted): every metric without inverse kinematics, with and without fixed arm
segment lengths, against Vicon (Throwers 3 and 6) and under the two reliability rules.

Variants. All use the pipeline as it was before the IK switch: every key frame and every angle
from OpenCap's augmented markers (throw_metrics.analyze with no .mot / .osim; elbow flexion is
the 3-point marker angle). They differ only in the four arm angles (Elbow Flexion, Side View,
Top-Down, Forearm Vertical):
  markers   augmented markers: acromion shoulder marker, elbow and wrist marker midpoints.
  kp        the triangulated video keypoints (RShoulder, LShoulder, RElbow, RWrist), 12 Hz.
  kp_len    as kp, with the elbow moved, in the plane of the keypoint shoulder, elbow and wrist
            and on the keypoint elbow's side, so that shoulder-elbow and elbow-wrist equal the
            thrower's fixed lengths. Proportions: medians over every frame of every valid drive
            of the raw keypoint distances. Total: 0.332 x height (Winter) where the height is
            known (Throwers 3, 6, 9 and 12); otherwise the keypoint total x the mean height-to-keypoint
            factor of the throwers with a height. A reach longer than the two lengths gives a
            straight arm (0 deg).

Vicon: the IK skeleton and elbow coordinate on OpenCap's frame grid, as in compare.py, at each
variant's own key frames (reach back moves with the marker angle).
Rules: drive-to-drive 1.96 s_w < pooled within-thrower SD; between throwers
sqrt(s_b^2 + s_w^2 / 15) < 0.5 x group SD; each variant's own SDs over the 13 throwers (as the
workbook builds them). s_w, s_b from Bland-Altman 2007. As built (no inclusion rules).
Usage: python no_ik_test.py OUT.json"""
import json
import sys

import numpy as np

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon"]
import throw_metrics as tm  # noqa: E402
from compare import (C, align, load_mot, resample, transform,  # noqa: E402
                     vicon_landmarks)
from ik_model import Model  # noqa: E402
from metrics_export_analyze import THROWERS  # noqa: E402
from throw_events import load_trc, lowpass  # noqa: E402

DATA = "/path/to/project/data"
V = "/path/to/project/work/vicon"
HEIGHT = {"T6": 1.88, "T3": 1.83, "T9": 1.83, "T12": 1.83}     # sessionMetadata height_m
WINTER_ARM = 0.332                                             # (0.186 + 0.146) x height
ARM = ("Elbow Flexion (deg)", "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)",
       "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)",
       "Forearm Vertical Angle (deg)")
TOP_DOWN = ARM[2]
VARIANTS = ("markers", "kp", "kp_len")


def dist(a, b):
    return np.linalg.norm(a - b, axis=-1)


def keypoints(markers, fs):
    out = {}
    for k in ("RShoulder", "LShoulder", "RElbow", "RWrist"):
        x = markers[k].copy()
        for j in range(3):
            bad = ~np.isfinite(x[:, j])
            if bad.any():
                x[bad, j] = np.interp(np.flatnonzero(bad), np.flatnonzero(~bad), x[~bad, j])
        out[k] = lowpass(x, fs)
    return out


def fixed_elbow(S, E, W, a, b):
    """Elbow at distance a from S and b from W, in the S-E-W plane, on E's side."""
    u = W - S
    d = np.linalg.norm(u, axis=1, keepdims=True)
    u = u / d
    v = (E - S) - np.sum((E - S) * u, axis=1, keepdims=True) * u
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    dd = np.clip(d, abs(a - b) + 1e-9, a + b)
    cos = (a ** 2 + dd ** 2 - b ** 2) / (2 * a * dd)
    return S + a * (cos * u + np.sqrt(np.clip(1 - cos ** 2, 0, None)) * v)


def flexion(S, E, W):
    p, q = S - E, W - E
    cos = np.sum(p * q, axis=1) / (np.linalg.norm(p, axis=1) * np.linalg.norm(q, axis=1))
    return 180.0 - np.degrees(np.arccos(np.clip(cos, -1, 1)))


def run_trial(trc, lengths):
    """{variant: (per_frame, plant_step)} and what the Vicon side needs."""
    cap = {}
    original = tm.per_frame_metrics

    def capture(L, drive, lateral, plant, side="r", ik=None):
        cap.update(L=L, drive=drive, lateral=lateral, plant=plant)
        return original(L, drive, lateral, plant, side, ik)

    tm.per_frame_metrics = capture
    try:
        per_frame, step, qa = tm.analyze(trc)
    finally:
        tm.per_frame_metrics = original
    _, fs, mk = load_trc(trc)
    K = keypoints(mk, fs)
    L = cap["L"]
    arm = {}
    for name in ("kp", "kp_len"):
        S, W = K["RShoulder"], K["RWrist"]
        E = K["RElbow"] if name == "kp" else fixed_elbow(S, K["RElbow"], W, *lengths)
        A = dict(L, shoulder=S, elbow=E, wrist=W, **{"other shoulder": K["LShoulder"]})
        s = original(L, cap["drive"], cap["lateral"], cap["plant"], "r", A)
        s["Elbow Flexion (deg)"] = flexion(S, E, W)
        arm[name] = s
    out = {"markers": per_frame}
    for name, s in arm.items():
        pf = {}
        for kf, row in per_frame.items():
            pf[kf] = dict(row)
            if isinstance(row.get("frame"), (int, np.integer)):
                for m in ARM:
                    if isinstance(row.get(m), (int, float)):
                        pf[kf][m] = float(s[m][row["frame"]])
        out[name] = pf
    return out, step, qa, cap


def kp_lengths():
    raw = {}
    for code, folder, _, n, bad, _ in THROWERS:
        ua, fa = [], []
        for d in range(1, n + 1):
            if d in bad:
                continue
            _, _, mk = load_trc(f"{DATA}/{folder}/{code}_Drive{d}.trc")
            ua.append(np.nanmedian(dist(mk["RShoulder"], mk["RElbow"])))
            fa.append(np.nanmedian(dist(mk["RElbow"], mk["RWrist"])))
        raw[code] = (np.median(ua), np.median(fa))
    factor = np.mean([WINTER_ARM * HEIGHT[c] / sum(raw[c]) for c in HEIGHT])
    out = {}
    for c, (a, b) in raw.items():
        total = WINTER_ARM * HEIGHT[c] if c in HEIGHT else factor * (a + b)
        out[c] = (total * a / (a + b), total * b / (a + b))
    return raw, factor, out


def vicon_series(d, cap, qa, trc):
    """Vicon metric series on OpenCap's frame grid (aligned frame), as in compare.py."""
    t_o, _, _ = load_trc(trc)
    sync = align(d["vicon_c3d"], trc, d.get("vicon_last_frame"))
    at = (t_o - t_o[0]) + sync["lag"]
    t_v, _, v_markers = load_trc(d["vicon_trc"])
    tmot, v_coords = load_mot(d["vicon_mot"])
    v_markers = resample(v_markers, t_v - t_v[0], tmot - tmot[0])
    L_v, ik_v, _ = vicon_landmarks(Model(d["vicon_osim"]), v_coords, v_markers)
    L_v, ik_v = resample(L_v, tmot - tmot[0], at), resample(ik_v, tmot - tmot[0], at)
    R = sync["R"] @ C.T
    L_a, ik_a = transform(L_v, R, sync["p"]), transform(ik_v, R, sync["p"])
    s = tm.per_frame_metrics(L_a, cap["drive"], cap["lateral"], cap["plant"], "r", ik_a)
    s["Elbow Flexion (deg)"] = np.interp(at, tmot - tmot[0], v_coords["elbow_flex_r"],
                                         left=np.nan, right=np.nan)
    pull = qa["pull onset frame"]
    p = pull if isinstance(pull, (int, np.integer)) else cap["plant"]
    step = tm.plant_step_metrics(L_a, cap["drive"], cap["lateral"], cap["plant"], p,
                                 t_o - t_o[0])
    return s, step


def circ_mean(x):
    return float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(x))))))


def wrap(x):
    return (np.asarray(x) + 180) % 360 - 180


def thrower_stats(vals, circular):
    """(mean, n, sd) of one thrower's values; Top-Down wrapped about its circular mean."""
    v = np.asarray(vals, float)
    if circular:
        m = circ_mean(v)
        dev = wrap(v - m)
        return m, len(v), float(np.sqrt(np.sum(dev ** 2) / (len(v) - 1)))
    return float(v.mean()), len(v), float(v.std(ddof=1))


def group(values, circular):
    """pooled within-thrower SD and SD of thrower means (13 throwers)."""
    stats = [thrower_stats(v, circular) for v in values.values() if len(v) > 1]
    pooled = np.sqrt(sum((n - 1) * s ** 2 for _, n, s, in stats) / sum(n - 1 for _, n, _ in stats))
    means = np.array([m for m, _, _ in stats])
    if circular:
        means = circ_mean(means) + wrap(means - circ_mean(means))
    return float(pooled), float(np.std(means, ddof=1))


def ba2007(pairs):
    th = np.array([t for t, _ in pairs])
    d = np.array([x for _, x in pairs])
    groups = [d[th == c] for c in sorted(set(th))]
    N, g = len(d), len(groups)
    msw = sum(((x - x.mean()) ** 2).sum() for x in groups) / (N - g)
    msb = sum(len(x) * (x.mean() - d.mean()) ** 2 for x in groups) / (g - 1)
    k = (N ** 2 - sum(len(x) ** 2 for x in groups)) / ((g - 1) * N)
    return float(np.sqrt(msw)), float(np.sqrt(max(0.0, (msb - msw) / k)))


PLAN = [(kf, m) for kf in ("reach back", "plant", "power pocket", "release")
        for m in ("X-Factor (deg)", *ARM, "Shoulder Line to Drive Line Angle (deg)",
                  "Wrist Height (m)", "Spine Tilt from Vertical Along the Drive Line (deg)",
                  "Plant Foot to Drive Line Angle (deg)",
                  "Plant Foot Offset from Pelvis Center Along the Drive Line (m)",
                  "Plant Foot Offset from Pelvis Center Perpendicular to the Drive Line (m)",
                  "Wrist to Pelvis Center Offset Perpendicular to the Drive Line (m)")]


def main(out_path):
    raw, factor, lengths = kp_lengths()
    cfg = {(d["thrower"], d["drive"]): d for f in ("comparison_config_t6_rescale.json",
                                                   "comparison_config_t3_rescale.json")
           for d in json.load(open(f"{V}/{f}"))["drives"]}
    include = {(r["thrower"], r["drive"]): r["include"]
               for r in json.load(open(f"{V}/comparison_results_both_rescale.json"))}
    values = {v: {} for v in VARIANTS}          # (kf, metric) -> {thrower: [values]}
    diffs = {v: {} for v in VARIANTS}           # (kf, metric) -> [(thrower, OC - Vicon)]
    for code, folder, _, n, bad, rb_bad in THROWERS:
        for drive in range(1, n + 1):
            if drive in bad:
                continue
            trc = f"{DATA}/{folder}/{code}_Drive{drive}.trc"
            res, step, qa, cap = run_trial(trc, lengths[code] if code in lengths else None)
            vic = None
            if include.get((code, drive)):
                vic = vicon_series(cfg[(code, drive)], cap, qa, trc)
            for var, pf in res.items():
                rows = [(kf, m, pf[kf].get(m), pf[kf].get("frame")) for kf, m in PLAN
                        if kf in pf]
                rows += [("plant step", m, step[m], None) for m in step if "(ms)" not in m]
                for kf, m, x, f in rows:
                    if not isinstance(x, (int, float)) or (kf == "reach back" and drive in
                                                           rb_bad):
                        continue
                    values[var].setdefault((kf, m), {}).setdefault(code, []).append(x)
                    if vic is None:
                        continue
                    y = vic[1][m] if kf == "plant step" else (
                        vic[0][m][f] if isinstance(f, (int, np.integer)) else None)
                    if y is None or not np.isfinite(y):
                        continue
                    dx = x - y
                    if m == TOP_DOWN:
                        dx = float(wrap(dx))
                    diffs[var].setdefault((kf, m), []).append((code, float(dx)))
        print(code, "done", flush=True)
    summary = {}
    for var in VARIANTS:
        for key, vals in values[var].items():
            if key not in diffs[var]:
                continue
            pooled, gsd = group(vals, key[1] == TOP_DOWN)
            sw, sb = ba2007(diffs[var][key])
            per = {t: float(np.mean([x for c, x in diffs[var][key] if c == t]))
                   for t in ("T6", "T3")}
            summary.setdefault(var, {})[" | ".join(key)] = dict(
                pooled=pooled, gsd=gsd, s_w=sw, s_b=sb, bias=per,
                d2d=1.96 * sw < pooled, btw=float(np.sqrt(sb ** 2 + sw ** 2 / 15)) < 0.5 * gsd)
    json.dump(dict(raw_kp=raw, factor=factor, lengths=lengths, summary=summary),
              open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

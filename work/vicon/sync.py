"""Time-align a Vicon trial with its OpenCap trial and map Vicon markers into OpenCap's frame.

The two systems share no trigger, so the alignment is estimated from the markers themselves
(as in OpenCap's own validation against marker-based capture): for each candidate time lag,
the Vicon markers are sampled at the OpenCap frame times plus the lag, the best rigid
transform (rotation + translation, Kabsch) maps them onto the OpenCap markers on the same
landmarks, and the lag with the smallest root-mean-square distance wins. A coarse search
(one OpenCap frame per step) over every possible lag is refined to 1 ms.

Vicon (Plug-in Gait) and OpenCap markers on the same landmark are not the same point (the
OpenCap markers are estimated by its augmenter), so a residual of a few centimeters remains
even at the true lag; what identifies the lag is that the residual grows quickly away from it.

Usage: python -I sync.py VICON.c3d OPENCAP.trc
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from c3d import read  # noqa: E402

from throw_events import load_trc  # noqa: E402

# Plug-in Gait marker -> OpenCap marker on the same landmark
PAIRS = {
    "RSHO": "r_shoulder_study", "LSHO": "L_shoulder_study", "C7": "C7_study",
    "RELB": "r_lelbow_study", "LELB": "L_lelbow_study",
    "RWRA": "r_lwrist_study", "RWRB": "r_mwrist_study",
    "LWRA": "L_lwrist_study", "LWRB": "L_mwrist_study",
    "RASI": "r.ASIS_study", "LASI": "L.ASIS_study", "RPSI": "r.PSIS_study", "LPSI": "L.PSIS_study",
    "RKNE": "r_knee_study", "LKNE": "L_knee_study",
    "RANK": "r_ankle_study", "LANK": "L_ankle_study",
    "RHEE": "r_calc_study", "LHEE": "L_calc_study", "RTOE": "r_toe_study", "LTOE": "L_toe_study",
}


def vicon_markers(path, last_frame=None):
    """(time s, {label: (n, 3) m}) of a Plug-in Gait .c3d; gaps are NaN. Frames after
    last_frame (Nexus numbering) are dropped."""
    r = read(path)
    pts = r["points"]
    if last_frame is not None:
        pts = pts[:max(int(last_frame) - int(r["first_frame"]) + 1, 0)]
    t = np.arange(pts.shape[0]) / r["rate"]
    scale = 0.001 if str(r["units"]).strip().lower() == "mm" else 1.0
    return t, {lab: pts[:, i] * scale for i, lab in enumerate(r["labels"])
               if not lab.startswith("*")}


def sample(t, x, at):
    """Linear interpolation of a marker trajectory with gaps; NaN outside or next to a gap."""
    out = np.full((len(at), 3), np.nan)
    inside = (at >= t[0]) & (at <= t[-1])
    i = np.clip(np.searchsorted(t, at[inside]) - 1, 0, len(t) - 2)
    w = (at[inside] - t[i]) / (t[i + 1] - t[i])
    out[inside] = x[i] * (1 - w)[:, None] + x[i + 1] * w[:, None]
    return out


def kabsch(src, dst):
    """Rotation R and translation p minimizing |R src + p - dst| over matched rows."""
    cs, cd = src.mean(axis=0), dst.mean(axis=0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    R = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return R, cd - R @ cs


def fit(lag, tv, vicon, to, opencap, names):
    """RMS distance (m), R, p and point count at one lag."""
    src, dst = [], []
    for v, o in names:
        x = sample(tv, vicon[v], to + lag)
        ok = np.isfinite(x).all(axis=1) & np.isfinite(opencap[o]).all(axis=1)
        src.append(x[ok])
        dst.append(opencap[o][ok])
    src, dst = np.concatenate(src), np.concatenate(dst)
    if len(src) < 100:
        return np.inf, None, None, len(src)
    R, p = kabsch(src, dst)
    rms = float(np.sqrt(np.mean(np.sum((src @ R.T + p - dst) ** 2, axis=1))))
    return rms, R, p, len(src)


def align(c3d_path, trc_path, last_frame=None):
    """Time lag, rigid transform and fit quality.

    Returns dict(lag, R, p, rms, n, names, coarse, curve, runner_up): OpenCap time t (from
    the .trc's first frame) is Vicon time t + lag; a Vicon point x maps to OpenCap's frame
    as R x + p; runner_up = the smallest RMS at any lag more than 0.5 s from the best.
    Vicon frames after last_frame (Nexus numbering) are left out.
    """
    tv, vicon = vicon_markers(c3d_path, last_frame)
    to, fs, opencap = load_trc(trc_path)
    to = to - to[0]
    names = [(v, o) for v, o in PAIRS.items() if v in vicon and o in opencap]
    coarse = np.arange(-to[-1] * 0.5, tv[-1] - to[-1] * 0.5, 1.0 / fs)
    curve = np.array([fit(lag, tv, vicon, to, opencap, names)[0] for lag in coarse])
    best = coarse[int(np.argmin(curve))]
    fine = np.arange(best - 1.0 / fs, best + 1.0 / fs, 0.001)
    rms_fine = [fit(lag, tv, vicon, to, opencap, names)[0] for lag in fine]
    lag = float(fine[int(np.argmin(rms_fine))])
    rms, R, p, n = fit(lag, tv, vicon, to, opencap, names)
    second = np.sort(curve[np.abs(coarse - best) > 0.5])[:1]
    return dict(lag=lag, R=R, p=p, rms=rms, n=n, names=names, coarse=coarse, curve=curve,
                runner_up=float(second[0]) if len(second) else np.nan)


def per_marker(result, c3d_path, trc_path):
    """Median distance (m) per marker pair after alignment."""
    tv, vicon = vicon_markers(c3d_path)
    to, _, opencap = load_trc(trc_path)
    to = to - to[0]
    out = {}
    for v, o in result["names"]:
        x = sample(tv, vicon[v], to + result["lag"]) @ result["R"].T + result["p"]
        d = np.linalg.norm(x - opencap[o], axis=1)
        out[v] = float(np.nanmedian(d)) if np.isfinite(d).any() else np.nan
    return out


if __name__ == "__main__":
    res = align(sys.argv[1], sys.argv[2])
    tilt = np.degrees(np.arccos(np.clip(res["R"][1] @ np.array([0, 0, 1.0]), -1, 1)))
    print(f"lag {res['lag']:.3f} s | RMS {res['rms'] * 1000:.0f} mm over {res['n']} points | "
          f"best other lag (>0.5 s away) {res['runner_up'] * 1000:.0f} mm | "
          f"Vicon up vs OpenCap up {tilt:.1f} deg")
    print({k: round(v * 1000) for k, v in per_marker(res, sys.argv[1], sys.argv[2]).items()})

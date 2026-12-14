"""Quality check of a thrower's Vicon trials and their match to the OpenCap drives.

Per trial: length, how much of each Plug-in Gait marker is recorded, the share of frames
whose left and right arm labels are reversed (the shoulder line, RSHO - LSHO, points against
the pelvis line, RASI - LASI or RPSI - LPSI, seen from above: a trunk can twist far from the
pelvis but not past 90 degrees for long), frames where the whole marker set jumps (a
reconstruction or labeling fault: the median marker moves faster than JUMP_SPEED between two
frames), the throwing wrist's peak speed, and -- when an OpenCap drive
with the same number exists -- the time lag, the fit after the rigid alignment, the best fit
at any lag more than 0.5 s away (how clearly the lag is identified), and the angle between
the two systems' vertical axes (see sync.py).

Label swaps: distances between markers on the same segment (or across a joint whose distance
barely changes) do not depend on posture, so each trial's median distance is compared with
the static trial's. A distance off by more than SWAP_MM marks a labeling problem; a pair of
markers whose swapped labels bring every affected distance back within SWAP_MM is reported as
a likely swap.

For the static trial: whether every marker the scaling uses is recorded throughout the
steadiest 0.5 s.

Usage: python -I qa.py VICON_DIR OPENCAP_DIR OPENCAP_PREFIX OUT.json
  e.g. python -I qa.py ".../T6/T6" ".../T6" T6_Drive t6_qa.json
"""
import json
import re
import sys
import warnings
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c3d import read  # noqa: E402
from opensim_setup import PELVIS, RECIPES, RECORDED  # noqa: E402
from sync import align  # noqa: E402

JUMP_SPEED = 5.0          # m/s, median over the recorded markers
WRIST = ("RWRA", "RWRB")
WRISTS = ("RWRA", "RWRB", "LWRA", "LWRB")     # either side: the arm labels may be reversed
MAX_WRIST_SPEED = 40.0    # m/s; faster readings are reconstruction faults, not motion
THROW_WINDOW = (-1.0, 0.2)  # s around the fastest wrist frame
SWAP_MM = 40.0            # mm change of a fixed distance that marks a labeling problem


def _side(pairs):
    return [(f"{s}{a}", f"{s}{b}") for s in "RL" for a, b in pairs]


# Marker pairs whose distance is fixed by anatomy (same segment, or across a joint whose
# motion barely changes it)
FIXED_PAIRS = (
    _side([("SHO", "ELB"), ("UPA", "ELB"), ("ELB", "FRM"), ("ELB", "WRA"), ("ELB", "WRB"),
           ("FRM", "WRA"), ("FRM", "WRB"), ("WRA", "WRB"), ("WRA", "FIN"), ("WRB", "FIN"),
           ("THI", "KNE"), ("KNE", "TIB"), ("KNE", "ANK"), ("TIB", "ANK"), ("ANK", "HEE"),
           ("ANK", "TOE"), ("HEE", "TOE"), ("SHO", "UPA")])
    + [("RASI", "LASI"), ("RPSI", "LPSI"), ("RASI", "RPSI"), ("LASI", "LPSI"), ("RASI", "LPSI"),
       ("LASI", "RPSI"), ("LFHD", "RFHD"), ("LBHD", "RBHD"), ("LFHD", "LBHD"), ("RFHD", "RBHD"),
       ("C7", "T10"), ("C7", "CLAV"), ("CLAV", "STRN"), ("C7", "RBAK"), ("T10", "RBAK"),
       ("RSHO", "LSHO"), ("RSHO", "C7"), ("LSHO", "C7"), ("RSHO", "CLAV"), ("LSHO", "CLAV")]
)


def runs(mask, first_frame):
    """[(first, last)] Nexus frame numbers of each run of True in mask."""
    edges = np.flatnonzero(np.diff(np.r_[0, mask.astype(int), 0]))
    return [(int(a) + first_frame, int(b) - 1 + first_frame)
            for a, b in zip(edges[::2], edges[1::2], strict=True)]


def arm_reversal(pts):
    """(share of judged frames with reversed arm labels, share of frames judged, reversed
    mask per frame)."""
    def flat(a, b):
        if a in pts and b in pts:
            return pts[a][:, :2] - pts[b][:, :2]           # horizontal plane (Vicon Z up)
        return None
    pelvis, back, shoulders = flat("RASI", "LASI"), flat("RPSI", "LPSI"), flat("RSHO", "LSHO")
    if shoulders is None or (pelvis is None and back is None):
        return None, 0.0, None
    if pelvis is None:
        pelvis = back
    elif back is not None:
        pelvis = np.where(np.isfinite(pelvis).all(axis=1)[:, None], pelvis, back)
    dot = np.sum(pelvis * shoulders, axis=1)
    judged = np.isfinite(dot)
    if not judged.any():
        return None, 0.0, None
    return float(np.mean(dot[judged] < 0)), float(judged.mean()), judged & (dot < 0)


def fixed_distances(pts):
    """Median distance (mm) of each FIXED_PAIRS pair recorded together."""
    out = {}
    for a, b in FIXED_PAIRS:
        if a in pts and b in pts:
            d = np.linalg.norm(pts[a] - pts[b], axis=1)
            if np.isfinite(d).sum() >= 10:
                out[(a, b)] = float(np.nanmedian(d)) * 1000
    return out


def label_swaps(pts, static):
    """(likely swaps [(a, b)], remaining distances off [(a, b, trial mm, static mm)])."""
    trial = fixed_distances(pts)
    off = {p: (d, static[p]) for p, d in trial.items()
           if p in static and abs(d - static[p]) > SWAP_MM}
    swaps, explained = [], set()
    suspects = sorted({m for pair in off for m in pair})
    for i, a in enumerate(suspects):
        for b in suspects[i + 1:]:
            swapped = dict(pts)
            swapped[a], swapped[b] = pts[b], pts[a]
            after = fixed_distances({k: swapped[k] for k in {a, b} | {m for p in off for m in p}
                                     if k in swapped})
            touched = [p for p in off if a in p or b in p]
            if touched and all(p in after and abs(after[p] - static[p]) <= SWAP_MM
                               for p in touched):
                swaps.append((a, b))
                explained |= set(touched)
    rest = [(a, b, round(d), round(ref)) for (a, b), (d, ref) in off.items()
            if (a, b) not in explained]
    return swaps, rest


def trial_qa(path, static=None):
    r = read(path)
    rate = float(r["rate"])
    scale = 0.001 if str(r["units"]).strip().lower() == "mm" else 1.0
    labels = [lab for lab in r["labels"] if lab in RECORDED]
    pts = {lab: r["points"][:, r["labels"].index(lab)] * scale for lab in labels}
    n = r["points"].shape[0]
    coverage = {m: float(np.isfinite(pts[m][:, 0]).mean()) if m in pts else 0.0 for m in RECORDED}
    out = dict(frames=n, rate=rate, seconds=n / rate, pig_markers=len(labels),
               unlabeled=sum(1 for lab in r["labels"] if lab not in RECORDED),
               coverage=coverage, jump_frames=0, jump_at=[], wrist_peak_speed=None)
    first = int(r["first_frame"])
    if static is not None:
        out["label_swaps"], out["distances_off"] = label_swaps(pts, static)
    out["arms_reversed"], out["arms_judged"], reversed_mask = arm_reversal(pts)
    out["reversed_frames"] = [] if reversed_mask is None else runs(reversed_mask, first)
    if labels:
        speed = np.stack([np.linalg.norm(np.diff(pts[m], axis=0), axis=1) * rate
                          for m in labels], axis=1)
        with warnings.catch_warnings():                   # frames with no marker at all
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(speed, axis=1)
        jumps = np.nan_to_num(med) > JUMP_SPEED
        out["jump_frames"] = int(jumps.sum())
        out["jump_at"] = runs(np.r_[jumps, False], first)
        wrist = [np.linalg.norm(np.gradient(pts[m], axis=0), axis=1) * rate
                 for m in WRIST if m in pts]
        if wrist and np.isfinite(np.concatenate(wrist)).any():
            out["wrist_peak_speed"] = float(np.nanmax(np.concatenate(wrist)))
        out.update(throw_window(pts, rate, first, jumps))
    return out


def throw_window(pts, rate, first, jumps):
    """The throw (THROW_WINDOW around the fastest plausible wrist frame, either side) and
    how much of each marker is recorded in it."""
    speeds = [np.linalg.norm(np.gradient(pts[m], axis=0), axis=1) * rate
              for m in WRISTS if m in pts]
    if not speeds:
        return {}
    with warnings.catch_warnings():                        # frames with no wrist marker
        warnings.simplefilter("ignore", RuntimeWarning)
        speed = np.nanmax(np.stack(speeds), axis=0)
    bad = np.convolve(np.r_[jumps, False].astype(float), np.ones(5), "same") > 0
    speed = np.where(bad | (speed > MAX_WRIST_SPEED), np.nan, speed)
    if not np.isfinite(speed).any():
        return {}
    k = int(np.nanargmax(speed))
    a = max(0, k + int(THROW_WINDOW[0] * rate))
    b = min(len(speed), k + int(THROW_WINDOW[1] * rate) + 1)
    return dict(throw_frames=(a + first, b - 1 + first),
                throw_coverage={m: float(np.isfinite(x[a:b, 0]).mean()) for m, x in pts.items()})


def static_qa(path):
    """Markers the scaling uses that are missing anywhere in the steadiest 0.5 s, and the
    fixed distances (FIXED_PAIRS) the trials are checked against."""
    r = read(path)
    rate = float(r["rate"])
    scale = 0.001 if str(r["units"]).strip().lower() == "mm" else 1.0
    pts = {lab: r["points"][:, i] * scale for i, lab in enumerate(r["labels"]) if lab in RECORDED}
    needed = {m for rec in RECIPES.values() for _, pairs, _ in rec["scale"]
              for pair in pairs for m in pair}
    needed |= {m for rec in RECIPES.values() for m, w in rec["placer"].items() if w > 0}
    needed = (needed - {"RHJC", "LHJC"}) | set(PELVIS)       # hip centers come from the pelvis
    half = int(round(0.25 * rate))
    speed = np.nanmean([np.linalg.norm(np.gradient(x, axis=0), axis=1)
                        for x in pts.values()], axis=0)
    smooth = np.convolve(np.nan_to_num(speed, nan=1e6), np.ones(2 * half), "same")
    k = int(np.argmin(smooth[half:-half])) + half
    window = slice(k - half, k + half)
    missing = {m: float(1 - np.isfinite(pts[m][window, 0]).mean()) if m in pts else 1.0
               for m in sorted(needed)}
    return dict(window_s=[(k - half) / rate, (k + half) / rate],
                missing={m: f for m, f in missing.items() if f > 0},
                distances=fixed_distances(pts))


def drive_number(path):
    m = re.search(r"Drive\s*0*(\d+)\b", Path(path).stem)
    return int(m.group(1)) if m else None


def run(vicon_dir, opencap_dir, prefix):
    vicon_dir, opencap_dir = Path(vicon_dir), Path(opencap_dir)
    result = dict(trials={}, static={})
    files = sorted(vicon_dir.glob("*.c3d"), key=lambda p: (drive_number(p) or 999, p.name))
    static = None
    for c3d in files:
        if "Cal" in c3d.stem:
            result["static"][c3d.stem] = static_qa(c3d)
            static = static or result["static"][c3d.stem]["distances"]
    for c3d in files:
        if "Cal" in c3d.stem:
            continue
        qa = trial_qa(c3d, static)
        num = drive_number(c3d)
        trc = opencap_dir / f"{prefix}{num}.trc" if num else None
        qa["opencap"] = trc.name if trc is not None and trc.exists() else None
        if qa["opencap"] and qa["pig_markers"]:
            try:
                s = align(c3d, trc)
                R = s["R"]
                qa.update(lag=s["lag"], sync_rms=s["rms"], runner_up=s["runner_up"],
                          sync_points=s["n"],
                          vertical_tilt=float(np.degrees(np.arccos(np.clip(R[1, 2], -1, 1)))))
            except (ValueError, IndexError) as e:
                qa["sync_error"] = str(e)
        result["trials"][c3d.stem] = qa
    return result


if __name__ == "__main__":
    res = run(*sys.argv[1:4])
    for s in res["static"].values():                 # tuple keys are not JSON
        s["distances"] = {f"{a}-{b}": d for (a, b), d in s["distances"].items()}
    Path(sys.argv[4]).write_text(json.dumps(res, indent=1))
    for name, q in res["trials"].items():
        low = sorted((c, m) for m, c in q["coverage"].items() if c < 0.9)
        lag = (f"lag {q['lag']:.3f} s, RMS {q['sync_rms'] * 1000:.0f} mm (next best "
               f"{q['runner_up'] * 1000:.0f}), tilt {q['vertical_tilt']:.1f} deg"
               if "lag" in q else f"no sync ({q.get('sync_error') or 'no OpenCap drive'})")
        print(f"{name}: {q['seconds']:.1f} s, {q['pig_markers']} PiG markers, "
              f"{q['unlabeled']} other labels, {q['jump_frames']} jump frames, arms reversed "
              f"{q['arms_reversed'] if q['arms_reversed'] is not None else float('nan'):.0%} "
              f"(of {q['arms_judged']:.0%} judged), wrist peak "
              f"{q['wrist_peak_speed'] or float('nan'):.1f} m/s | {lag}")
        if low:
            print("   under 90% recorded:", ", ".join(f"{m} {c:.0%}" for c, m in low[:12]))
        tlow = sorted((c, m) for m, c in q.get("throw_coverage", {}).items() if c < 1)
        if tlow:
            print(f"   gaps in the throw {q['throw_frames']}:",
                  ", ".join(f"{m} {c:.0%}" for c, m in tlow[:12]))
        if q["reversed_frames"] and q["arms_reversed"] < 0.5:
            print("   arms reversed at frames:", q["reversed_frames"][:8])
        if q["jump_at"]:
            print("   jumps at frames:", q["jump_at"][:8])
        if q.get("label_swaps"):
            print("   likely label swaps:", q["label_swaps"])
        if q.get("distances_off"):
            print("   fixed distances off (trial vs static mm):", q["distances_off"][:6])
    for name, s in res["static"].items():
        print(f"{name}: steadiest window {s['window_s'][0]:.2f}-{s['window_s'][1]:.2f} s; "
              f"missing in it: {s['missing'] or 'none'}")

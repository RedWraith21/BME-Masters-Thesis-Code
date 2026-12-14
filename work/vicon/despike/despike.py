"""Selective spike removal on the elbow flexion series (test only; not adopted).

Hampel filter: a sample is replaced by the median of the window around it (HALF frames each
side) when it lies further from that median than NSIG scaled MADs (1.4826 x MAD) and at least
FLOOR degrees. One pass; every other sample is unchanged. Settings fixed before any result:
HALF = 6 (0.1 s at 60 Hz, wider than twice the 3-5 frame collapses), NSIG = 3, FLOOR = 5 deg.

install() applies it to both elbow series the pipeline uses: the 12 Hz marker angle that picks
the power pocket (throw_events.elbow_flexion) and the unfiltered IK coordinate that reports
Elbow Flexion and picks reach back (throw_metrics.elbow_flexion_from_mot), plus the OpenCap
elbow coordinate compare.py reads from the .mot. Vicon .mot files are left as they are."""
import os

import numpy as np

SETTINGS = {"half": 6, "nsig": 3.0, "floor": 5.0}
FLAGGED = []          # (series, n flagged) per call, for reporting


def hampel(x, half=6, nsig=3.0, floor=5.0):
    x = np.asarray(x, float)
    out, n, flagged = x.copy(), len(x), np.zeros(len(x), bool)
    for i in range(n):
        w = x[max(0, i - half):min(n, i + half + 1)]
        w = w[np.isfinite(w)]
        if len(w) < 3 or not np.isfinite(x[i]):
            continue
        med = np.median(w)
        scale = 1.4826 * np.median(np.abs(w - med))
        if abs(x[i] - med) > max(nsig * scale, floor):
            out[i], flagged[i] = med, True
    return out, flagged


def install(**settings):
    SETTINGS.update(settings)
    import compare
    import throw_events as te
    import throw_metrics as tm

    marker_flex, mot_flex, load_mot = te.elbow_flexion, tm.elbow_flexion_from_mot, compare.load_mot

    def elbow_flexion(*a, **k):
        y, f = hampel(marker_flex(*a, **k), **SETTINGS)
        FLAGGED.append(("marker", f))
        return y

    def elbow_flexion_from_mot(*a, **k):
        y, f = hampel(mot_flex(*a, **k), **SETTINGS)
        FLAGGED.append(("ik", f))
        return y

    def load_mot_oc(path):
        t, c = load_mot(path)
        if "_Vicon_" not in os.path.basename(str(path)):
            c = dict(c)
            c["elbow_flex_r"] = hampel(c["elbow_flex_r"], **SETTINGS)[0]
        return t, c

    te.elbow_flexion = tm.elbow_flexion = elbow_flexion
    tm.elbow_flexion_from_mot = elbow_flexion_from_mot
    compare.load_mot = load_mot_oc

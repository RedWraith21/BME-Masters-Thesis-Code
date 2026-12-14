"""Check an OpenSim static scaling result: seed-marker errors in the solved static pose, pose,
scale factors, and the anatomical checks of rescale_fit.checks.

Usage: python evaluate.py SCALED_ONLY.osim PLACED.osim STATIC_POSE.mot STATIC.trc T0 T1 FACTORS.xml
"""
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
from fk import Model, load_mot  # noqa: E402
from opensim_setup import VIDEO_PLACER  # noqa: E402
from rescale_fit import checks, static_mean  # noqa: E402

ROT_EXEMPT = {"pelvis_tx", "pelvis_ty", "pelvis_tz"}


def pose(mot):
    d = load_mot(mot)
    q = {}
    for k, v in d.items():
        if k.endswith("/value"):
            n = k.split("/")[-2]
            x = float(np.atleast_1d(v)[0])
            q[n] = x if n in ROT_EXEMPT else np.degrees(x)
    return q


def evaluate(seed_osim, placed_osim, mot, trc, t0, t1, factors_xml):
    exp = static_mean(trc, t0, t1)
    q = pose(mot)
    seed, placed = Model(seed_osim), Model(placed_osim)
    w = seed.pose(q)
    err = {m: float(np.linalg.norm(seed.marker(w, m) - exp[m]) * 1000)
           for m, wt in VIDEO_PLACER.items() if wt > 0 and m in exp and m in seed.markers}
    wp = placed.pose(q)
    sf = {s.findtext("segment"): [round(float(v), 3) for v in s.findtext("scales").split()]
          for s in ET.parse(factors_xml).getroot().iter("Scale")
          if s.findtext("segment") in ("torso", "pelvis", "humerus_r", "ulna_r", "femur_r", "tibia_r")}
    return dict(seed_err=err, pose=q, factors=sf, checks=checks(placed, wp, q, exp))


if __name__ == "__main__":
    a = sys.argv[1:]
    r = evaluate(a[0], a[1], a[2], a[3], float(a[4]), float(a[5]), a[6])
    e = r["seed_err"]
    v = np.array(list(e.values()))
    print("seed errors: RMS %.1f max %.1f (%s)" % (np.sqrt(np.mean(v ** 2)), v.max(), max(e, key=e.get)))
    print(" ", {k: round(x) for k, x in sorted(e.items(), key=lambda kv: -kv[1])})
    q = r["pose"]
    print("pose:", {k: round(q[k], 1) for k in ("pelvis_tilt", "pelvis_list", "hip_flexion_r", "hip_flexion_l",
                                               "knee_angle_r", "knee_angle_l", "lumbar_extension",
                                               "arm_flex_r", "arm_rot_r", "elbow_flex_r", "elbow_flex_l")})
    print("factors:", r["factors"])
    print("checks:", r["checks"])

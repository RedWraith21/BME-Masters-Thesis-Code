"""Joint centers and markers of a scaled LaiUhlrich2022 model at a given pose."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ikvm"))
from fk import Model, load_mot  # noqa: E402

JOINT_CHILD = {"hip_r": "femur_r", "hip_l": "femur_l", "walker_knee_r": "tibia_r",
               "walker_knee_l": "tibia_l", "ankle_r": "talus_r", "ankle_l": "talus_l",
               "mtp_r": "toes_r", "mtp_l": "toes_l", "acromial_r": "humerus_r",
               "acromial_l": "humerus_l", "elbow_r": "ulna_r", "elbow_l": "ulna_l",
               "radius_hand_r": "hand_r", "radius_hand_l": "hand_l", "back": "torso"}
NAMES = {"hip_r": "RHip", "hip_l": "LHip", "walker_knee_r": "RKnee", "walker_knee_l": "LKnee",
         "ankle_r": "RAnkle", "ankle_l": "LAnkle", "mtp_r": "RMTP", "mtp_l": "LMTP",
         "acromial_r": "RGH", "acromial_l": "LGH", "elbow_r": "RElbow", "elbow_l": "LElbow",
         "radius_hand_r": "RWrist", "radius_hand_l": "LWrist", "back": "Lumbar"}


def joint_centers(path, q=None):
    m = Model(path)
    coords = {}
    for j in m.joints:
        for a in j[5]:
            c = a[2] if isinstance(a, tuple) else a
            if c:
                coords[c] = 0.0
    if q:
        coords.update({k: v for k, v in q.items() if k in coords})
    w = m.pose(coords)
    out = {}
    for parent, child, pf, cf, kind, axes, name in m.joints:
        if name in NAMES and child in w:
            Rc, pc = w[child]
            out[NAMES[name]] = pc + Rc @ cf[1]
    for mk in m.markers:
        if m.markers[mk][0] in w:
            out[mk] = m.marker(w, mk)
    return out


def static_pose(mot_path):
    """Coordinates from an OpenSim states .mot (radians, /jointset/... columns) in .mot units
    expected by fk.Model.pose (deg for rotations, m for translations)."""
    d = load_mot(mot_path)
    out = {}
    for k, v in d.items():
        if not k.endswith("/value"):
            continue
        name = k.split("/")[-2]
        val = float(np.mean(np.atleast_1d(v)))
        out[name] = val if name in ("pelvis_tx", "pelvis_ty", "pelvis_tz") else np.degrees(val)
    return out

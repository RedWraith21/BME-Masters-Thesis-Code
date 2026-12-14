"""Shoulder-model handling for the pipeline's own FK (test copy, nothing edited on disk): scapula
translations sh_t* are lengths, and the glenohumeral joint center stands in for acromial_*.
Importing this module applies it to ik_model and, if it is importable, the ikvm fk module."""
import sys

import ik_model

SH_T = {f"sh_t{a}_{s}" for a in "xyz" for s in "rl"}
ik_model.TRANSLATIONAL = set(ik_model.TRANSLATIONAL) | SH_T
_pose = ik_model.Model.pose


def pose(self, coordinates):
    bodies, centers = _pose(self, coordinates)
    for s in "rl":
        if f"acromial_{s}" not in centers and f"glenohumeral_{s}" in centers:
            centers[f"acromial_{s}"] = centers[f"glenohumeral_{s}"]
    return bodies, centers


ik_model.Model.pose = pose
if "fk" in sys.modules:
    sys.modules["fk"].TRANSLATIONAL = set(sys.modules["fk"].TRANSLATIONAL) | SH_T

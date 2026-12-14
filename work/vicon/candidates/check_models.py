"""Scaled candidate models: arm joint-center lengths vs the adopted lengths, keypoint markers at
the joint centers, and the base models vs OpenCap's own scaled models (Throwers 9 and 12).
Usage: python check_models.py"""
import json
import sys
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, "/path/to/project/work")
from ik_model import Model  # noqa: E402

U = "/path/to/project/source_data/Vicon Masters Thesis/OpenSim Candidates"
L = json.load(open("arm_lengths.json"))
OC = {"T9": "/path/to/project/data/T9", "T12": "/path/to/project/data/T12"}


def lengths(path):
    m = Model(path)
    coords = {j: np.zeros(1) for jt in m.joints for j in
              ([a[2] for a in jt["axes"] if a[2]] if jt["kind"] == "CustomJoint"
               else jt["axes"] if jt["kind"] == "PinJoint" else [])}
    _, c = m.pose(coords)
    return (np.linalg.norm(c["acromial_r"] - c["elbow_r"]) * 1000,
            np.linalg.norm(c["elbow_r"] - c["radius_hand_r"]) * 1000)


def scales(path):
    return {b.get("name"): float(g.findtext("scale_factors").split()[0])
            for b in ET.parse(path).getroot().iter("Body")
            for g in [b.find("attached_geometry/Mesh")] if g is not None}


for code in ("T6", "T3", "T9", "T12"):
    p = f"{U}/scale_arm/{code}/LaiUhlrich2022_scaled.osim"
    ua, fa = lengths(p)
    loc = {m.get("name"): m.findtext("location") for m in ET.parse(p).getroot().iter("Marker")
           if m.get("name") in ("RElbow", "RWrist", "LElbow", "LWrist")}
    print(f"{code} arm model {ua:.1f} / {fa:.1f}  target {L[code]['upper_arm_mm']:.1f} / "
          f"{L[code]['forearm_mm']:.1f}  keypoint markers {loc}")
for code, d in OC.items():
    a, b = scales(f"{U}/scale_base/{code}/LaiUhlrich2022_scaled.osim"), \
        scales(f"{d}/LaiUhlrich2022_scaled.osim")
    diff = max(abs(a[k] - b[k]) for k in a if k in b)
    print(f"{code} base model vs OpenCap's: max body scale difference {diff:.4f}; arm "
          f"{lengths(f'{U}/scale_base/{code}/LaiUhlrich2022_scaled.osim')} vs "
          f"{lengths(f'{d}/LaiUhlrich2022_scaled.osim')}")

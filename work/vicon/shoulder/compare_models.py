"""Replication check: body scale factors and marker locations of a rebuilt scaled model vs the
scaled model OpenCap produced. Usage: python compare_models.py OURS.osim THEIRS.osim"""
import sys
import xml.etree.ElementTree as ET

import numpy as np


def scales(path):
    out = {}
    for b in ET.parse(path).getroot().iter("Body"):
        g = b.find("attached_geometry/Mesh")
        if g is not None:
            out[b.get("name")] = np.array([float(v) for v in g.findtext("scale_factors").split()])
    return out


def markers(path):
    return {m.get("name"): np.array([float(v) for v in m.findtext("location").split()])
            for m in ET.parse(path).getroot().iter("Marker")}


a, b = sys.argv[1:3]
sa, sb = scales(a), scales(b)
d = {k: float(np.max(np.abs(sa[k] - sb[k]))) for k in sa if k in sb}
worst = sorted(d.items(), key=lambda kv: -kv[1])[:5]
print("bodies", len(d), "max |scale diff|", round(max(d.values()), 4), "worst",
      [(k, round(v, 4)) for k, v in worst])
ma, mb = markers(a), markers(b)
dm = {k: float(np.linalg.norm(ma[k] - mb[k]) * 1000) for k in ma if k in mb}
worst = sorted(dm.items(), key=lambda kv: -kv[1])[:5]
print("markers", len(dm), "median mm", round(float(np.median(list(dm.values()))), 2), "worst",
      [(k, round(v, 1)) for k, v in worst])

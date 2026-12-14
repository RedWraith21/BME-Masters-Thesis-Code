"""Forward kinematics of an OpenSim .osim model (CustomJoint, PinJoint, WeldJoint) from .mot
coordinates: world pose of every body, and world positions of the model's markers."""
import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline

TRANSLATIONAL = {"pelvis_tx", "pelvis_ty", "pelvis_tz"}


def _vec(text):
    return np.array([float(v) for v in text.split()])


def _rot(axis, angle):
    """Rotation matrix about a unit axis by angle (rad), Rodrigues."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k


def _xyz_body(e):
    """OpenSim frame orientation: body-fixed X-Y-Z rotation sequence (rad)."""
    return _rot([1, 0, 0], e[0]) @ _rot([0, 1, 0], e[1]) @ _rot([0, 0, 1], e[2])


def _function(node):
    """A callable for an OpenSim Function element."""
    tag = node.tag
    if tag == "LinearFunction":
        a, b = _vec(node.findtext("coefficients"))
        return lambda x: a * x + b
    if tag == "PolynomialFunction":
        c = _vec(node.findtext("coefficients"))      # highest order first
        return lambda x: np.polyval(c, x)
    if tag == "Constant":
        v = float(node.findtext("value"))
        return lambda x: v + 0 * x
    if tag == "SimmSpline":
        s = CubicSpline(_vec(node.findtext("x")), _vec(node.findtext("y")), bc_type="natural")
        return s
    if tag == "MultiplierFunction":
        scale = float(node.findtext("scale"))
        inner = _function(next(iter(node.find("function"))))
        return lambda x: scale * inner(x)
    raise ValueError(f"unsupported function {tag}")


class Model:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.joints = []        # (parent body, child body, parent offset, child offset, kind, axes)
        for j in root.iter():
            if j.tag not in ("CustomJoint", "PinJoint", "WeldJoint"):
                continue
            frames = {}
            for f in j.iter("PhysicalOffsetFrame"):
                frames[f.get("name")] = (f.findtext("socket_parent").split("/")[-1],
                                         _vec(f.findtext("translation")),
                                         _xyz_body(_vec(f.findtext("orientation"))))
            pf, cf = frames[j.findtext("socket_parent_frame")], frames[j.findtext("socket_child_frame")]
            axes = []
            if j.tag == "CustomJoint":
                for ta in j.iter("TransformAxis"):
                    coord = (ta.findtext("coordinates") or "").split()
                    func = next(c for c in ta if c.tag not in ("coordinates", "axis"))
                    axes.append((ta.get("name"), _vec(ta.findtext("axis")),
                                 coord[0] if coord else None, _function(func)))
            elif j.tag == "PinJoint":
                axes = [next(c.get("name") for c in j.iter("Coordinate"))]
            self.joints.append((pf[0], cf[0], pf, cf, j.tag, axes, j.get("name")))
        self.markers = {m.get("name"): (m.findtext("socket_parent_frame").split("/")[-1],
                                        _vec(m.findtext("location")))
                        for m in root.iter("Marker")}

    def pose(self, q):
        """{body: (R world, p world)} for one frame; q = {coordinate: value} in .mot units
        (deg for rotations, m for translations)."""
        val = {k: (v if k in TRANSLATIONAL else np.radians(v)) for k, v in q.items()}
        world = {"ground": (np.eye(3), np.zeros(3))}
        pending = list(self.joints)
        while pending:
            for jt in list(pending):
                parent, child, pf, cf, kind, axes, _ = jt
                if parent not in world:
                    continue
                needed = [a[2] for a in axes if kind == "CustomJoint" and a[2]] or \
                    (axes if kind == "PinJoint" else [])
                if any(c not in val for c in needed):       # e.g. patella (coupled coordinate)
                    pending.remove(jt)
                    continue
                Rb, pb = world[parent]
                # parent offset frame in world
                Rp, pp = Rb @ pf[2], pb + Rb @ pf[1]
                if kind == "CustomJoint":
                    Rj, tj = np.eye(3), np.zeros(3)
                    for name, axis, coord, func in axes:
                        x = func(val[coord]) if coord else func(0.0)
                        if name.startswith("rotation"):
                            Rj = Rj @ _rot(axis, float(x))
                        else:
                            tj = tj + float(x) * axis / np.linalg.norm(axis)
                elif kind == "PinJoint":
                    Rj, tj = _rot([0, 0, 1], val[axes[0]]), np.zeros(3)
                else:
                    Rj, tj = np.eye(3), np.zeros(3)
                Rc_off, pc_off = Rp @ Rj, pp + Rp @ tj          # child offset frame in world
                Rc = Rc_off @ cf[2].T                            # child body = offset * inverse
                pc = pc_off - Rc @ cf[1]
                world[child] = (Rc, pc)
                pending.remove(jt)
        return world

    def marker(self, world, name):
        body, loc = self.markers[name]
        R, p = world[body]
        return p + R @ loc


def load_mot(path):
    with open(path) as fh:
        for line in fh:
            if line.startswith("endheader"):
                break
        cols = fh.readline().split()
        data = np.atleast_2d(np.loadtxt(fh))
    return {n: data[:, i] for i, n in enumerate(cols)}

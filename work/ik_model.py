"""
Forward kinematics of an OpenSim model (.osim) driven by an inverse-kinematics
.mot: the world position and orientation of every body, joint center and
model marker at every frame. Used to measure angles on the OpenCap skeleton
(see ANGLE SOURCE in throw_metrics.py).

Supports the joint and function types of OpenCap's LaiUhlrich2022 model:
CustomJoint (rotations about their axes in order, each about the axis as
already turned by the previous ones; translations along the parent offset
frame's axes), PinJoint (rotation about the joint frame's Z axis), WeldJoint;
LinearFunction, PolynomialFunction, Constant, SimmSpline, MultiplierFunction.
Joints with a coordinate the .mot does not hold (the patella's coupled
coordinate) are skipped, together with the bodies beyond them.

Units: .mot rotations in degrees, translations in meters (OpenCap's format).
Positions are in the .mot's ground frame, which is the .trc's frame.
"""

import xml.etree.ElementTree as ET

import numpy as np
from scipy.interpolate import CubicSpline

TRANSLATIONAL = {"pelvis_tx", "pelvis_ty", "pelvis_tz"}


def _vec(text):
    return np.array([float(v) for v in text.split()])


def _rot(axis, angle):
    """Rotation matrices (n, 3, 3) about a fixed axis by angles (n,) in radians."""
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    s, c = np.sin(angle)[:, None, None], np.cos(angle)[:, None, None]
    return np.eye(3) + s * k + (1 - c) * (k @ k)


def _frame_orientation(e):
    """OpenSim frame orientation: body-fixed X-Y-Z rotations (rad), one matrix (3, 3)."""
    one = np.zeros(1)
    return (_rot([1, 0, 0], one + e[0]) @ _rot([0, 1, 0], one + e[1])
            @ _rot([0, 0, 1], one + e[2]))[0]


def _function(node):
    """A vectorized callable for an OpenSim Function element."""
    tag = node.tag
    if tag == "LinearFunction":
        a, b = _vec(node.findtext("coefficients"))
        return lambda x: a * x + b
    if tag == "PolynomialFunction":
        c = _vec(node.findtext("coefficients"))      # highest order first
        return lambda x: np.polyval(c, x)
    if tag == "Constant":
        v = float(node.findtext("value"))
        return lambda x: np.full_like(x, v)
    if tag == "SimmSpline":
        return CubicSpline(_vec(node.findtext("x")), _vec(node.findtext("y")),
                           bc_type="natural")
    if tag == "MultiplierFunction":
        scale = float(node.findtext("scale"))
        inner = _function(next(iter(node.find("function"))))
        return lambda x: scale * inner(x)
    raise ValueError(f"unsupported OpenSim function {tag}")


class Model:
    """An .osim model's joint tree and markers."""

    def __init__(self, path):
        root = ET.parse(path).getroot()
        self.joints = []
        for j in root.iter():
            if j.tag not in ("CustomJoint", "PinJoint", "WeldJoint"):
                continue
            frames = {f.get("name"): (f.findtext("socket_parent").split("/")[-1],
                                      _vec(f.findtext("translation")),
                                      _frame_orientation(_vec(f.findtext("orientation"))))
                      for f in j.iter("PhysicalOffsetFrame")}
            parent = frames[j.findtext("socket_parent_frame")]
            child = frames[j.findtext("socket_child_frame")]
            if j.tag == "CustomJoint":
                axes = []
                for ta in j.iter("TransformAxis"):
                    coord = (ta.findtext("coordinates") or "").split()
                    func = next(c for c in ta if c.tag not in ("coordinates", "axis"))
                    axes.append((ta.get("name").startswith("rotation"),
                                 _vec(ta.findtext("axis")), coord[0] if coord else None,
                                 _function(func)))
            elif j.tag == "PinJoint":
                axes = [next(c.get("name") for c in j.iter("Coordinate"))]
            else:
                axes = []
            self.joints.append(dict(name=j.get("name"), kind=j.tag, parent=parent,
                                    child=child, axes=axes))
        self.markers = {m.get("name"): (m.findtext("socket_parent_frame").split("/")[-1],
                                        _vec(m.findtext("location")))
                        for m in root.iter("Marker")}

    def pose(self, coordinates):
        """World pose of every reachable body and joint center for every frame.

        coordinates: {name: array (n,)} in .mot units. Returns (bodies, centers):
        bodies {body: (R (n, 3, 3), p (n, 3))}, centers {joint: p (n, 3)}.
        """
        q = {k: (np.asarray(v, float) if k in TRANSLATIONAL else np.radians(v))
             for k, v in coordinates.items() if k != "time"}
        n = len(next(iter(q.values())))
        bodies = {"ground": (np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3)))}
        centers = {}
        pending = list(self.joints)
        while pending:
            progressed = False
            for jt in list(pending):
                (pbody, ptrans, porient), (cbody, ctrans, corient) = jt["parent"], jt["child"]
                if pbody not in bodies:
                    continue
                pending.remove(jt)
                progressed = True
                if jt["kind"] == "CustomJoint":
                    needed = [c for _, _, c, _ in jt["axes"] if c]
                elif jt["kind"] == "PinJoint":
                    needed = jt["axes"]
                else:
                    needed = []
                if any(c not in q for c in needed):           # coupled coordinate
                    continue
                Rb, pb = bodies[pbody]
                Rp, pp = Rb @ porient, pb + Rb @ ptrans          # parent offset frame
                Rj, tj = np.broadcast_to(np.eye(3), (n, 3, 3)), np.zeros((n, 3))
                if jt["kind"] == "CustomJoint":
                    for is_rotation, axis, coord, func in jt["axes"]:
                        x = func(q[coord]) if coord else func(np.zeros(n))
                        if is_rotation:
                            Rj = Rj @ _rot(axis, np.asarray(x, float))
                        else:
                            tj = tj + np.asarray(x, float)[:, None] * axis / np.linalg.norm(axis)
                elif jt["kind"] == "PinJoint":
                    Rj = _rot([0, 0, 1], q[jt["axes"][0]])
                Rc_off = Rp @ Rj                                  # child offset frame
                pc_off = pp + np.einsum("nij,nj->ni", Rp, tj)
                Rc = Rc_off @ corient.T
                bodies[cbody] = (Rc, pc_off - np.einsum("nij,j->ni", Rc, ctrans))
                centers[jt["name"]] = pc_off
            if not progressed:
                break
        return bodies, centers

    def marker(self, bodies, name):
        """World position (n, 3) of a model marker."""
        body, loc = self.markers[name]
        R, p = bodies[body]
        return p + np.einsum("nij,j->ni", R, loc)

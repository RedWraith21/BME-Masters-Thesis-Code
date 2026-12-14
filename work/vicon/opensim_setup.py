"""Write everything OpenSim needs to scale the LaiUhlrich2022 model to a Vicon (Plug-in Gait)
static trial and run inverse kinematics on that thrower's Vicon drives, plus one check that
reproduces OpenCap's own IK for a drive, then a script that runs it all inside the OpenSim GUI.

Two recipes, both on OpenCap's generic LaiUhlrich2022 model and its scaling template
(opencap-core, opensimPipeline), with Plug-in Gait markers in place of OpenCap's markers:
  video  (default) OpenCap's video pipeline, matched as closely as the marker sets allow:
         femur and pelvis width scaled from hip joint centers, OpenCap's video marker
         placement and IK weights (Setup_IK.xml) on the corresponding markers, markers OpenCap
         does not have (CLAV, STRN, T10, arm wands) left out of the IK, and the IK input
         low-passed at 30 Hz, OpenCap's default for non-gait trials.
  mocap  The first Vicon run (kept as a sensitivity check): femur and pelvis width scaled from
         ASIS distances, OpenCap's lab motion-capture IK weights (Setup_IK_Mocap.xml), IK
         input low-passed at 12 Hz.
Hip joint centers (RHJC, LHJC) come from Harrington et al. (2007, J Biomech 40:595-602): the
regression is applied once in the static trial's pelvis frame, and the centers are carried
into every frame by a rigid fit of the pelvis markers recorded in that frame (at least three).

Vicon markers are converted to OpenSim's frame (Y up, meters), short gaps (<= 50 ms) are
filled with a cubic spline and every continuous stretch is low-pass filtered (zero-phase
Butterworth). Each drive gets the IK input .trc (the recipe's cutoff) and, when that cutoff is
not 12 Hz, a second .trc at 12 Hz for marker-based measures, the cutoff used for OpenCap's
markers in throw_events.py.

OpenCap's generic model, marker set and setup templates are read from an opencap-core checkout
(github.com/stanfordnmbl/opencap-core, tested at commit e5d29f12): the folder named by the
OPENCAP_CORE environment variable, or opencap-core/ next to this repository's folder.

Usage: python -I opensim_setup.py THROWER STATIC.c3d OUT_DIR WINDOWS_OUT_DIR [--recipe video|mocap]
                                  [--drives D:VICON.c3d ...] [--check NAME OPENCAP.trc OPENCAP.osim]
                                  [--mass KG] [--height M] [--exclude EXCLUSIONS.json]
"""
import argparse
import copy
import json
import os
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.signal import butter, filtfilt

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c3d import read  # noqa: E402

HERE = Path(__file__).resolve().parent
# OpenCap's generic model, marker set and setup templates, from opencap-core's opensimPipeline folder
CORE = Path(os.environ.get("OPENCAP_CORE", HERE.parents[2] / "opencap-core")) / "opensimPipeline"
SOURCE_DIR = {"LaiUhlrich2022.osim": "Models", "LaiUhlrich2022_markers_mocap.xml": "Models",
              "Setup_scaling_LaiUhlrich2022.xml": "Scaling", "Setup_IK.xml": "IK",
              "Setup_IK_Mocap.xml": "IK"}


def core_file(name):
    """Path of one opencap-core file; exits with a clear message if the checkout is missing."""
    path = CORE / SOURCE_DIR[name] / name
    if not path.exists():
        sys.exit(f"{path} not found: set OPENCAP_CORE to an opencap-core checkout")
    return path


FC_MARKERS, GAP_S = 12.0, 0.05

# Plug-in Gait marker -> OpenCap lab marker whose generic location it starts from, or
# (body, location). Starting locations only seed the marker placement step, which moves every
# marker to the static trial. Hip centers start at the generic model's hip joints, on the
# pelvis as in OpenCap's video marker set.
PIG = {
    "C7": "C7", "RSHO": "R_Shoulder", "LSHO": "L_Shoulder",
    "CLAV": ("torso", (0.06, 0.40, 0.0)), "STRN": ("torso", (0.12, 0.22, 0.0)),
    "T10": ("torso", (-0.13, 0.22, 0.0)), "RBAK": ("torso", (-0.10, 0.32, 0.08)),
    "RASI": "r.ASIS", "LASI": "L.ASIS", "RPSI": "r.PSIS", "LPSI": "L.PSIS",
    "RHJC": ("pelvis", (-0.056, -0.078, 0.077)), "LHJC": ("pelvis", (-0.056, -0.078, -0.077)),
    "RTHI": ("femur_r", (0.0, -0.22, 0.07)), "LTHI": ("femur_l", (0.0, -0.22, -0.07)),
    "RKNE": "r_knee", "LKNE": "L_knee",
    "RTIB": ("tibia_r", (0.0, -0.22, 0.06)), "LTIB": ("tibia_l", (0.0, -0.22, -0.06)),
    "RANK": "r_ankle", "LANK": "L_ankle",
    "RHEE": "r_calc", "LHEE": "L_calc", "RTOE": "r_toe", "LTOE": "L_toe",
    "RUPA": ("humerus_r", (0.0, -0.15, 0.04)), "LUPA": ("humerus_l", (0.0, -0.15, -0.04)),
    "RELB": "R_elbow_lat", "LELB": "L_elbow_lat",
    "RFRM": ("radius_r", (0.0, -0.12, 0.03)), "LFRM": ("radius_l", (0.0, -0.12, -0.03)),
    "RWRA": "R_wrist_radius", "RWRB": "R_wrist_ulna",
    "LWRA": "L_wrist_radius", "LWRB": "L_wrist_ulna",
    "RFIN": ("hand_r", (0.0, -0.08, 0.0)), "LFIN": ("hand_l", (0.0, -0.08, 0.0)),
    "LFHD": ("torso", (0.10, 0.62, -0.05)), "RFHD": ("torso", (0.10, 0.62, 0.05)),
    "LBHD": ("torso", (-0.05, 0.62, -0.05)), "RBHD": ("torso", (-0.05, 0.62, 0.05)),
}
RECORDED = [m for m in PIG if m not in ("RHJC", "LHJC")]
PELVIS = ("RASI", "LASI", "RPSI", "LPSI")


def _both(weights):
    """Copy the right-side weights to the matching left-side markers."""
    out = dict(weights)
    for m, w in weights.items():
        if m[0] == "R" and m not in ("RBAK",):
            out.setdefault("L" + m[1:], w)
    return out


# OpenCap video IK (Setup_IK.xml): pelvis 25, hip centers 25, knee/ankle/toe/5th metatarsal 30,
# heel (calcaneus) 60, C7/shoulders/elbows/wrists 5, thigh and shank clusters 4. Markers
# OpenCap's video set lacks get 0.
VIDEO_IK = _both({"C7": 5, "RSHO": 5, "RASI": 25, "RPSI": 25, "RHJC": 25, "RKNE": 30,
                  "RANK": 30, "RTOE": 30, "RHEE": 60, "RELB": 5, "RWRA": 5, "RWRB": 5,
                  "RTHI": 4, "RTIB": 4})
# OpenCap video marker placement (Setup_scaling_LaiUhlrich2022.xml): pelvis, hip centers, knee,
# ankle and foot 10, C7 20, shoulders 5, lateral elbow 1, wrists 5.
VIDEO_PLACER = _both({"C7": 20, "RSHO": 5, "RASI": 10, "RPSI": 10, "RHJC": 10, "RKNE": 10,
                      "RANK": 10, "RTOE": 10, "RHEE": 10, "RELB": 1, "RWRA": 5, "RWRB": 5})
# OpenCap lab motion-capture IK (Setup_IK_Mocap.xml): pelvis 25, knee/ankle 20, foot 7,
# C7/shoulders/sternum/elbows/wrists 5, thigh and shank clusters 4; Plug-in Gait's trunk
# markers and arm wands take the sternum and cluster weights.
MOCAP_IK = _both({"C7": 5, "RSHO": 5, "CLAV": 5, "STRN": 5, "T10": 5, "RASI": 25, "RPSI": 25,
                  "RTHI": 4, "RKNE": 20, "RTIB": 4, "RANK": 20, "RHEE": 7, "RTOE": 7,
                  "RUPA": 4, "RELB": 5, "RFRM": 4, "RWRA": 5, "RWRB": 5})
MOCAP_PLACER = {m: (10 if w >= 20 else 5 if w == 5 else 0) for m, w in MOCAP_IK.items()}
for _m in ("CLAV", "STRN", "T10"):
    MOCAP_PLACER[_m] = 0
MOCAP_PLACER["C7"] = 20

_FEET = [("talus_r", "X Y Z"), ("calcn_r", "X Y Z"), ("toes_r", "X Y Z"),
         ("talus_l", "X Y Z"), ("calcn_l", "X Y Z"), ("toes_l", "X Y Z")]
_ARMS = [("ulna_r", "X Y Z"), ("radius_r", "X Y Z"), ("hand_r", "X Y Z"),
         ("ulna_l", "X Y Z"), ("radius_l", "X Y Z"), ("hand_l", "X Y Z")]
_COMMON = [
    ("foot", [("RHEE", "RTOE"), ("LHEE", "LTOE")], _FEET),
    ("tibia_r", [("RKNE", "RANK")], [("tibia_r", "X Y Z")]),
    ("tibia_l", [("LKNE", "LANK")], [("tibia_l", "X Y Z")]),
    ("pelvisXY", [("RASI", "RPSI"), ("LASI", "LPSI")], [("pelvis", "X Y")]),
    ("torsoXY", [("RSHO", "RPSI"), ("LSHO", "LPSI"), ("C7", "RPSI"), ("C7", "LPSI")],
     [("torso", "X Y")]),
    ("torsoZ", [("RSHO", "LSHO")], [("torso", "Z")]),
    ("humerus", [("RSHO", "RELB"), ("LSHO", "LELB")], [("humerus_r", "X Y Z"),
                                                       ("humerus_l", "X Y Z")]),
]
# Scale factors from marker distances: OpenCap's segments and marker pairs, with the lateral
# Plug-in Gait marker wherever OpenCap pairs a lateral and a medial one.
VIDEO_MEASUREMENTS = _COMMON + [
    ("femur_r", [("RHJC", "RKNE")], [("femur_r", "X Y Z"), ("patella_r", "X Y Z")]),
    ("femur_l", [("LHJC", "LKNE")], [("femur_l", "X Y Z"), ("patella_l", "X Y Z")]),
    ("pelvisZ", [("RHJC", "LHJC")], [("pelvis", "Z")]),
    ("radius", [("RELB", "RWRA"), ("LELB", "LWRA")], _ARMS),
]
MOCAP_MEASUREMENTS = _COMMON + [
    ("femur_r", [("RASI", "RKNE")], [("femur_r", "X Y Z"), ("patella_r", "X Y Z")]),
    ("femur_l", [("LASI", "LKNE")], [("femur_l", "X Y Z"), ("patella_l", "X Y Z")]),
    ("pelvisZ", [("RASI", "LASI")], [("pelvis", "Z")]),
    ("radius", [("RELB", "RWRA"), ("RELB", "RWRB"), ("LELB", "LWRA"), ("LELB", "LWRB")], _ARMS),
]
RECIPES = {
    "video": dict(fc=30.0, ik=VIDEO_IK, placer=VIDEO_PLACER, scale=VIDEO_MEASUREMENTS,
                  template="Setup_IK.xml"),
    "mocap": dict(fc=12.0, ik=MOCAP_IK, placer=MOCAP_PLACER, scale=MOCAP_MEASUREMENTS,
                  template="Setup_IK_Mocap.xml"),
}


# ---------------------------------------------------------------- markers to .trc
def vicon_to_opensim(c3d_path):
    """(time, rate, {label: (n, 3) m in OpenSim's frame}, first frame number) for the Plug-in
    Gait markers."""
    r = read(c3d_path)
    scale = 0.001 if str(r["units"]).strip().lower() == "mm" else 1.0
    # Vicon Z up -> OpenSim Y up: (x, y, z) -> (x, z, -y), a proper rotation
    rot = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)
    out = {}
    for i, lab in enumerate(r["labels"]):
        if lab in RECORDED:
            out[lab] = (r["points"][:, i] * scale) @ rot.T
    n = r["points"].shape[0]
    return np.arange(n) / r["rate"], r["rate"], out, int(r["first_frame"])


def exclude(markers, spans, first_frame):
    """Copy of markers with the listed frames set missing: spans = {marker: [[first, last],
    ...]} in the trial's own (Nexus) frame numbers, both ends included."""
    out = dict(markers)
    for m, ranges in spans.items():
        if m not in out:
            raise KeyError(f"exclusion names marker {m}, which the trial does not have")
        x = out[m].copy()
        for a, b in ranges:
            x[max(a - first_frame, 0):max(b - first_frame + 1, 0)] = np.nan
        out[m] = x
    return out


def fill_and_filter(x, rate, fc):
    """Spline-fill gaps up to GAP_S, then low-pass each continuous stretch at fc Hz (stretches
    too short to filter are left raw); longer gaps stay NaN."""
    x = x.copy()
    ok = np.isfinite(x[:, 0])
    if ok.sum() < 4:
        return x
    idx = np.flatnonzero(ok)
    spline = CubicSpline(idx, x[idx], axis=0)
    gap_max = int(round(GAP_S * rate))
    k = 0
    while k < len(x):
        if not ok[k]:
            j = k
            while j < len(x) and not ok[j]:
                j += 1
            if 0 < k and j < len(x) and j - k <= gap_max:
                x[k:j] = spline(np.arange(k, j))
            k = j
        else:
            k += 1
    b, a = butter(4, fc / (rate / 2))
    ok = np.isfinite(x[:, 0])
    edges = np.flatnonzero(np.diff(np.r_[0, ok.astype(int), 0]))
    for s, e in zip(edges[::2], edges[1::2], strict=True):
        if e - s > 3 * max(len(a), len(b)):
            x[s:e] = filtfilt(b, a, x[s:e], axis=0)
    return x


def write_trc(path, time, rate, markers):
    names = list(markers)
    n = len(time)
    lines = [f"PathFileType\t4\t(X/Y/Z)\t{Path(path).name}",
             "DataRate\tCameraRate\tNumFrames\tNumMarkers\tUnits\tOrigDataRate\t"
             "OrigDataStartFrame\tOrigNumFrames",
             f"{rate:g}\t{rate:g}\t{n}\t{len(names)}\tm\t{rate:g}\t1\t{n}",
             "Frame#\tTime\t" + "\t\t\t".join(names) + "\t\t",
             "\t\t" + "\t".join(f"X{i}\tY{i}\tZ{i}" for i in range(1, len(names) + 1)), ""]
    data = np.stack([markers[m] for m in names], axis=1).reshape(n, -1)
    for k in range(n):
        vals = "\t".join("NaN" if not np.isfinite(v) else f"{v:.6f}" for v in data[k])
        lines.append(f"{k + 1}\t{time[k]:.5f}\t{vals}")
    Path(path).write_text("\n".join(lines) + "\n")


def _kabsch(src, dst):
    """Rotation R and translation p with dst ~ src @ R.T + p (rows are points)."""
    cs, cd = src.mean(0), dst.mean(0)
    u, _, vt = np.linalg.svd((src - cs).T @ (dst - cd))
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(vt.T @ u.T))])
    rot = vt.T @ d @ u.T
    return rot, cd - cs @ rot.T


def harrington(rasi, lasi, rpsi, lpsi):
    """Right and left hip joint centers (m) from Harrington et al. (2007): in the pelvis frame
    (origin mid-ASIS, z toward RASI, x anterior in the plane of the ASIS and mid-PSIS, y up),
    x = -0.24 PD - 9.9 mm, y = -0.30 PW - 10.9 mm, z = +-(0.33 PW + 7.3 mm), with PW the
    inter-ASIS and PD the mid-ASIS to mid-PSIS distance. Works in OpenSim's frame (Y up)."""
    origin, back = (rasi + lasi) / 2, (rpsi + lpsi) / 2
    z = (rasi - lasi) / np.linalg.norm(rasi - lasi)
    y = np.cross(z, origin - back)
    y /= np.linalg.norm(y)
    x = np.cross(y, z)
    pw, pd = np.linalg.norm(rasi - lasi), np.linalg.norm(origin - back)
    ap, si, ml = -0.24 * pd - 0.0099, -0.30 * pw - 0.0109, 0.33 * pw + 0.0073
    return origin + ap * x + si * y + ml * z, origin + ap * x + si * y - ml * z


def hip_centers(markers, template):
    """RHJC and LHJC in every frame: the static trial's centers (template: mean positions of
    the pelvis markers and both centers) carried by a rigid fit of the pelvis markers recorded
    in that frame; NaN where fewer than three are recorded."""
    n = len(next(iter(markers.values())))
    out = {"RHJC": np.full((n, 3), np.nan), "LHJC": np.full((n, 3), np.nan)}
    src = np.array([template[m] for m in PELVIS])
    hjc = np.array([template["RHJC"], template["LHJC"]])
    pts = np.stack([markers[m] for m in PELVIS], axis=1)
    for k in range(n):
        ok = np.isfinite(pts[k, :, 0])
        if ok.sum() >= 3:
            rot, p = _kabsch(src[ok], pts[k, ok])
            out["RHJC"][k], out["LHJC"][k] = hjc @ rot.T + p
    return out


def prepare(c3d_path, fc, exclusions=None, last_frame=None):
    """(time, rate, markers): listed marker frames removed (exclude), frames after last_frame
    (Nexus numbering) dropped, short gaps filled, low-passed at fc Hz."""
    time, rate, markers, first = vicon_to_opensim(c3d_path)
    markers = exclude(markers, exclusions or {}, first)
    if last_frame is not None:
        keep = max(last_frame - first + 1, 0)
        time, markers = time[:keep], {m: x[:keep] for m, x in markers.items()}
    return time, rate, {m: fill_and_filter(x, rate, fc) for m, x in markers.items()}


# ---------------------------------------------------------------- model and setups
def pig_model(out_path):
    """Generic LaiUhlrich2022 with the Plug-in Gait marker set."""
    model = ET.parse(core_file("LaiUhlrich2022.osim"))
    lab = {m.get("name"): (m.findtext("socket_parent_frame"), m.findtext("location"))
           for m in ET.parse(core_file("LaiUhlrich2022_markers_mocap.xml")).getroot().iter("Marker")}
    objects = model.getroot().find(".//MarkerSet/objects")
    for m in list(objects):
        objects.remove(m)
    for name, source in PIG.items():
        if isinstance(source, str):
            frame, loc = lab[source]
        else:
            frame, loc = f"/bodyset/{source[0]}", " ".join(f"{v:g}" for v in source[1])
        e = ET.SubElement(objects, "Marker", name=name)
        ET.SubElement(e, "socket_parent_frame").text = frame
        ET.SubElement(e, "location").text = loc
        ET.SubElement(e, "fixed").text = "false"
    model.write(out_path, xml_declaration=True, encoding="UTF-8")


def _tasks(parent, weights):
    objects = parent.find("objects")
    for t in list(objects):
        if t.tag == "IKMarkerTask":
            objects.remove(t)
    for name, w in weights.items():
        e = ET.Element("IKMarkerTask", name=name)
        ET.SubElement(e, "apply").text = "true" if w > 0 else "false"
        ET.SubElement(e, "weight").text = str(w)
        objects.insert(0, e)


def scale_setup(out, win, thrower, static_trc, t0, t1, mass, height, recipe):
    tree = ET.parse(core_file("Setup_scaling_LaiUhlrich2022.xml"))
    tool = tree.getroot().find("ScaleTool")
    tool.set("name", f"{thrower}_vicon")
    tool.find("mass").text, tool.find("height").text = f"{mass:g}", f"{height:g}"
    tool.find("GenericModelMaker/model_file").text = f"{win}\\Models\\LaiUhlrich2022_PiG.osim"
    tool.find("GenericModelMaker/marker_set_file").text = "Unassigned"
    scaler = tool.find("ModelScaler")
    model_bodies = {b.get("name") for b in ET.parse(core_file("LaiUhlrich2022.osim")).iter("Body")}
    unknown = {b for _, _, bodies in recipe["scale"] for b, _ in bodies} - model_bodies
    if unknown:
        raise ValueError(f"bodies to scale that the model lacks: {sorted(unknown)}")
    mset = scaler.find("MeasurementSet/objects")
    template = copy.deepcopy(mset.find("Measurement"))
    for m in list(mset):
        mset.remove(m)
    for name, pairs, bodies in recipe["scale"]:
        m = copy.deepcopy(template)
        m.set("name", name)
        mp = m.find("MarkerPairSet/objects")
        pair_t = copy.deepcopy(mp.find("MarkerPair"))
        for p in list(mp):
            mp.remove(p)
        for a, b in pairs:
            p = copy.deepcopy(pair_t)
            p.find("markers").text = f" {a} {b}"
            mp.append(p)
        bs = m.find("BodyScaleSet/objects")
        body_t = copy.deepcopy(bs.find("BodyScale"))
        for b in list(bs):
            bs.remove(b)
        for body, axes in bodies:
            b = copy.deepcopy(body_t)
            b.set("name", body)
            b.find("axes").text = f" {axes}"
            bs.append(b)
        mset.append(m)
    # ScaleTool reads and writes these relative to the setup file's folder
    for parent in (scaler, tool.find("MarkerPlacer")):
        parent.find("marker_file").text = static_trc
        parent.find("time_range").text = f" {t0:.3f} {t1:.3f}"
    scaler.find("output_model_file").text = f"{thrower}_scaled_only.osim"
    scaler.find("output_scale_file").text = f"{thrower}_scale_factors.xml"
    placer = tool.find("MarkerPlacer")
    _tasks(placer.find("IKTaskSet"), {m: recipe["placer"].get(m, 0) for m in PIG})
    placer.find("coordinate_file").text = "Unassigned"
    placer.find("output_model_file").text = f"{thrower}_vicon_scaled.osim"
    placer.find("output_motion_file").text = f"{thrower}_static_pose.mot"
    placer.find("output_marker_file").text = f"{thrower}_static_markers_placed.xml"
    tree.write(out, xml_declaration=True, encoding="UTF-8")


def ik_setup(out, template, weights, model, trc, mot, t0, t1, name):
    tree = ET.parse(core_file(template))
    tool = tree.getroot().find("InverseKinematicsTool")
    tool.set("name", name)
    tool.find("model_file").text = model
    tool.find("marker_file").text = trc
    tool.find("output_motion_file").text = mot
    tool.find("time_range").text = f" {t0:.4f} {t1:.4f}"
    tool.find("results_directory").text = mot.rsplit("\\", 1)[0]
    rep = tool.find("report_marker_locations")
    if rep is not None:
        rep.text = "false"
    if weights is not None:
        _tasks(tool.find("IKTaskSet"), weights)
    tree.write(out, xml_declaration=True, encoding="UTF-8")


RUNNER = '''# Runs every OpenSim setup in this folder tree inside the OpenSim GUI
# (Scripts > Run...): scaling first, then inverse kinematics. Each step, OpenSim's own
# messages and any error go to run_log.txt in this folder. An inverse kinematics setup whose
# model file does not exist yet (for example, because scaling failed) is skipped.
import os
import re
import traceback

import java.lang
from org.opensim.modeling import InverseKinematicsTool, LogSink, Logger, ScaleTool

BASE = r"{base}"
log = open(os.path.join(BASE, "run_log.txt"), "w")


def note(text):
    log.write(text + "\\n")
    log.flush()


class FileSink(LogSink):
    def sinkImpl(self, message):
        note("    " + message)

    def flushImpl(self):
        log.flush()


def setups(prefix):
    found = []
    for root, _, files in os.walk(BASE):
        for f in files:
            if f.startswith(prefix) and f.endswith(".xml"):
                found.append(os.path.join(root, f))
    return sorted(found)


def model_file(setup):
    match = re.search(r"<model_file>\\s*(.*?)\\s*</model_file>", open(setup).read())
    return match.group(1) if match else ""


sink = FileSink()
try:
    Logger.addSink(sink)
except Exception:
    note("OpenSim messages not captured:\\n" + traceback.format_exc())

for path in setups("Setup_Scale_") + setups("Setup_IK_"):
    scale = os.path.basename(path).startswith("Setup_Scale_")
    if not scale and not os.path.exists(model_file(path)):
        note("SKIP   %s (model not found: %s)" % (path, model_file(path)))
        continue
    note("START  " + path)
    try:
        ok = ScaleTool(path).run() if scale else InverseKinematicsTool(path).run()
        note("%s  %s" % ("OK    " if ok else "FAILED", path))
    except java.lang.Throwable, e:
        note("ERROR  %s\\n%s" % (path, e.toString()))
    except Exception:
        note("ERROR  %s\\n%s" % (path, traceback.format_exc()))

try:
    Logger.removeSink(sink)
except Exception:
    pass
note("DONE")
log.close()
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("thrower")
    ap.add_argument("static")
    ap.add_argument("out")
    ap.add_argument("win")
    ap.add_argument("--recipe", choices=sorted(RECIPES), default="video")
    ap.add_argument("--drives", nargs="*", default=[])
    ap.add_argument("--check", nargs=3, metavar=("NAME", "OPENCAP_TRC", "OPENCAP_OSIM"))
    ap.add_argument("--mass", type=float, default=75.0)
    ap.add_argument("--height", type=float, default=1.80)
    ap.add_argument("--exclude", type=Path, help="JSON {trial name (the .c3d file name "
                    "without extension): {marker: [[first, last], ...], \"_last_frame\": n}} of "
                    "frames to drop; _last_frame ends the trial there")
    args = ap.parse_args()
    recipe = RECIPES[args.recipe]
    exclusions = json.loads(args.exclude.read_text()) if args.exclude else {}
    out, win = Path(args.out), args.win.rstrip("\\")
    (out / "Models").mkdir(parents=True, exist_ok=True)
    (out / args.thrower).mkdir(exist_ok=True)
    pig_model(out / "Models" / "LaiUhlrich2022_PiG.osim")

    # static: the steadiest 0.5 s (least marker motion); hip centers from its mean pose
    time, rate, markers = prepare(args.static, recipe["fc"])
    speed = np.nanmean([np.linalg.norm(np.gradient(x, axis=0), axis=1)
                        for x in markers.values()], axis=0)
    half = int(0.25 * (len(time) - 1) / time[-1])
    k = int(np.nanargmin(np.convolve(np.nan_to_num(speed, nan=1e3), np.ones(2 * half),
                                     "same")[half:-half])) + half
    template = {m: np.nanmean(markers[m][k - half:k + half + 1], axis=0) for m in PELVIS}
    template["RHJC"], template["LHJC"] = harrington(*(template[m] for m in PELVIS))
    markers |= hip_centers(markers, template)
    write_trc(out / args.thrower / f"{args.thrower}_static.trc", time, rate, markers)
    scale_setup(out / args.thrower / f"Setup_Scale_{args.thrower}.xml", win, args.thrower,
                f"{args.thrower}_static.trc", time[k - half], time[k + half],
                args.mass, args.height, recipe)

    base = f"{win}\\{args.thrower}"
    weights = {m: recipe["ik"].get(m, 0) for m in PIG}
    for spec in args.drives:
        drive, c3d_path = spec.split(":", 1)
        name = f"{args.thrower}_Vicon_Drive{drive}"
        entry = exclusions.get(Path(c3d_path).stem, {})
        spans = {m: v for m, v in entry.items() if not m.startswith("_")}
        last = entry.get("_last_frame")
        time, rate, markers = prepare(c3d_path, recipe["fc"], spans, last)
        markers |= hip_centers(markers, template)
        write_trc(out / args.thrower / f"{name}.trc", time, rate, markers)
        if recipe["fc"] != FC_MARKERS:
            _, _, slow = prepare(c3d_path, FC_MARKERS, spans, last)
            slow |= hip_centers(slow, template)
            write_trc(out / args.thrower / f"{name}_{FC_MARKERS:g}Hz.trc", time, rate, slow)
        ik_setup(out / args.thrower / f"Setup_IK_{name}.xml", recipe["template"], weights,
                 f"{base}\\{args.thrower}_vicon_scaled.osim", f"{base}\\{name}.trc",
                 f"{base}\\{name}.mot", time[0], time[-1], name)

    if args.check:
        name, trc, osim = args.check
        (out / "OpenCapCheck").mkdir(exist_ok=True)
        dest = out / "OpenCapCheck"
        Path(dest / Path(trc).name).write_bytes(Path(trc).read_bytes())
        Path(dest / f"{name}_opencap_scaled.osim").write_bytes(Path(osim).read_bytes())
        t = np.genfromtxt(trc, skip_header=6, delimiter="\t")[:, 1]
        cdir = f"{win}\\OpenCapCheck"
        ik_setup(dest / f"Setup_IK_{name}_check.xml", "Setup_IK.xml", None,
                 f"{cdir}\\{name}_opencap_scaled.osim", f"{cdir}\\{Path(trc).name}",
                 f"{cdir}\\{name}_rerun.mot", t[0], t[-1], f"{name}_check")
    (out / "run_opensim.py").write_text(RUNNER.format(base=win))


if __name__ == "__main__":
    main()

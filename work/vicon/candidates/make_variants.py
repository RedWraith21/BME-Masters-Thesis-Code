"""OpenSim test folder for the arm candidates (test only; nothing adopted).

Scaling, per session:
  scale_base  OpenCap's recipe unchanged (as make_shoulder_test.py).
  scale_arm   the same, except the humerus and the ulna, radius and hand (both sides) get fixed
              scale factors giving the adopted arm lengths (arm_lengths.json; generic model
              286.735 / 252.471 mm GH-elbow / elbow-wrist), and the model carries four extra
              markers at joint centers named like the video keypoints in the .trc: RElbow /
              LElbow at the elbow joint (ulna origin), RWrist / LWrist at the wrist joint (hand
              origin). These are fixed (the marker placer does not move them) and are not used in
              the placer's static fit.
IK, per drive (whole trial, OpenCap's Setup_IK.xml; augmented elbow and wrist markers weigh 5):
  base        scale_base model, OpenCap's weights.
  c1_w050     scale_arm model; augmented elbow and wrist markers x0.5 (both arms).
  c1_w020     as c1_w050 with x0.2.
  c1_w010     as c1_w050 with x0.1.
  c2_kp       scale_arm model; augmented elbow and wrist markers off; elbow and wrist keypoints
              at weight 5 (shoulder keypoint not used).
  c3_combo    scale_arm model; augmented elbow markers off, elbow keypoint at weight 5;
              augmented wrist markers x0.5; wrist keypoint not used.
The keypoint markers have an IK task in every variant (off where not used), so they never enter
at OpenSim's default weight.
Usage: python make_variants.py OPENCAP_CORE LENGTHS.json OUT_DIR WIN_BASE
           CODE|NEUTRAL_TRC|MASS|HEIGHT|DATA_DIR|WIN_DATA|SKIP_BASE ..."""
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon", "/path/to/project/work/vicon/shoulder"]
from make_shoulder_test import (generic_with_markers, ik_setup, read_trc,  # noqa: E402
                                scale_setup, scale_time_range)
from metrics_export_analyze import THROWERS  # noqa: E402
from opensim_setup import RUNNER  # noqa: E402

MODEL = "LaiUhlrich2022"
GENERIC = {"humerus": 286.735, "forearm": 252.471}               # mm, generic model
BODIES = {"humerus": ("humerus_r", "humerus_l"),
          "forearm": ("ulna_r", "radius_r", "hand_r", "ulna_l", "radius_l", "hand_l")}
KEYPOINTS = {"RElbow": "ulna_r", "LElbow": "ulna_l", "RWrist": "hand_r", "LWrist": "hand_l"}
ELBOW = ("r_lelbow_study", "r_melbow_study", "L_lelbow_study", "L_melbow_study")
WRIST = ("r_lwrist_study", "r_mwrist_study", "L_lwrist_study", "L_mwrist_study")
VARIANTS = {   # name: (scaling, factor on augmented elbow, on augmented wrist, keypoint weights)
    "base": ("scale_base", 1.0, 1.0, {}),
    "c1_w050": ("scale_arm", 0.5, 0.5, {}),
    "c1_w020": ("scale_arm", 0.2, 0.2, {}),
    "c1_w010": ("scale_arm", 0.1, 0.1, {}),
    "c2_kp": ("scale_arm", 0.0, 0.0, {"RElbow": 5, "LElbow": 5, "RWrist": 5, "LWrist": 5}),
    "c3_combo": ("scale_arm", 0.0, 0.5, {"RElbow": 5, "LElbow": 5}),
}


def add_keypoint_markers(path):
    tree = ET.parse(path)
    mset = tree.getroot().find("Model/MarkerSet/objects")
    for name, body in KEYPOINTS.items():
        mk = ET.SubElement(mset, "Marker", name=name)
        ET.SubElement(mk, "socket_parent_frame").text = f"/bodyset/{body}"
        ET.SubElement(mk, "location").text = "0 0 0"
        ET.SubElement(mk, "fixed").text = "true"
    tree.write(path, xml_declaration=True, encoding="UTF-8")


def task(parent, name, weight, apply):
    t = ET.SubElement(parent, "IKMarkerTask", name=name)
    ET.SubElement(t, "apply").text = "true" if apply else "false"
    ET.SubElement(t, "weight").text = str(weight)


def arm_scaling(tree, factors):
    """Manual scale factors for the arm bodies; the humerus and radius measurements removed."""
    ms = tree.getroot().find("ScaleTool/ModelScaler")
    ms.find("scaling_order").text = " measurements manualScale"
    objs = ms.find("MeasurementSet/objects")
    for m in list(objs):
        if m.get("name") in ("humerus", "radius"):
            objs.remove(m)
    sset = ms.find("ScaleSet/objects")
    for group, bodies in BODIES.items():
        for b in bodies:
            e = ET.SubElement(sset, "Scale")
            ET.SubElement(e, "scales").text = " " + " ".join([f"{factors[group]:.6f}"] * 3)
            ET.SubElement(e, "segment").text = b
            ET.SubElement(e, "apply").text = "true"
    tasks = tree.getroot().find("ScaleTool/MarkerPlacer/IKTaskSet/objects")
    for name in KEYPOINTS:
        task(tasks, name, 0, False)
    return tree


def ik_variant(tree, elbow, wrist, kp):
    tasks = tree.getroot().find("InverseKinematicsTool/IKTaskSet/objects")
    for t in tasks.iter("IKMarkerTask"):
        f = elbow if t.get("name") in ELBOW else wrist if t.get("name") in WRIST else None
        if f is not None:
            w = float(t.findtext("weight")) * f
            t.find("weight").text = f"{w:g}"
            t.find("apply").text = "true" if w > 0 else "false"
    for name in KEYPOINTS:
        task(tasks, name, kp.get(name, 0), name in kp)
    return tree


def write(tree, path):
    tree.write(path, xml_declaration=True, encoding="UTF-8")


def main():
    core, lengths, out, win = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4].rstrip("\\")
    L = json.load(open(lengths))
    bad = {code: b for code, _, _, _, b, _ in THROWERS}
    (out / "Models").mkdir(parents=True, exist_ok=True)
    generic = {s: out / "Models" / f"{MODEL}_{s}_generic.osim" for s in ("base", "arm")}
    unlocked, markers = generic_with_markers(core, MODEL, "", generic["base"])
    shutil.copy(generic["base"], generic["arm"])
    add_keypoint_markers(generic["arm"])
    summary = {}
    for spec in sys.argv[5:]:
        code, neutral, mass, height, data, win_data, skip_base = spec.split("|")
        trange, _ = scale_time_range(neutral)
        factors = {"humerus": L[code]["upper_arm_mm"] / GENERIC["humerus"],
                   "forearm": L[code]["forearm_mm"] / GENERIC["forearm"]}
        summary[code] = {"time_range": trange, "factors": factors}
        for s in ("base", "arm"):
            if s == "base" and skip_base == "1":
                continue
            d = out / f"scale_{s}" / code
            d.mkdir(parents=True, exist_ok=True)
            # ScaleTool resolves its marker and output files relative to the setup's folder
            shutil.copy(neutral, d / "neutral.trc")
            tree = scale_setup(core, f"{win}\\Models\\{MODEL}_{s}_generic.osim", unlocked,
                               markers, "neutral.trc", trange, float(mass), float(height),
                               f"{MODEL}_scaled.osim", f"{MODEL}_scaled.mot")
            write(arm_scaling(tree, factors) if s == "arm" else tree,
                  d / f"Setup_Scale_{code}.xml")
        drives = sorted((p for p in Path(data).glob(f"{code}_Drive*.trc")
                         if int(p.stem.split("Drive")[1]) not in bad[code]),
                        key=lambda p: int(p.stem.split("Drive")[1]))
        for v, (scaling, elbow, wrist, kp) in VARIANTS.items():
            if v == "base" and skip_base == "1":
                continue
            d = out / v / code
            (d / "Kinematics").mkdir(parents=True, exist_ok=True)
            (d / "Kinematics" / "README.txt").write_text("IK results are written here.\n")
            w, model = f"{win}\\{v}\\{code}", f"{win}\\{scaling}\\{code}\\{MODEL}_scaled.osim"
            for trc in drives:
                t, _ = read_trc(trc)
                tree = ik_setup(core, "", model, f"{win_data}\\{trc.name}", t[0], t[-1],
                                f"{w}\\Kinematics\\{trc.stem}.mot", f"{w}\\Kinematics")
                write(ik_variant(tree, elbow, wrist, kp), d / f"Setup_IK_{trc.stem}.xml")
            summary[code][v] = len(drives)
    (out / "run_opensim.py").write_text(RUNNER.format(base=win))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

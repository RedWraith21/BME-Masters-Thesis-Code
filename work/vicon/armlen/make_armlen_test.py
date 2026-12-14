"""OpenSim test folder: OpenCap's scaling + IK recipe (as in make_shoulder_test.py) with the arm
segments given fixed scale factors instead of OpenCap's humerus and radius measurements.
Upper arm (humerus) and forearm (ulna, radius, hand) factors per thrower from a JSON file
{"T6": {"humerus": f, "forearm": f}, ...}; applied to both sides. Everything else as OpenCap.
Usage: python make_armlen_test.py OPENCAP_CORE FACTORS.json OUT_DIR WIN_BASE
           THROWER|DATA_DIR|WIN_DATA|PREFIX ..."""
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path[:0] = ["/path/to/project/work/vicon", "/path/to/project/work/vicon/shoulder"]
from make_shoulder_test import (generic_with_markers, ik_setup, read_trc,  # noqa: E402
                                scale_setup, scale_time_range)
from opensim_setup import RUNNER  # noqa: E402

MODEL = "LaiUhlrich2022"
BODIES = {"humerus": ("humerus_r", "humerus_l"),
          "forearm": ("ulna_r", "radius_r", "hand_r", "ulna_l", "radius_l", "hand_l")}


def manual_arms(tree, factors):
    scaler = tree.getroot().find("ScaleTool/ModelScaler")
    scaler.find("scaling_order").text = " measurements manualScale"
    mset = scaler.find("MeasurementSet/objects")
    for m in list(mset):
        if m.get("name") in ("humerus", "radius"):
            mset.remove(m)
    objs = scaler.find("ScaleSet/objects")
    for group, bodies in BODIES.items():
        for b in bodies:
            e = ET.SubElement(objs, "Scale")
            ET.SubElement(e, "scales").text = " " + " ".join([f"{factors[group]:.6f}"] * 3)
            ET.SubElement(e, "segment").text = b
            ET.SubElement(e, "apply").text = "true"
    return tree


def main():
    core, fjson, out, win = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4].rstrip("\\")
    factors = json.load(open(fjson))
    (out / "Models").mkdir(parents=True, exist_ok=True)
    generic = out / "Models" / f"{MODEL}_generic.osim"
    unlocked, markers = generic_with_markers(core, MODEL, "", generic)
    for spec in sys.argv[5:]:
        thrower, data, win_data, prefix = spec.split("|")
        meta = {}
        for line in Path(f"{data}/sessionMetadata.yaml").read_text().splitlines():
            key, _, val = line.partition(":")
            if key.strip() in ("mass_kg", "height_m"):
                meta[key.strip()] = float(val)
        trange, _ = scale_time_range(f"{data}/neutral.trc")
        d = out / thrower
        (d / "Kinematics").mkdir(parents=True, exist_ok=True)
        (d / "Kinematics" / "README.txt").write_text("IK results are written here.\n")
        # ScaleTool resolves its marker and output files relative to the setup's folder
        shutil.copy(f"{data}/neutral.trc", d / "neutral.trc")
        tree = scale_setup(core, f"{win}\\Models\\{MODEL}_generic.osim", unlocked, markers,
                           "neutral.trc", trange, meta["mass_kg"], meta["height_m"],
                           f"{MODEL}_scaled.osim", f"{MODEL}_scaled.mot")
        manual_arms(tree, factors[thrower]).write(d / f"Setup_Scale_{thrower}.xml",
                                                  xml_declaration=True, encoding="UTF-8")
        w = f"{win}\\{thrower}"
        for trc in sorted(Path(data).glob(f"{prefix}_Drive*.trc")):
            t, _ = read_trc(trc)
            ik_setup(core, "", f"{w}\\{MODEL}_scaled.osim", f"{win_data}\\{trc.name}", t[0],
                     t[-1], f"{w}\\Kinematics\\{trc.stem}.mot", f"{w}\\Kinematics").write(
                d / f"Setup_IK_{trc.stem}.xml", xml_declaration=True, encoding="UTF-8")
    (out / "run_opensim.py").write_text(RUNNER.format(base=win))


if __name__ == "__main__":
    main()

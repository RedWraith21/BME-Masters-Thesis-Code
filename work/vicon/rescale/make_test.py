"""OpenSim test folder for the refitted torso, pelvis and arm scale factors (static trial only).

Each thrower's existing Setup_Scale_*.xml is copied with: the torso, pelvis, humerus and forearm
measurements replaced by manual scales (current factor x refit extra; pelvis Z kept from the
hip-center measurement), scaling order "measurements manualScale", and the PSIS marker tasks
switched off in the marker placer (the markers are still placed onto the static trial).

Usage: python make_test.py OUT_DIR WIN_BASE THROWER:SETUP:FACTORS_XML:STATIC_TRC:FIT_JSON ...
"""
import json
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from opensim_setup import RUNNER, pig_model  # noqa: E402

MANUAL = ("torso", "pelvis", "humerus_r", "humerus_l", "ulna_r", "radius_r", "hand_r",
          "ulna_l", "radius_l", "hand_l")
REPLACED = {"torsoXY", "torsoZ", "pelvisXY", "pelvisZ", "humerus", "radius"}
OFF = ("RPSI", "LPSI")


def factors(path):
    return {s.findtext("segment"): [float(v) for v in s.findtext("scales").split()]
            for s in ET.parse(path).getroot().iter("Scale")}


def build(out, win, thrower, setup, factors_xml, static, fit_json):
    cur = factors(factors_xml)
    extra = json.loads(Path(fit_json).read_text())["refit"]["extra"]
    new = {b: [c * e for c, e in zip(cur[b], extra.get(b, [1, 1, 1]))] for b in MANUAL}
    tree = ET.parse(setup)
    tool = tree.getroot().find("ScaleTool")
    tool.find("GenericModelMaker/model_file").text = f"{win}\\Models\\LaiUhlrich2022_PiG.osim"
    scaler = tool.find("ModelScaler")
    scaler.find("scaling_order").text = " measurements manualScale"
    mset = scaler.find("MeasurementSet/objects")
    for m in list(mset):
        if m.get("name") in REPLACED:
            mset.remove(m)
    sset = scaler.find("ScaleSet")
    objs = sset.find("objects")
    if objs is None:
        objs = ET.SubElement(sset, "objects")
    for b in MANUAL:
        e = ET.SubElement(objs, "Scale")
        ET.SubElement(e, "scales").text = " " + " ".join(f"{v:.6f}" for v in new[b])
        ET.SubElement(e, "segment").text = b
        ET.SubElement(e, "apply").text = "true"
    for t in tool.find("MarkerPlacer").iter("IKMarkerTask"):
        if t.get("name") in OFF:
            t.find("apply").text = "false"
    d = out / thrower
    d.mkdir(parents=True, exist_ok=True)
    tree.write(d / f"Setup_Scale_{thrower}.xml", xml_declaration=True, encoding="UTF-8")
    shutil.copy(static, d / f"{thrower}_static.trc")
    return {b: [round(v, 4) for v in new[b]] for b in MANUAL}


def main():
    out, win = Path(sys.argv[1]), sys.argv[2].rstrip("\\")
    (out / "Models").mkdir(parents=True, exist_ok=True)
    pig_model(out / "Models" / "LaiUhlrich2022_PiG.osim")
    summary = {}
    for spec in sys.argv[3:]:
        thrower, setup, fxml, static, fit_json = spec.split(":")
        summary[thrower] = build(out, win, thrower, setup, fxml, static, fit_json)
    (out / "run_opensim.py").write_text(RUNNER.format(base=win))
    (out / "manual_scales.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

"""OpenSim test folder: OpenCap's scaling + IK recipe, run on the existing augmented marker files,
for the original LaiUhlrich2022 model (replication check) and LaiUhlrich2022_shoulder.

Follows opencap-core (main.py, utilsOpenSim.runScaleTool / runIKTool / getScaleTimeRange):
generic model + augmenter marker set; Setup_scaling_LaiUhlrich2022.xml with the session's mass
and height, the neutral trial's stillest window, placer tasks off for locked/absent coordinates
and absent markers, marker pairs removed when a marker is absent; Setup_IK{,_shoulder}.xml over
the whole trial. Differences from opencap-core: OpenSim 4.5 GUI instead of 4.4, and IK runs on
the full scaled model (opencap-core removes the patellas, which carry no tracked markers).

Marker files are read in place from the thrower's folder on the Windows computer that runs
OpenSim (WIN_DATA).
Usage: python make_shoulder_test.py OPENCAP_CORE OUT_DIR WIN_BASE
           THROWER|DATA_DIR|WIN_DATA|PREFIX ...
"""
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

sys.path.insert(0, "/path/to/project/work/vicon")
from opensim_setup import RUNNER  # noqa: E402

MODELS = {"LaiUhlrich2022": "", "LaiUhlrich2022_shoulder": "_shoulder"}
STILL = ["C7_study", "r_shoulder_study", "L_shoulder_study", "r.ASIS_study", "L.ASIS_study",
         "r.PSIS_study", "L.PSIS_study", "r_knee_study", "L_knee_study", "r_mknee_study",
         "L_mknee_study", "r_ankle_study", "L_ankle_study", "r_mankle_study", "L_mankle_study",
         "r_calc_study", "L_calc_study", "r_toe_study", "L_toe_study", "r_5meta_study",
         "L_5meta_study", "RHJC_study", "LHJC_study", "r_lelbow_study", "L_lelbow_study",
         "r_melbow_study", "L_melbow_study", "r_lwrist_study", "L_lwrist_study",
         "r_mwrist_study", "L_mwrist_study"]


def read_trc(path):
    lines = Path(path).read_text().splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n]
    rows = [ln.split("\t") for ln in lines[5:] if ln.strip()]
    t = np.array([float(r[1]) for r in rows])
    X = np.array([[float(v) if v else np.nan for v in r[2:2 + 3 * len(names)]] for r in rows])
    return t, {n: X[:, 3 * i:3 * i + 3] for i, n in enumerate(names)}


def scale_time_range(path):
    """opencap-core getScaleTimeRange(thresholdPosition 0.003 -> 0.015 by 0.001,
    thresholdTime 0.1, removeRoot True, withArms True)."""
    t, M = read_trc(path)
    data = np.hstack([M[m] for m in STILL])
    if "midHip" in M:
        data = data - np.tile(M["midHip"], len(STILL))
    if np.max(data) > 10:
        data = data / 1000
    sf = np.round(1 / np.mean(np.diff(t)), 4)
    for thr in np.arange(0.003, 0.0155, 0.001):
        nf, i = int(1 * sf + 1), 0
        while True:
            w = data[i:i + nf]
            if np.all(np.abs(w.max(0) - w.min(0)) < thr):
                return [float(t[i]), float(t[i + nf - 1])], float(thr)
            i += 1
            if i > len(t) - nf:
                i, nf = 0, nf - int(0.1 * sf)
            if np.round((nf - 1) / sf, 2) < 0.1:
                break
    raise ValueError(f"no static window in {path}")


def generic_with_markers(core, model, suffix, out):
    tree = ET.parse(f"{core}/opensimPipeline/Models/{model}.osim")
    m = tree.getroot().find("Model")
    mset = ET.parse(f"{core}/opensimPipeline/Models/LaiUhlrich2022_markers_augmenter{suffix}.xml")
    new = mset.getroot().find("MarkerSet")
    old = m.find("MarkerSet")
    if old is not None:
        m.remove(old)
    m.append(new)
    tree.write(out, xml_declaration=True, encoding="UTF-8")
    coords = {c.get("name"): (c.findtext("locked") or "false").strip() == "true"
              for c in m.iter("Coordinate")}
    markers = {mk.get("name") for mk in new.iter("Marker")}
    return {c for c, locked in coords.items() if not locked}, markers


def scale_setup(core, generic_win, unlocked, markers, neutral_win, trange, mass, height,
                scaled_win, motion_win):
    tree = ET.parse(f"{core}/opensimPipeline/Scaling/Setup_scaling_LaiUhlrich2022.xml")
    tool = tree.getroot().find("ScaleTool")
    tool.find("mass").text = str(mass)
    tool.find("height").text = str(height)
    tool.find("GenericModelMaker/model_file").text = generic_win
    tool.find("GenericModelMaker/marker_set_file").text = "Unassigned"
    tr = f" {trange[0]:.8f} {trange[1]:.8f}"
    ms = tool.find("ModelScaler")
    ms.find("marker_file").text = neutral_win
    ms.find("time_range").text = tr
    ms.find("output_model_file").text = ""
    ms.find("output_scale_file").text = ""
    for meas in ms.find("MeasurementSet/objects"):
        pairs = meas.find("MarkerPairSet/objects")
        for p in list(pairs):
            if any(n not in markers for n in p.findtext("markers").split()):
                pairs.remove(p)
        if len(pairs) == 0:
            meas.find("apply").text = "false"
    mp = tool.find("MarkerPlacer")
    mp.find("marker_file").text = neutral_win
    mp.find("time_range").text = tr
    mp.find("output_model_file").text = scaled_win
    mp.find("output_motion_file").text = motion_win
    mp.find("output_marker_file").text = ""
    for task in mp.find("IKTaskSet/objects"):
        name = task.get("name")
        if (task.tag == "IKCoordinateTask" and name not in unlocked) or \
                (task.tag == "IKMarkerTask" and name not in markers):
            task.find("apply").text = "false"
    return tree


def ik_setup(core, suffix, model_win, trc_win, t0, t1, out_win, results_win):
    tree = ET.parse(f"{core}/opensimPipeline/IK/Setup_IK{suffix}.xml")
    ik = tree.getroot().find("InverseKinematicsTool")
    ik.find("results_directory").text = results_win
    ik.find("model_file").text = model_win
    ik.find("marker_file").text = trc_win
    ik.find("coordinate_file").text = "Unassigned"
    ik.find("time_range").text = f" {t0:.8f} {t1:.8f}"
    ik.find("report_errors").text = "true"
    ik.find("output_motion_file").text = out_win
    ik.find("report_marker_locations").text = "false"
    return tree


def body_scales(osim):
    return {b.get("name"): [float(v) for v in g.findtext("scale_factors").split()]
            for b in ET.parse(osim).getroot().iter("Body")
            for g in [b.find("attached_geometry/Mesh")] if g is not None}


def main():
    core, out, win = sys.argv[1], Path(sys.argv[2]), sys.argv[3].rstrip("\\")
    (out / "Models").mkdir(parents=True, exist_ok=True)
    summary = {}
    for spec in sys.argv[4:]:
        thrower, data, win_data, prefix = spec.split("|")
        meta = {}
        for line in Path(f"{data}/sessionMetadata.yaml").read_text().splitlines():
            key, _, val = line.partition(":")
            if key.strip() in ("mass_kg", "height_m"):
                meta[key.strip()] = float(val)
        trange, thr = scale_time_range(f"{data}/neutral.trc")
        summary[thrower] = {"scale_time_range": trange, "threshold_m": thr}
        trials = sorted(Path(data).glob(f"{prefix}_Drive*.trc"),
                        key=lambda p: int(p.stem.split("Drive")[1]))
        for model, suffix in MODELS.items():
            generic = out / "Models" / f"{model}_generic.osim"
            unlocked, markers = generic_with_markers(core, model, suffix, generic)
            d = out / model / thrower
            (d / "Kinematics").mkdir(parents=True, exist_ok=True)
            w = f"{win}\\{model}\\{thrower}"
            scaled = f"{w}\\{model}_scaled.osim"
            # ScaleTool resolves its marker and output files relative to the setup's folder
            shutil.copy(f"{data}/neutral.trc", d / "neutral.trc")
            scale_setup(core, f"{win}\\Models\\{model}_generic.osim", unlocked, markers,
                        "neutral.trc", trange, meta["mass_kg"], meta["height_m"],
                        f"{model}_scaled.osim", f"{model}_scaled.mot").write(
                d / f"Setup_Scale_{thrower}.xml", xml_declaration=True, encoding="UTF-8")
            for trc in trials:
                t, _ = read_trc(trc)
                ik_setup(core, suffix, scaled, f"{win_data}\\{trc.name}", t[0], t[-1],
                         f"{w}\\Kinematics\\{trc.stem}.mot", f"{w}\\Kinematics").write(
                    d / f"Setup_IK_{trc.stem}.xml", xml_declaration=True, encoding="UTF-8")
            summary[thrower][model] = len(trials)
    (out / "run_opensim.py").write_text(RUNNER.format(base=win))
    print(summary)


if __name__ == "__main__":
    main()

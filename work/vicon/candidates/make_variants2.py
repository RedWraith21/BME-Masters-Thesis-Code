"""Second round of arm candidates (test only; nothing adopted). IK setups only: every variant
uses the arm-scaled models already made in OpenSim Candidates/scale_arm (make_variants.py).
Base is c3_combo: augmented elbow markers off, elbow keypoint weight 5, augmented wrist markers
x0.5 (OpenCap's weight 5 -> 2.5). Changes, fixed before any result:
  elbow blend   augmented elbow markers back on at x0.2 or x0.5 (weight 1 or 2.5)
  torso brace   C7, r_shoulder and L_shoulder markers x2 (5 -> 10)
  wrist kp      wrist keypoints added at weight 1 (x0.2 of 5), next to the augmented wrist
Variants: c3_t2 (brace only); c4_e020, c4_e050 (blend only); c4_e020_t2, c4_e050_t2 (both);
c5_e020_t2, c5_e050_t2 (both + wrist kp).
Usage: python make_variants2.py OPENCAP_CORE OUT_DIR WIN_BASE WIN_CANDIDATES
           CODE|DATA_DIR|WIN_DATA ..."""
import sys
from pathlib import Path

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon",
                "/path/to/project/work/vicon/shoulder", "/path/to/project/work/vicon/candidates"]
from make_shoulder_test import ik_setup, read_trc  # noqa: E402
from make_variants import ELBOW, KEYPOINTS, MODEL, WRIST, task, write  # noqa: E402
from metrics_export_analyze import THROWERS  # noqa: E402
from opensim_setup import RUNNER  # noqa: E402

TORSO = ("C7_study", "r_shoulder_study", "L_shoulder_study")
VARIANTS = {   # name: (augmented elbow factor, torso factor, wrist keypoint weight)
    "c3_t2": (0.0, 2.0, 0),
    "c4_e020": (0.2, 1.0, 0),
    "c4_e050": (0.5, 1.0, 0),
    "c4_e020_t2": (0.2, 2.0, 0),
    "c4_e050_t2": (0.5, 2.0, 0),
    "c5_e020_t2": (0.2, 2.0, 1),
    "c5_e050_t2": (0.5, 2.0, 1),
}


def ik_variant(tree, elbow, torso, wrist_kp):
    tasks = tree.getroot().find("InverseKinematicsTool/IKTaskSet/objects")
    for t in tasks.iter("IKMarkerTask"):
        name = t.get("name")
        f = elbow if name in ELBOW else 0.5 if name in WRIST else torso if name in TORSO else 1
        w = float(t.findtext("weight")) * f
        t.find("weight").text = f"{w:g}"
        t.find("apply").text = "true" if w > 0 else "false"
    kp = {"RElbow": 5, "LElbow": 5}
    if wrist_kp:
        kp.update(RWrist=wrist_kp, LWrist=wrist_kp)
    for name in KEYPOINTS:
        task(tasks, name, kp.get(name, 0), name in kp)
    return tree


def main():
    core, out, win, cand = sys.argv[1], Path(sys.argv[2]), sys.argv[3].rstrip("\\"), \
        sys.argv[4].rstrip("\\")
    bad = {code: b for code, _, _, _, b, _ in THROWERS}
    for spec in sys.argv[5:]:
        code, data, win_data = spec.split("|")
        drives = sorted((p for p in Path(data).glob(f"{code}_Drive*.trc")
                         if int(p.stem.split("Drive")[1]) not in bad[code]),
                        key=lambda p: int(p.stem.split("Drive")[1]))
        model = f"{cand}\\scale_arm\\{code}\\{MODEL}_scaled.osim"
        for v, (elbow, torso, wrist_kp) in VARIANTS.items():
            d = out / v / code
            (d / "Kinematics").mkdir(parents=True, exist_ok=True)
            (d / "Kinematics" / "README.txt").write_text("IK results are written here.\n")
            w = f"{win}\\{v}\\{code}"
            for trc in drives:
                t, _ = read_trc(trc)
                tree = ik_setup(core, "", model, f"{win_data}\\{trc.name}", t[0], t[-1],
                                f"{w}\\Kinematics\\{trc.stem}.mot", f"{w}\\Kinematics")
                write(ik_variant(tree, elbow, torso, wrist_kp), d / f"Setup_IK_{trc.stem}.xml")
        print(code, len(drives), "drives")
    (out / "run_opensim.py").write_text(RUNNER.format(base=win))


if __name__ == "__main__":
    main()

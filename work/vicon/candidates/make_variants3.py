"""Round 4 of the arm candidates (test only; nothing adopted): replacements for the folded-arm
half of Combination v3.2, plus the extended-arm partner on the shoulder model.

Option 1 = OpenCap's shoulder model (LaiUhlrich2022_shoulder: scapula translations sh_t*, so a
short reach can be met by the shoulder girdle as well as by the elbow), scaled as scale_arm
(OpenCap's recipe, fixed arm lengths, keypoint markers at the elbow and wrist joint centers) and
run with OpenCap's Setup_IK_shoulder.xml weights. Option 2 = augmented wrist markers x0.2 or
x0.1 in the folded solution instead of x0.5. Settings fixed before any result.

  scale_arm_sh   shoulder-model scaling, per session (new)
  sh_ext         shoulder model, Candidate 1 v1.1 weights (augmented elbow+wrist x0.5, no
                 keypoints): extended-arm partner for the shoulder-model hybrids
  sh_fold        option 1: shoulder model, Combination v1 weights (augmented elbow off, elbow
                 keypoint 5, augmented wrist x0.5)
  sh_fold_w020   options 1+2: as sh_fold, augmented wrist x0.2
  sh_fold_w010   options 1+2: as sh_fold, augmented wrist x0.1
  fold_w020      option 2: standard arm-scaled model (OpenSim Candidates/scale_arm),
                 Combination v1 weights with augmented wrist x0.2
  fold_w010      option 2: as fold_w020 with x0.1
Usage: python make_variants3.py OPENCAP_CORE LENGTHS.json OUT_DIR WIN_BASE WIN_CANDIDATES
           CODE|NEUTRAL_TRC|MASS|HEIGHT|DATA_DIR|WIN_DATA ..."""
import json
import shutil
import sys
from pathlib import Path

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon",
                "/path/to/project/work/vicon/shoulder", "/path/to/project/work/vicon/candidates"]
from make_shoulder_test import (generic_with_markers, ik_setup, read_trc,  # noqa: E402
                                scale_setup, scale_time_range)
from make_variants import (GENERIC, add_keypoint_markers, arm_scaling,  # noqa: E402
                           ik_variant, write)
from metrics_export_analyze import THROWERS  # noqa: E402
from opensim_setup import RUNNER  # noqa: E402

SH = "LaiUhlrich2022_shoulder"
ST = "LaiUhlrich2022"
KP_ELBOW = {"RElbow": 5, "LElbow": 5}
VARIANTS = {   # name: (shoulder model?, augmented elbow, augmented wrist, keypoints)
    "sh_ext": (True, 0.5, 0.5, {}),
    "sh_fold": (True, 0.0, 0.5, KP_ELBOW),
    "sh_fold_w020": (True, 0.0, 0.2, KP_ELBOW),
    "sh_fold_w010": (True, 0.0, 0.1, KP_ELBOW),
    "fold_w020": (False, 0.0, 0.2, KP_ELBOW),
    "fold_w010": (False, 0.0, 0.1, KP_ELBOW),
}


def main():
    core, lengths, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    win, cand = sys.argv[4].rstrip("\\"), sys.argv[5].rstrip("\\")
    L = json.load(open(lengths))
    bad = {code: b for code, _, _, _, b, _ in THROWERS}
    (out / "Models").mkdir(parents=True, exist_ok=True)
    generic = out / "Models" / f"{SH}_arm_generic.osim"
    unlocked, markers = generic_with_markers(core, SH, "_shoulder", generic)
    add_keypoint_markers(generic)
    for spec in sys.argv[6:]:
        code, neutral, mass, height, data, win_data = spec.split("|")
        trange, _ = scale_time_range(neutral)
        factors = {"humerus": L[code]["upper_arm_mm"] / GENERIC["humerus"],
                   "forearm": L[code]["forearm_mm"] / GENERIC["forearm"]}
        d = out / "scale_arm_sh" / code
        d.mkdir(parents=True, exist_ok=True)
        # ScaleTool resolves its marker and output files relative to the setup's folder
        shutil.copy(neutral, d / "neutral.trc")
        tree = scale_setup(core, f"{win}\\Models\\{SH}_arm_generic.osim", unlocked, markers,
                           "neutral.trc", trange, float(mass), float(height),
                           f"{SH}_scaled.osim", f"{SH}_scaled.mot")
        write(arm_scaling(tree, factors), d / f"Setup_Scale_{code}.xml")
        drives = sorted((p for p in Path(data).glob(f"{code}_Drive*.trc")
                         if int(p.stem.split("Drive")[1]) not in bad[code]),
                        key=lambda p: int(p.stem.split("Drive")[1]))
        for v, (sh, elbow, wrist, kp) in VARIANTS.items():
            d = out / v / code
            (d / "Kinematics").mkdir(parents=True, exist_ok=True)
            (d / "Kinematics" / "README.txt").write_text("IK results are written here.\n")
            model = (f"{win}\\scale_arm_sh\\{code}\\{SH}_scaled.osim" if sh
                     else f"{cand}\\scale_arm\\{code}\\{ST}_scaled.osim")
            w = f"{win}\\{v}\\{code}"
            for trc in drives:
                t, _ = read_trc(trc)
                tree = ik_setup(core, "_shoulder" if sh else "", model,
                                f"{win_data}\\{trc.name}", t[0], t[-1],
                                f"{w}\\Kinematics\\{trc.stem}.mot", f"{w}\\Kinematics")
                write(ik_variant(tree, elbow, wrist, kp), d / f"Setup_IK_{trc.stem}.xml")
        print(code, len(drives), "drives", {k: round(x, 4) for k, x in factors.items()})
    (out / "run_opensim.py").write_text(RUNNER.format(base=win))


if __name__ == "__main__":
    main()

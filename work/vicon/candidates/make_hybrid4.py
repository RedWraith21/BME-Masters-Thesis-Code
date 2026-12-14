"""Combination v4.x (test only): v3.2's hard switch (whole coordinate set from the folded-arm
solution when the mean elbow flexion of the two solutions is >= 60 deg, else from the
extended-arm solution) with new folded-arm solutions; both solutions on the same model.
  v4.1  option 1      sh_fold       + sh_ext   (shoulder model)
  v4.2  option 2 x0.2 fold_w020     + c1_w050  (standard arm-scaled model)
  v4.3  option 2 x0.1 fold_w010     + c1_w050
  v4.4  1+2 x0.2      sh_fold_w020  + sh_ext
  v4.5  1+2 x0.1      sh_fold_w010  + sh_ext
Writes the hybrid .mot files and Thrower 3 and 6 comparison configs.
Usage: python make_hybrid4.py OUT_DIR"""
import json
import sys
from pathlib import Path

sys.path.insert(0, "/path/to/project/work/vicon/candidates")
from make_hybrid import read  # noqa: E402

U = Path("/path/to/project/source_data/Vicon Masters Thesis")
C1, C3 = U / "OpenSim Candidates", U / "OpenSim Candidates 3"
SH_MODEL = str(C3 / "scale_arm_sh" / "{code}" / "LaiUhlrich2022_shoulder_scaled.osim")
ST_MODEL = str(C1 / "scale_arm" / "{code}" / "LaiUhlrich2022_scaled.osim")
HYBRIDS = {
    "v4_1": (C3 / "sh_fold", C3 / "sh_ext", SH_MODEL),
    "v4_2": (C3 / "fold_w020", C1 / "c1_w050", ST_MODEL),
    "v4_3": (C3 / "fold_w010", C1 / "c1_w050", ST_MODEL),
    "v4_4": (C3 / "sh_fold_w020", C3 / "sh_ext", SH_MODEL),
    "v4_5": (C3 / "sh_fold_w010", C3 / "sh_ext", SH_MODEL),
}
CUT = 60.0
V = "/path/to/project/work/vicon"


def main(out):
    out = Path(out)
    for name, (fold, ext, model) in HYBRIDS.items():
        n = 0
        for f in sorted(fold.glob("*/Kinematics/*.mot")):
            head, cols, a = read(f)
            cols_b, b = read(ext / f.relative_to(fold))[1:]
            assert cols == cols_b and a.shape == b.shape
            j = cols.index("elbow_flex_r")
            folded = ((a[:, j] + b[:, j]) / 2 >= CUT)[:, None]
            mix = a.copy()
            mix[:, 1:] = folded * a[:, 1:] + (~folded) * b[:, 1:]
            dst = out / name / f.relative_to(fold)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text("\n".join(head) + "\n" + "\n".join(
                "\t".join(f"{v:16.8f}" for v in row) for row in mix) + "\n")
            n += 1
        for cf in ("comparison_config_t6_rescale.json", "comparison_config_t3_rescale.json"):
            c = json.load(open(f"{V}/{cf}"))
            for d in c["drives"]:
                t = d["thrower"]
                d["opencap_mot"] = str(out / name / t / "Kinematics" / f"{t}_Drive{d['drive']}.mot")
                d["opencap_osim"] = model.format(code=t)
            json.dump(c, open(f"config_{name}_{cf.split('_')[2]}.json", "w"), indent=1)
        print(name, n, "files")


if __name__ == "__main__":
    main(sys.argv[1])

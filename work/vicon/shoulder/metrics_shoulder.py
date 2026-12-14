"""Test only (not adopted): every pipeline metric at every key frame with OpenCap's IK on
LaiUhlrich2022_shoulder vs the current OpenCap IK, both against Vicon (rescaled run).

Shoulder model handling (test copy, via the imported modules, nothing edited on disk): scapula
translations sh_t* are lengths; the shoulder joint centers glenohumeral_* stand in for acromial_*.
Usage: python metrics_shoulder.py TEST_DIR OUT.json"""
import json
import sys

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon"]
import ik_model  # noqa: E402
import throw_metrics as tm  # noqa: E402

ik_model.TRANSLATIONAL = set(ik_model.TRANSLATIONAL) | {
    f"sh_t{a}_{s}" for a in "xyz" for s in "rl"}
_pose = ik_model.Model.pose


def pose(self, coordinates):
    bodies, centers = _pose(self, coordinates)
    for s in "rl":
        if f"acromial_{s}" not in centers and f"glenohumeral_{s}" in centers:
            centers[f"acromial_{s}"] = centers[f"glenohumeral_{s}"]
    return bodies, centers


ik_model.Model.pose = pose
WHO = {"T6": "T6", "T3": "T3"}


def main(test_dir, out_path):
    cfg = {(d["thrower"], d["drive"]): d for d in
           json.load(open("/path/to/project/work/vicon/comparison_config_t6_rescale.json"))["drives"]
           + json.load(open("/path/to/project/work/vicon/comparison_config_t3_rescale.json"))[
               "drives"]}
    res = json.load(open("/path/to/project/work/vicon/comparison_results_both_rescale.json"))
    out = []
    for r in res:
        if not r["include"]:
            continue
        key = (r["thrower"], r["drive"])
        d = cfg[key]
        base = f"{test_dir}/LaiUhlrich2022_shoulder/{WHO[key[0]]}"
        cur, _, _ = tm.analyze(d["opencap_trc"], mot=d["opencap_mot"], model=d["opencap_osim"])
        new, _, _ = tm.analyze(d["opencap_trc"], mot=f"{base}/Kinematics/"
                               f"{key[0]}_Drive{key[1]}.mot",
                               model=f"{base}/LaiUhlrich2022_shoulder_scaled.osim")
        for x in r["rows"]:
            a, b = cur.get(x["key_frame"]) or {}, new.get(x["key_frame"]) or {}
            out.append(dict(thrower=key[0], drive=key[1], key_frame=x["key_frame"],
                            metric=x["metric"], workbook=x["opencap"], rerun=a.get(x["metric"]),
                            shoulder=b.get(x["metric"]), vicon=x["vicon_own"],
                            time_rerun=a.get("time (s)"), time_shoulder=b.get("time (s)")))
    json.dump(out, open(out_path, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:3])

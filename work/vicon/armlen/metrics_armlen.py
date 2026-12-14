"""Test only (not adopted): every pipeline metric with OpenCap's IK re-run in OpenSim 4.5 on
models whose arm segments carry Vicon's scale factors, and on the unchanged-recipe replication,
written as copies of the comparison results with the OpenCap values replaced.
Rows whose key-frame time moves are listed (their Vicon value is at the old time).
Usage: python metrics_armlen.py VARIANT=MODEL_DIR ..."""
import copy
import json
import sys

sys.path[:0] = ["/path/to/project/work", "/path/to/project/work/vicon"]
import throw_metrics as tm  # noqa: E402

V = "/path/to/project/work/vicon"
WHO = {"T6": "T6", "T3": "T3"}


def main(variants):
    cfg = {(d["thrower"], d["drive"]): d for f in ("comparison_config_t6_rescale.json",
                                                   "comparison_config_t3_rescale.json")
           for d in json.load(open(f"{V}/{f}"))["drives"]}
    res = json.load(open(f"{V}/comparison_results_both_rescale.json"))
    for label, mdir in variants:
        out, moved = copy.deepcopy(res), []
        for r in out:
            if not r["include"]:
                continue
            key = (r["thrower"], r["drive"])
            d, base = cfg[key], f"{mdir}/{WHO[key[0]]}"
            new, step, _ = tm.analyze(d["opencap_trc"],
                                      mot=f"{base}/Kinematics/{key[0]}_Drive{key[1]}.mot",
                                      model=f"{base}/LaiUhlrich2022_scaled.osim")
            for x in r["rows"]:
                f = new.get(x["key_frame"]) or {}
                if f.get("frame") is not None and f["frame"] != x["frame"]:
                    moved.append((key, x["key_frame"], x["frame"], f["frame"]))
                x["opencap"] = f.get(x["metric"])
            for x in r["plant_step"]:
                x["opencap"] = step.get(x["metric"])
        json.dump(out, open(f"results_{label}.json", "w"), indent=1)
        print(label, "moved key frames:", sorted(set((k, f, a, b) for k, f, a, b in moved)))


if __name__ == "__main__":
    main([a.split("=", 1) for a in sys.argv[1:]])

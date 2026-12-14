"""Count how often each pipeline quality check fired on the valid drives (the thesis's QA flag
table).

Runs throw_metrics.analyze on every drive in the session folders, then tallies
the QA lines over the drives that were not excluded as bad trials.

Usage (beside throw_events.py, throw_metrics.py and ik_model.py):
  python qa_flag_counts.py DATA_DIR

Each thrower folder holds <CODE>_Drive<N>.trc and .mot files and the session's
scaled model (Model/LaiUhlrich2022_scaled.osim, or LaiUhlrich2022_scaled.osim
at the folder root). Needs numpy and scipy.
"""
import collections
import glob
import os
import re
import sys

import ik_model
import throw_metrics as tm

# Drives excluded under the pre-set exclusion criteria (17 of 208).
BAD = {"T1_Drive13", "T2_Drive4", "T2_Drive5", "T4_Drive13", "T5_Drive4", "T5_Drive5",
       "T5_Drive9", "T7_Drive8", "T7_Drive11", "T3_Drive2", "T3_Drive5", "T3_Drive12",
       "T8_Drive4", "T8_Drive14", "T6_Drive3", "T12_Drive20", "T11_Drive6"}


def run(base):
    qas = {}
    for folder in sorted(os.listdir(base)):
        d = os.path.join(base, folder)
        osim = [p for p in (os.path.join(d, "Model", "LaiUhlrich2022_scaled.osim"),
                            os.path.join(d, "LaiUhlrich2022_scaled.osim")) if os.path.exists(p)]
        model = ik_model.Model(osim[0]) if osim else None
        for trc in sorted(glob.glob(os.path.join(d, "*_Drive*.trc"))):
            name = os.path.basename(trc)[:-4]
            if name in BAD:
                continue
            mot = trc[:-4] + ".mot"
            _, _, qa = tm.analyze(trc, mot=mot if os.path.exists(mot) else None, model=model)
            qas[name] = {k: str(v) for k, v in qa.items()}
    return qas


def tally(qas):
    c = collections.Counter
    print(f"{len(qas)} valid drives")
    for key, simplify in [
        ("drive type", lambda s: s.split(" ")[0]),
        ("key frames in order", str),
        ("plant check", lambda s: "no valid plant" if s.startswith("No valid plant") else s),
        ("plant foot check", lambda s: "flagged" if s.startswith("REVIEW") else s),
        ("search window edge", lambda s: s),
        ("reach back source", lambda s: s.split(" (")[0]),
        ("pull onset type", lambda s: s),
    ]:
        print(f"\n{key}:")
        for v, n in c(simplify(q[key]) for q in qas.values()).most_common():
            print(f"  {n:4d}  {v}")
    elbow = [q["elbow flexion check"] for q in qas.values()]
    print("\nelbow flexion check:")
    print("  at the joint limit at release:", sum("release: at joint limit" in e for e in elbow))
    print("  unstable at one or more key frames:", sum("unstable" in e for e in elbow))
    fit = [q["IK model fit (mm)"] for q in qas.values()]
    med = [int(re.search(r"median (\d+)", s).group(1)) for s in fit]
    p90 = [int(re.search(r"90th percentile (\d+)", s).group(1)) for s in fit]
    print(f"\nIK model fit: per-drive median {min(med)}-{max(med)}mm; "
          f"90th percentile above 50mm on {sum(x > 50 for x in p90)} drives (max {max(p90)}mm)")
    rng = sorted(int(re.search(r"range (\d+)", q["shoulder width change (mm)"]).group(1))
                 for q in qas.values())
    print(f"shoulder width change: median {rng[len(rng) // 2]}mm, max {rng[-1]}mm")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    tally(run(sys.argv[1]))

"""Verdict counts for base OpenCap under candidate accuracy bands (nothing adopted).
Threshold options: verdict from the worse thrower; single throw from RMSE, session average from
|offset|. Bland-Altman options: one verdict; reliable = |bias| <= B and the 95% limits
(|bias| + 1.96 SD) inside +-L; marginal = |bias| <= B only; unreliable = |bias| > B.
Usage: python band_options.py base_accuracy.json"""
import json
import sys
from pathlib import Path

ANGLE = {"A1 gait strict (McGinley)": (2, 5), "A2 markerless review (current)": (5, 10),
         "A3 upper-limb / throwing benchmark": (7.5, 15)}
DIST = {"D1 current": (2, 5), "D2 strict (best joint centers)": (1, 2.5),
        "D3 throwing joint-position benchmark": (3.5, 6)}
BA = {"deg": (5, 10), "cm": (2, 5)}


def label(x, b):
    return "reliable" if x <= b[0] else "marginal" if x <= b[1] else "unreliable"


def ba(stats, b):
    worst = "reliable"
    for s in stats.values():
        bias, loa = abs(s["offset"]), abs(s["offset"]) + 1.96 * s["sd"]
        v = "unreliable" if bias > b[0] else "marginal" if loa > b[1] else "reliable"
        order = ("reliable", "marginal", "unreliable")
        worst = max(worst, v, key=order.index)
    return worst


def counts(labs):
    return " / ".join(str(labs.count(x)) for x in ("reliable", "marginal", "unreliable"))


def main(path):
    rows = json.loads(Path(path).read_text())
    for r in rows:   # to degrees and centimeters
        f = 100 if r["unit"] == "m" else 1
        r["u"] = "cm" if r["unit"] == "m" else "deg"
        r["t"] = {k: {"offset": v["offset"] * f, "sd": v["sd"] * f, "rmse": v["rmse"] * f}
                  for k, v in r["throwers"].items()}
        r["rm"] = max(v["rmse"] for v in r["t"].values())
        r["of"] = max(abs(v["offset"]) for v in r["t"].values())
    out = {}
    for u, opts in (("deg", ANGLE), ("cm", DIST)):
        sub = [r for r in rows if r["u"] == u]
        print(f"{u}: {len(sub)} metrics (reliable / marginal / unreliable)")
        for name, b in opts.items():
            st = [label(r["rm"], b) for r in sub]
            sa = [label(r["of"], b) for r in sub]
            out[name] = {r["metric"]: (x, y) for r, x, y in zip(sub, st, sa)}
            print(f"  {name:38s} {b}  single throw {counts(st)}   session avg {counts(sa)}")
        labs = [ba(r["t"], BA[u]) for r in sub]
        out[f"Bland-Altman {u}"] = {r["metric"]: v for r, v in zip(sub, labs)}
        print(f"  {'Bland-Altman':38s} {BA[u]}  {counts(labs)}")
    Path("band_options.json").write_text(json.dumps(out, indent=1))
    print()
    for r in rows:
        print(f"{r['metric'][:55]:55s} {r['u']:3s} rmse {r['rm']:5.1f} |off| {r['of']:5.1f}  "
              f"BA {ba(r['t'], BA[r['u']])}")


if __name__ == "__main__":
    main(sys.argv[1])

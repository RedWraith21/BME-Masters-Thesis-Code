"""Agreement (OpenCap - Vicon, aligned frame) before and after the Vicon rescale, per thrower,
metric and key frame: bias, SD of differences, and the between-thrower bias gap.

Usage: python bias_change.py MATCHED_RESULTS.json RESCALED_RESULTS.json OUT.csv
"""
import csv
import json
import sys

import numpy as np

KF = {"reach back": "RB", "plant": "PL", "power pocket": "PP", "release": "REL", "pull onset": "PO",
      "plant step": "step"}


def diffs(results):
    out = {}
    for res in results:
        if not res["include"]:
            continue
        rows = res["rows"] + [dict(r, key_frame="plant step") for r in res["plant_step"]]
        for r in rows:
            if r["opencap"] is None or r["vicon_aligned"] is None:
                continue
            d = r["opencap"] - r["vicon_aligned"]
            if "Top-Down" in r["metric"]:
                d = (d + 180) % 360 - 180
            out.setdefault((r["metric"], KF.get(r["key_frame"], r["key_frame"]), res["thrower"]), []).append(d)
    return out


def stats(v):
    v = np.asarray(v)
    return v.mean(), (v.std(ddof=1) if len(v) > 1 else np.nan), len(v)


def main(a, b, out):
    A, B = diffs(json.load(open(a))), diffs(json.load(open(b)))
    keys = sorted({(m, k) for m, k, _ in A}, key=lambda x: (x[1], x[0]))
    rows = []
    for m, k in keys:
        row = {"metric": m, "key frame": k}
        for t in ("T3", "T6"):
            for lab, D in (("matched", A), ("rescaled", B)):
                mu, sd, n = stats(D.get((m, k, t), [np.nan]))
                row[f"{t} bias {lab}"] = round(mu, 2)
                row[f"{t} SD {lab}"] = round(sd, 2)
        for lab in ("matched", "rescaled"):
            row[f"T6-T3 bias gap {lab}"] = round(row[f"T6 bias {lab}"] - row[f"T3 bias {lab}"], 2)
            pooled = A if lab == "matched" else B
            mu, sd, n = stats(pooled.get((m, k, "T3"), []) + pooled.get((m, k, "T6"), []))
            row[f"pooled bias {lab}"], row[f"pooled SD {lab}"] = round(mu, 2), round(sd, 2)
        rows.append(row)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return rows


if __name__ == "__main__":
    for r in main(*sys.argv[1:4]):
        print(f"{r['metric'][:34]:34s} {r['key frame']:4s} T3 {r['T3 bias matched']:7.1f}->{r['T3 bias rescaled']:7.1f}"
              f"  T6 {r['T6 bias matched']:7.1f}->{r['T6 bias rescaled']:7.1f}"
              f"  gap {r['T6-T3 bias gap matched']:7.1f}->{r['T6-T3 bias gap rescaled']:7.1f}"
              f"  pooled SD {r['pooled SD matched']:6.1f}->{r['pooled SD rescaled']:6.1f}")

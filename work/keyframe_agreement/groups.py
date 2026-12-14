"""Agreement by group: throwers used to tune detection vs throwers annotated after detection was frozen (2026-11-04).
Usage: python3 -I groups.py <workbook.xlsx>   (agree.py must be in the same folder)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from agree import load, stats
rows = load(sys.argv[1])
G = {"Tuning set": {"T9", "T6", "T13", "T1", "T2", "T4", "T5", "T7", "T3", "T8"}, "Held out": {"T10", "T11", "T12"}}
G["Overall"] = G["Tuning set"] | G["Held out"]
for name, codes in G.items():
    R = [r for r in rows if r["dataset"] in codes]
    tot = {0: 0, 20: 0, 50: 0}; n = 0
    print(f"== {name} ({len(codes)} datasets, {len({r['session'] for r in R})} thrower datasets, drives {len({(r['dataset'], r['drive']) for r in R})})")
    for kf in ["RB", "PL", "PP", "REL"]:
        X = [r for r in R if r["kf"] == kf]
        d = np.array([r["d"] for r in X]); g = np.array([r["session"] for r in X]); a = np.abs(d)
        s = stats(d, g); n += len(d)
        for t in tot: tot[t] += int((a <= t).sum())
        print(f"{kf:3s} n={len(d):3d} same={np.mean(a==0)*100:5.1f}% <=1f={np.mean(a<=20)*100:5.1f}% <=3f={int((a<=50).sum())}/{len(d)} ({np.mean(a<=50)*100:5.1f}%) "
              f"bias={s['bias']:+6.1f} ms ({s['bias']/16.6667:+.2f} f) MAE={s['mae']:5.1f} RM LoA {s['rm_lo']:+6.1f} to {s['rm_hi']:+6.1f} (k={s['k']})")
    print(f"ALL n={n} same={tot[0]} ({tot[0]/n*100:.1f}%) <=1f={tot[20]} ({tot[20]/n*100:.1f}%) <=3f={tot[50]} ({tot[50]/n*100:.1f}%)")

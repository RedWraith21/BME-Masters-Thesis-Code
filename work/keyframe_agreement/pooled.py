"""Cluster-bootstrap CI for the pooled within-3-frames rate over all key frames (resampling whole thrower datasets).
Usage: python3 -I pooled.py <workbook.xlsx> [B, default 10000]   (agree.py must be in the same folder)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from agree import load, cluster_ids
rows = load(sys.argv[1]); B = int(sys.argv[2]) if len(sys.argv) > 2 else 10000
g = np.array([r["session"] for r in rows]); hit = np.array([abs(r["d"]) <= 50 for r in rows])
ids = cluster_ids(g); idx = {s: np.flatnonzero(g == s) for s in ids}
rng = np.random.default_rng(20261130); vals = []
for _ in range(B):
    sel = np.concatenate([idx[s] for s in rng.choice(ids, len(ids), replace=True)])
    vals.append(hit[sel].mean())
print(f"pooled {hit.sum()}/{len(hit)} = {hit.mean()*100:.2f}%, 95% CI {np.percentile(vals,2.5)*100:.1f} to {np.percentile(vals,97.5)*100:.1f}% ({len(ids)} thrower datasets, {B} resamples)")

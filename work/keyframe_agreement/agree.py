"""Agreement statistics for pipeline vs manual key frame times (independent of the workbook formulas).

Signed difference d = (pipeline - manual) x 1000 ms, from the sheet's 2-decimal times; + = pipeline late.
Usage: python3 -I agree.py <workbook.xlsx> [cluster: session (default; 13 thrower datasets) | person (12 people;
       T9 and T12 as one)] [B, default 10000] [seed, default 20261130]
"""
import json, re, sys
import numpy as np
import openpyxl

KF = {"RB": (1, 2), "PL": (4, 5), "PP": (7, 8), "REL": (10, 11)}  # 0-based columns of manual, pipeline
CODES = ["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8", "T9", "T10", "T11", "T12", "T13"]
# T9 and T12 are two sessions of one participant, recorded on different days: separate thrower
# datasets ("session", the primary grouping) or one person ("person", the sensitivity grouping).
PERSON = {c: ("T9" if c == "T12" else c) for c in CODES}
# Cluster order for the seeded bootstrap, the order in which the reported intervals were computed.
# Another order makes the same seed draw different resamples (the intervals then move by Monte Carlo
# noise only, about 0.1-0.2 ms).
BOOT_ORDER = ["T2", "T4", "T9", "T12", "T6", "T7", "T5", "T10", "T11", "T3", "T1", "T13", "T8"]
HIT_MS = 50.0
FRAME_MS = 1000 / 60


def load(path, sheet="Manual vs Pipeline Times"):
    ws = openpyxl.load_workbook(path, data_only=True)[sheet]
    rows = []
    for r in ws.iter_rows(min_row=2, values_only=True):
        m = re.match(r"(\w+) Drive (\d+)$", str(r[0]))
        if not m:
            continue
        for kf, (a, b) in KF.items():
            if isinstance(r[a], (int, float)) and isinstance(r[b], (int, float)):
                rows.append(dict(dataset=m[1], person=PERSON[m[1]], session=m[1], drive=int(m[2]), kf=kf,
                                 d=round((r[b] - r[a]) * 1000, 6)))
    return rows


def rm_loa(d, g):
    """Bland & Altman 2007, true value varies: one-way ANOVA of differences by subject."""
    groups = [d[g == s] for s in np.unique(g)]
    m = np.array([len(x) for x in groups]); k, n = len(groups), m.sum()
    grand = d.mean()
    msw = sum(((x - x.mean()) ** 2).sum() for x in groups) / (n - k)
    msb = sum(len(x) * (x.mean() - grand) ** 2 for x in groups) / (k - 1)
    m0 = (n ** 2 - (m ** 2).sum()) / ((k - 1) * n)
    sb2 = max(0.0, (msb - msw) / m0)
    sd = np.sqrt(sb2 + msw)
    return dict(k=k, n=int(n), msw=msw, msb=msb, m0=m0, sb2=sb2, sw2=msw, sd_rm=sd,
                rm_lo=grand - 1.96 * sd, rm_hi=grand + 1.96 * sd)


def pct(x, q):  # Excel PERCENTILE / PERCENTILE.INC = numpy linear
    return float(np.percentile(x, q * 100, method="linear"))


def stats(d, g):
    out = dict(n=len(d), bias=d.mean(), sd=d.std(ddof=1), mae=np.abs(d).mean(),
               hits=int((np.abs(d) <= HIT_MS).sum()), hit_rate=(np.abs(d) <= HIT_MS).mean(),
               p_lo=pct(d, 0.025), p_hi=pct(d, 0.975), naive_lo=d.mean() - 1.96 * d.std(ddof=1),
               naive_hi=d.mean() + 1.96 * d.std(ddof=1))
    out.update(rm_loa(d, g))
    return out


def cluster_ids(g):
    """The clusters present in g, in BOOT_ORDER (any others after them, sorted)."""
    present = set(np.unique(g).tolist())
    return np.array([c for c in BOOT_ORDER if c in present] + sorted(present - set(BOOT_ORDER)))


def boot(d, g, B, seed):
    rng = np.random.default_rng(seed)
    ids = cluster_ids(g); idx = {s: np.flatnonzero(g == s) for s in ids}
    keys = ["bias", "mae", "hit_rate", "rm_lo", "rm_hi", "p_lo", "p_hi"]
    res = {k: [] for k in keys}; skipped = 0
    for _ in range(B):
        pick = rng.choice(ids, size=len(ids), replace=True)
        if len(set(pick)) < 2:
            skipped += 1; continue
        sel = np.concatenate([idx[s] for s in pick])
        # relabel so a thrower drawn twice counts as two subjects (standard cluster bootstrap)
        gg = np.concatenate([np.full(len(idx[s]), j) for j, s in enumerate(pick)])
        s = stats(d[sel], gg)
        for k in keys:
            res[k].append(s[k])
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}
    return ci, len(res["bias"]), skipped


if __name__ == "__main__":
    path = sys.argv[1]; cluster = sys.argv[2] if len(sys.argv) > 2 else "session"
    B = int(sys.argv[3]) if len(sys.argv) > 3 else 10000; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 20261130
    rows = load(path); out = {}
    for kf in KF:
        R = [r for r in rows if r["kf"] == kf]
        d = np.array([r["d"] for r in R]); g = np.array([r[cluster] for r in R])
        s = stats(d, g); ci, used, skipped = boot(d, g, B, seed)
        s["ci"] = ci; s["boot_used"] = used; s["boot_skipped"] = skipped
        s["by"] = {t: dict(n=int((g == t).sum()), bias=float(d[g == t].mean()), mae=float(np.abs(d[g == t]).mean()),
                           hits=int((np.abs(d[g == t]) <= HIT_MS).sum())) for t in np.unique(g)}
        out[kf] = s
    print(json.dumps(out, indent=1, default=float))

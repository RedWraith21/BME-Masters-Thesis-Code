"""Reliability per metric with Thrower 6's drives left out of the Vicon comparison (Thrower 3 only).
Same differences as verdicts.py (OpenCap - Vicon aligned, Top-Down wrapped) and the same
pooled within-thrower SD and group SD from the metrics workbook (all 13 throwers' OpenCap data).
With one thrower, s_b (how bias varies between throwers) cannot be estimated, so the
between-thrower rule is shown only in its best case, s_b = 0.
Usage: python t3_only.py MOI.xlsx RESULTS.json"""
import sys
from pathlib import Path

PC = "/path/to/project/scratchpad/checks/plan_checks.py"
moi, res = sys.argv[1:3]
g = {}
sys.argv = [PC, res, moi]
exec(Path(PC).read_text().split("for clean in (False, True):")[0], g)
np = g["np"]
V = g["rows"](False)
print(f"{'metric':58s} {'both throwers':>13s} | T3 n  bias   s_w  1.96s_w pooledSD d2d"
      f" | best-case avg err vs 0.5 groupSD")
counts = {}
for k, (m, f) in g["M"].items():
    v = V[(m, f)]
    bias, tsd, wsd, bsd = g["ba2007"](v)
    d2d = 1.96 * wsd < g["pooled"][k]
    btw = np.sqrt(bsd ** 2 + wsd ** 2 / 15) < 0.5 * g["gsd"][k]
    both = "reliable" if d2d and btw else "marginal" if d2d or btw else "unreliable"
    d = np.array([b for t, b, _ in v if t == "T3"])
    sw = d.std(ddof=1)
    jd2d = 1.96 * sw < g["pooled"][k]
    best = sw / np.sqrt(15)
    jbtw = best < 0.5 * g["gsd"][k]
    lab = "reliable*" if jd2d and jbtw else "marginal*" if jd2d or jbtw else "unreliable"
    counts.setdefault("both", []).append(both)
    counts.setdefault("t3", []).append(lab)
    counts.setdefault("d2d", []).append((d2d, jd2d))
    print(f"{k[:58]:58s} {both:>13s} | {len(d):2d} {d.mean():+7.2f} {sw:6.2f} {1.96 * sw:7.2f}"
          f" {g['pooled'][k]:7.2f} {'Y' if jd2d else 'n'}  | {best:6.2f} vs {0.5 * g['gsd'][k]:6.2f}"
          f" {'Y' if jbtw else 'n'}  -> {lab}")
for key in ("both", "t3"):
    labs = counts[key]
    print(key, {lab: labs.count(lab) for lab in sorted(set(labs))})
print("drive-to-drive passes: both throwers", sum(a for a, _ in counts["d2d"]),
      "T3 only", sum(b for _, b in counts["d2d"]))

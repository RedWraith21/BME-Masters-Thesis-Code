"""Key frames, pull onset, QA flags and diagnostics for one data folder with the current code."""
import sys, glob, re; sys.path.insert(0, "/path/to/project/work")
import numpy as np, throw_events as te, throw_metrics as tm
def num(p): return int(re.findall(r"(\d+)\.trc$", p)[0])
ok = ("full load", "ok", "reversal", "pause", "elbow rule", "n/a")
f2 = lambda v: v if isinstance(v, str) else f"{v:.2f}"
for p in sorted(glob.glob(f"/path/to/project/data/{sys.argv[1]}/*.trc"), key=num):
    t, fs, M = te.load_trc(p)
    sp = lambda s: (np.linalg.norm(np.gradient(tm.lowpass(M[f"{s}_mwrist_study"], fs, 12), axis=0), axis=1) * fs).max()
    try:
        per, ps, qa = tm.analyze(p, mot=p[:-4] + ".mot")
    except Exception as e:
        print(f"{num(p):>3} fails: {e} | len {t[-1]:.2f} | wrist R {sp('r'):.1f} L {sp('L'):.1f}"); continue
    k = {x: per[x]["time (s)"] for x in per}; po = qa["pull onset frame"]
    po = po if isinstance(po, str) else t[po]
    flags = [f"{x}: {qa[x]}" for x in ("plant check", "plant foot check", "search window edge", "pull onset type",
                                       "reach back source", "elbow flexion check") if str(qa[x]) not in ok]
    if not qa["key frames in order"]: flags.append("KEY FRAMES OUT OF ORDER")
    fwd, _ = te.hand_forward_speed(M, fs, "r", 12.0)
    pp, rel = per["power pocket"]["frame"], per["release"]["frame"]
    print(f"{num(p):>3} {f2(k['reach back'])} {f2(po)} {f2(k['plant'])} {f2(k['power pocket'])} {f2(k['release'])} "
          f"| len {t[-1]:.2f} | wrist R {sp('r'):.1f} L {sp('L'):.1f} | {qa['drive type'][:28]} | PP->REL {t[rel]-t[pp]:.2f} fwd@PP {fwd[pp]:+.1f} | "
          + " ; ".join(flags))

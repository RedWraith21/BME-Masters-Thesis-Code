"""TEST ONLY: a signed Top-Down angle. Where the arm points across all recorded frames, and how
many jumps / key-frame values near the wrap each candidate signed scale would have."""
import pickle, sys
import numpy as np
sys.path.insert(0, "/path/to/project/work")
R = pickle.load(open("/path/to/project/work/all_trials.pkl", "rb"))
TD = "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)"
SV = "Elbow-Shoulder Line to Shoulder Line Side View Angle (deg)"
frames, window, keys = [], [], []
series = []
for code, r in R.items():
    for d, t in r["trials"].items():
        if isinstance(t, str): continue
        x = np.asarray(t["series"][TD], float); sv = np.asarray(t["series"][SV], float)
        rel = t["per_frame"]["release"]["frame"]; time = t["time"]
        frames.append(x)
        w = (time >= time[rel] - 1.0) & (time <= time[rel] + 0.5)
        window.append(x[w]); series.append((code, d, x, sv, time - time[rel]))
        for k in ("reach back", "power pocket", "release"):
            keys.append(t["per_frame"][k][TD])
frames, window, keys = np.concatenate(frames), np.concatenate(window), np.array(keys)
print("frames:", len(frames), "| throw window (-1.0 to +0.5 s):", len(window), "| key-frame values:", len(keys))
print("\nFrames within +-20 deg of each direction (current 0-360 scale):")
print(" dir   all frames   throw window   key frames")
for c in range(0, 360, 30):
    near = lambda v: (np.abs((v - c + 180) % 360 - 180) <= 20).sum()
    print(f"{c:4d}   {near(frames):9d}   {near(window):9d}   {near(keys):9d}")
for zero in (90, 180):
    wrap = (zero + 180) % 360
    def signed(v): return (v - zero + 180) % 360 - 180
    jumps = sum(int((np.abs(np.diff(signed(x))) > 180).sum()) for _, _, x, _, _ in series)
    jw = sum(int((np.abs(np.diff(signed(x))) > 180)[(rt[:-1] >= -1.0) & (rt[:-1] <= 0.5)].sum()) for _, _, x, _, rt in series)
    s = signed(keys)
    print(f"\nZero at current {zero} (wrap at current {wrap}): jumps {jumps} (in throw window {jw}); "
          f"key values range {s.min():.1f} to {s.max():.1f}; within 30 deg of the wrap: {(np.abs(s) > 150).sum()}")
print("\nCurrent scale: jumps", sum(int((np.abs(np.diff(x)) > 180).sum()) for _, _, x, _, _ in series))
# Jumps under zero = 90: where and with what arm elevation
def signed90(v): return (v - 90 + 180) % 360 - 180
for code, d, x, sv, rt in series:
    y = signed90(x)
    for i in np.where(np.abs(np.diff(y)) > 180)[0]:
        print(f"  zero=90 jump: {code}{d} t={rt[i]:+.2f}s  {y[i]:.1f} -> {y[i+1]:.1f}  side view {sv[i]:.1f}")

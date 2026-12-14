"""TEST ONLY: proposed signed Top-Down angle, 0 = elbow straight in front, - = toward the trail
(non-throwing) shoulder, + = away from it; wraps at +-180 (elbow straight behind).
Checks the key-frame values and raw-series jumps against the current 0-360 scale."""
import pickle
import numpy as np
R = pickle.load(open("/path/to/project/work/all_trials.pkl", "rb"))
TD = "Elbow-Shoulder Line to Shoulder Line Top-Down Angle (deg)"
def proposed(v): return (np.asarray(v, float) - 90 + 180) % 360 - 180
def circ_mean(v):
    c = np.degrees(np.arctan2(np.sin(np.radians(v)).sum(), np.cos(np.radians(v)).sum()))
    return c + ((v - c + 180) % 360 - 180).mean()
allk, need_wrap_now, need_wrap_new = [], [], []
for code, r in R.items():
    for k in ("reach back", "power pocket", "release"):
        cur = np.array([t["per_frame"][k][TD] for t in r["trials"].values() if not isinstance(t, str)])
        new = proposed(cur); allk.extend(new)
        # does a plain average differ from the wrap-aware one? (i.e. the set straddles the wrap)
        if abs(((circ_mean(cur) - cur.mean()) + 180) % 360 - 180) > 0.5: need_wrap_now.append(f"{code} {k}")
        if abs(((circ_mean(new) - new.mean()) + 180) % 360 - 180) > 0.5: need_wrap_new.append(f"{code} {k}")
allk = np.array(allk)
print(f"key-frame values on the proposed scale: {allk.min():.1f} to {allk.max():.1f}; "
      f"within 30 deg of the +-180 wrap: {(np.abs(allk) > 150).sum()}")
print("sets where a plain average is wrong - current scale:", need_wrap_now)
print("sets where a plain average is wrong - proposed scale:", need_wrap_new)
for code in ("T8", "T10"):
    v = proposed([t["per_frame"]["reach back"][TD] for t in R[code]["trials"].values() if not isinstance(t, str)])
    print(code, "reach back, proposed:", np.round(np.sort(v), 1))

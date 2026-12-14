"""Per drive: match each synced view to its raw video, fit the .trc vertical shift on OpenCap's 2D
keypoints, and write clean gridded key-frame images for manual marking (no overlays)."""
import json
import os
import pickle
import sys

sys.path.insert(0, "/path/to/project/work")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.optimize import least_squares  # noqa: E402

import throw_events as te  # noqa: E402
from camproj import TRC_FROM_CHECKER, camera  # noqa: E402
from safe_pickle import load  # noqa: E402

BODY25 = {"Neck": 1, "RShoulder": 2, "RElbow": 3, "RWrist": 4, "LShoulder": 5, "LElbow": 6,
          "LWrist": 7, "RHip": 9, "RKnee": 10, "RAnkle": 11, "LHip": 12, "LKnee": 13,
          "LAnkle": 14, "RHeel": 24, "LHeel": 21}
SESSION = {"T9": ("T9", "T9"), "T12": ("T12", "T12")}
VID = "/path/to/project/source_data/IK vs Marker Videos"
DATA = "/path/to/project/source_data/Corrected Drive Data"


def gray_frames(path, size=(90, 160)):
    cap, out = cv2.VideoCapture(path), []
    while True:
        ok, f = cap.read()
        if not ok:
            return np.array(out)
        out.append(cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY), size).astype(float))


def best_offset(raw, syn):
    errs = [np.mean([np.abs(raw[o + j] - syn[j]).mean() for j in range(0, len(syn), 4)])
            for o in range(len(raw) - len(syn) + 1)]
    o = int(np.argmin(errs))
    return o, errs[o]


def project(cam, pts_chk_mm):
    rvec, _ = cv2.Rodrigues(cam["rotation"])
    px, _ = cv2.projectPoints(pts_chk_mm.reshape(-1, 1, 3), rvec, cam["translation"],
                              cam["intrinsicMat"], cam["distortion"])
    return px.reshape(-1, 2)


def to_checker(pts_trc, shift):
    return (TRC_FROM_CHECKER.T @ (np.asarray(pts_trc) + shift).T).T * 1000.0


def main(code, drive, frames_json, out_dir, s=2.0):
    sess, data_dir = SESSION[code]
    trial = f"{code}_Drive{drive}"
    root = f"{VID}/{sess}"
    t, fs, M = te.load_trc(f"{DATA}/{data_dir}/{trial}.trc")
    key = json.loads(frames_json)
    raws = {c: f"{root}/Videos/{c}/InputMedia/{trial}/{trial}.mov" for c in ("Cam0", "Cam1")}
    raw_g = {c: gray_frames(p) for c, p in raws.items()}
    info = {"trial": trial, "key_frames": key, "views": {}}
    P3, P2, V = [], [], []
    for view in ("Cam0", "Cam1"):
        syn = gray_frames(f"{root}/Videos/{view}/InputMedia/{trial}/{trial}_sync.mp4")
        assert len(syn) == len(t), (len(syn), len(t))
        match = {c: best_offset(raw_g[c], syn) for c in raws}
        src = min(match, key=lambda c: match[c][1])
        off = match[src][0]
        kp = load(f"{root}/Videos/{view}/OutputPkl/{trial}_keypoints.pkl")
        info["views"][view] = {"raw": raws[src], "raw_folder": src, "offset": off,
                               "match_err": round(match[src][1], 2),
                               "other_err": round(match[[c for c in raws if c != src][0]][1], 2),
                               "pkl_frames": len(kp), "raw_frames": len(raw_g[src])}
        for k in range(0, len(t), 2):
            i = off + k
            if i >= len(kp) or not kp[i]:
                continue
            a = np.array(kp[i][0]["pose_keypoints_2d"]).reshape(-1, 3)
            for n, j in BODY25.items():
                if a[j, 2] > 0.6:
                    P3.append(M[n][k]); P2.append(a[j, :2]); V.append(view)
    cams = {v: camera(f"{root}/Videos/{v}/cameraIntrinsicsExtrinsics.pickle") for v in ("Cam0", "Cam1")}
    P3, P2, V = np.array(P3), np.array(P2), np.array(V)

    def res(shift):
        out = np.zeros_like(P2)
        for v in cams:
            m = V == v
            out[m] = project(cams[v], to_checker(P3[m], shift)) - P2[m]
        return out.ravel()
    fit = least_squares(res, np.zeros(3))
    r = np.linalg.norm(fit.fun.reshape(-1, 2), axis=1)
    info["shift"] = fit.x.tolist()
    info["reproj_median_px"] = {v: round(float(np.median(r[V == v])), 2) for v in cams}

    # clean gridded crops at each key frame (full-resolution portrait frames)
    os.makedirs(out_dir, exist_ok=True)
    for label, k in key.items():
        for view, cam in cams.items():
            vi = info["views"][view]
            cap = cv2.VideoCapture(vi["raw"])
            cap.set(cv2.CAP_PROP_POS_FRAMES, vi["offset"] + k)
            ok, img = cap.read()
            pts = project(cam, to_checker(np.array([M[n][k] for n in BODY25]), fit.x))
            x0, y0 = (pts.min(0) - 90).astype(int)
            x1, y1 = (pts.max(0) + 90).astype(int)
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, img.shape[1]), min(y1, img.shape[0])
            crop = img[y0:y1, x0:x1].copy()
            crop = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
            for gx in range((x0 // 20 + 1) * 20, x1, 20):
                X = int((gx - x0) * s)
                major = gx % 100 == 0
                cv2.line(crop, (X, 0), (X, crop.shape[0]), (0, 255, 255) if major else (200, 200, 200), 1)
                if major:
                    cv2.putText(crop, str(gx), (X + 2, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            for gy in range((y0 // 20 + 1) * 20, y1, 20):
                Y = int((gy - y0) * s)
                major = gy % 100 == 0
                cv2.line(crop, (0, Y), (crop.shape[1], Y), (0, 255, 255) if major else (200, 200, 200), 1)
                if major:
                    cv2.putText(crop, str(gy), (2, Y - 3), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 1)
            name = f"{trial}_{label}_{view}.png"
            cv2.imwrite(os.path.join(out_dir, name), crop)
            info.setdefault("crops", {})[name] = [int(x0), int(y0), int(x1), int(y1), s]
    with open(os.path.join(out_dir, f"{trial}_info.json"), "w") as fh:
        json.dump(info, fh, indent=1)
    print(trial, "shift", np.round(fit.x, 3), "reproj median px", info["reproj_median_px"],
          {v: (d["raw_folder"], d["offset"], d["match_err"], d["other_err"]) for v, d in info["views"].items()})


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4], float(sys.argv[5]) if len(sys.argv) > 5 else 2.0)

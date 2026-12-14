"""Draw the marker (red) and IK (blue) shoulder line and upper arm on both camera views at one key
frame, plus OpenCap's own 2D keypoints (white) for reference."""
import json, os, sys
sys.path.insert(0, "/path/to/project/work"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2, numpy as np
import throw_events as te, throw_metrics as tm
from camproj import camera
from fk import Model, load_mot
from prep import DATA, SESSION, VID, project, to_checker
digit, trial, label, out = sys.argv[1:5]
info = json.load(open(f"{digit}/{trial}_info.json")); code = trial.split("_")[0]; sess, ddir = SESSION[code]
k = info["key_frames"][label]; trc = f"{DATA}/{ddir}/{trial}.trc"
t, fs, M = te.load_trc(trc); L = tm.landmarks(M, fs)
m = Model(f"{VID}/{sess}/OpenSimData/Model/LaiUhlrich2022_scaled.osim"); mot = load_mot(trc[:-4] + ".mot")
w = m.pose({n: mot[n][k] for n in mot if n != "time"})
sets = {"markers (acromion -> elbow markers)": ((0, 0, 255), [L["other shoulder"][k], L["shoulder"][k], L["elbow"][k], L["wrist"][k]]),
        "IK (joint centers)": ((255, 120, 0), [w["humerus_l"][1], w["humerus_r"][1], w["ulna_r"][1], w["hand_r"][1]])}
panels = []
for view in ("Cam0", "Cam1"):
    cam = camera(f"{VID}/{sess}/Videos/{view}/cameraIntrinsicsExtrinsics.pickle"); vi = info["views"][view]
    cap = cv2.VideoCapture(vi["raw"]); cap.set(cv2.CAP_PROP_POS_FRAMES, vi["offset"] + k); ok, img = cap.read()
    for name, (col, pts) in sets.items():
        px = project(cam, to_checker(np.array(pts), np.array(info["shift"]))).astype(int)
        cv2.line(img, tuple(px[0]), tuple(px[1]), col, 3)
        cv2.line(img, tuple(px[1]), tuple(px[2]), col, 3); cv2.line(img, tuple(px[2]), tuple(px[3]), col, 2)
        for p in px: cv2.circle(img, tuple(p), 5, col, -1)
    x0, y0, x1, y1, _ = info["crops"][f"{trial}_{label}_{view}.png"]
    panels.append(cv2.resize(img[y0:y1, x0:x1], None, fx=1.5, fy=1.5))
h = max(p.shape[0] for p in panels)
panels = [cv2.copyMakeBorder(p, 0, h - p.shape[0], 0, 10, cv2.BORDER_CONSTANT, value=(255, 255, 255)) for p in panels]
canvas = np.hstack(panels)
cv2.putText(canvas, f"{trial} {label}: red = markers, blue = IK", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
cv2.imwrite(out, canvas)

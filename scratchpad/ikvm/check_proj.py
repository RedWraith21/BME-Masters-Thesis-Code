"""Overlay the .trc's triangulated keypoints on a synced video frame and compare with the 2D
keypoints OpenCap detected (pose pickle)."""
import sys
import cv2
import numpy as np
sys.path.insert(0, "/path/to/project/work"); sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import throw_events as te
from camproj import camera, project, camera_center_trc
from safe_pickle import load

root, trial, cam_name, frame, out = sys.argv[1:6]
frame = int(frame)
t, fs, M = te.load_trc(f"{root}/MarkerData/{trial}.trc")
cam = camera(f"{root}/Videos/{cam_name}/cameraIntrinsicsExtrinsics.pickle")
print("camera center (trc frame, m):", camera_center_trc(cam).round(2))
cap = cv2.VideoCapture(f"{root}/Videos/{cam_name}/InputMedia/{trial}/{trial}_sync.mp4")
n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.set(cv2.CAP_PROP_POS_FRAMES, frame); ok, img = cap.read()
print("sync frames", n, "trc frames", len(t), "image", img.shape)
scale = img.shape[1] / 720.0
names = ["RShoulder", "RElbow", "RWrist", "LShoulder", "LElbow", "LWrist", "RHip", "LHip", "RKnee", "LKnee", "RAnkle", "LAnkle", "RHeel", "LHeel", "Neck"]
pts = np.array([M[nm][frame] for nm in names])
px = project(cam, pts, scale)
for (x, y), nm in zip(px, names):
    cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)
kp = load(f"{root}/Videos/{cam_name}/OutputPkl/{trial}_keypoints.pkl")
print("pkl frames", len(kp), type(kp[0]))
body25 = {"RShoulder": 2, "RElbow": 3, "RWrist": 4, "LShoulder": 5, "LElbow": 6, "LWrist": 7, "RHip": 9, "LHip": 12, "RKnee": 10, "LKnee": 13, "RAnkle": 11, "LAnkle": 14, "RHeel": 24, "LHeel": 21, "Neck": 1}
f0 = kp[0]
print("frame0 sample:", str(f0)[:200])
cv2.imwrite(out, img)
np.save(out + ".px.npy", px)

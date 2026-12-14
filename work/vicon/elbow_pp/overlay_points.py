"""2D points to draw on the power-pocket frames of one drive, per camera, plus head-mask boxes.

For each OpenCap .trc frame PP-2..PP+2 and camera: video frame index, OpenPose right-arm
keypoints of the matched person, OpenCap's augmented arm markers and IK joint centers, Vicon's
arm markers and IK joint centers (Vicon time = OpenCap time - lag, Vicon point -> OpenCap frame
by the sync's R, p), all projected with OpenCap's calibration and that camera's fitted vertical
shift; head boxes of every detected person (nose, eyes, ears, neck).
Usage: python overlay_points.py THROWER DRIVE OUT.json
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent)); sys.path.insert(0, str(HERE.parent.parent))
from camproj import project  # noqa: E402
from compare import C, vicon_landmarks  # noqa: E402
from ik_model import Model  # noqa: E402
from kp_match import BODY25, detections, match, trc_keypoints  # noqa: E402
from sync import align, sample, vicon_markers  # noqa: E402
from throw_events import load_mot, load_trc  # noqa: E402
from throw_metrics import ik_landmarks  # noqa: E402
from tri import cams  # noqa: E402

U = "/path/to/project/source_data/Corrected Drive Data"
HEAD = (0, 15, 16, 17, 18)          # nose, eyes, ears
OC_MK = ("r_shoulder_study", "r_lelbow_study", "r_melbow_study", "r_lwrist_study", "r_mwrist_study")
V_MK = ("RSHO", "RUPA", "RELB", "RFRM", "RWRA", "RWRB")


def head_boxes(det):
    """[x0, y0, x1, y1] per person: head keypoints (and neck) padded generously."""
    out = []
    for p in det:
        pts = p[list(HEAD), :2]
        pts = pts[np.isfinite(pts).all(1)]
        neck = p[1, :2]
        if len(pts) == 0 and not np.isfinite(neck).all():
            continue
        if len(pts) == 0:
            pts = neck[None]
        c = pts.mean(0)
        size = 70.0
        if np.isfinite(neck).all():
            size = max(size, 1.3 * np.linalg.norm(c - neck))
        if len(pts) > 1:
            size = max(size, 1.2 * np.ptp(pts, axis=0).max())
        out.append([float(c[0] - size), float(c[1] - 1.4 * size), float(c[0] + size), float(c[1] + size)])
    return out


def main(thrower, drive, out_path):
    who = {"T6": "T6", "T3": "T3"}[thrower]
    tag = f"{thrower}_Drive{drive}"
    cfg = {(d["thrower"], d["drive"]): d for d in json.load(open(HERE / "config_both_rescale.json"))["drives"]}[(thrower, drive)]
    res = {(r["thrower"], r["drive"]): r for r in json.load(open(HERE.parent / "comparison_results_both_rescale.json"))}[(thrower, drive)]
    pp = next(x["frame"] for x in res["rows"] if x["key_frame"] == "power pocket")
    cs = cams(who)
    X = trc_keypoints(f"{U}/{who}/{tag}.trc")
    D = [detections(f"{U}/{who}/Cam{c}/OutputPkl/{tag}_keypoints.pkl") for c in (0, 1)]
    M = [match(cs[c], X, D[c], shifts=np.arange(-0.5, 2.51, 0.05)) for c in (0, 1)]
    t_o, fs, oc = load_trc(cfg["opencap_trc"])
    t_o = t_o - t_o[0]
    _, qo = load_mot(cfg["opencap_mot"])
    ik_o, _ = ik_landmarks(Model(cfg["opencap_osim"]), qo, len(t_o), "r")
    sync = align(cfg["vicon_c3d"], cfg["opencap_trc"])
    tv, vm = vicon_markers(cfg["vicon_c3d"])
    tm, qv = load_mot(cfg["vicon_mot"]); tm = tm - tm[0]
    v_model = Model(cfg["vicon_osim"])
    t_trc, _, vtrc = load_trc(cfg["vicon_trc"])
    vtrc = {k: np.array([np.interp(tm, t_trc - t_trc[0], v[:, i]) for i in range(3)]).T for k, v in vtrc.items()}
    _, ik_v, _ = vicon_landmarks(v_model, qv, vtrc)
    Rv = sync["R"] @ C.T
    frames = []
    for f in range(pp - 2, pp + 3):
        tvic = t_o[f] + sync["lag"]
        vmk = {k: sample(tv, vm[k], np.array([tvic]))[0] @ sync["R"].T + sync["p"] for k in V_MK if k in vm}
        j = int(np.argmin(abs(tm - tvic)))
        vjc = {k: Rv @ ik_v[k][j] + sync["p"] for k in ("shoulder", "elbow", "wrist")}
        ojc = {k: ik_o[k][f] for k in ("shoulder", "elbow", "wrist")}
        omk = {k: oc[k][f] for k in OC_MK}
        rec = {"trc_frame": f, "rel": f - pp, "cams": []}
        for c in (0, 1):
            s = M[c]["shift"]
            proj = lambda P: {k: (project(cs[c], (np.asarray(v) - [0, s, 0])[None])[0].tolist()
                                  if np.isfinite(v).all() else None) for k, v in P.items()}
            vf = f + M[c]["offset"]
            kp = M[c]["kp"][f]
            rec["cams"].append(dict(
                cam=c, video_frame=int(vf),
                openpose={n: kp[BODY25[n]].tolist() for n in ("RShoulder", "RElbow", "RWrist", "Neck", "LShoulder")},
                opencap_markers=proj(omk), opencap_joints=proj(ojc),
                vicon_markers=proj(vmk), vicon_joints=proj(vjc),
                heads=head_boxes(D[c][vf]) if 0 <= vf < len(D[c]) else []))
        frames.append(rec)
    out = dict(thrower=thrower, drive=drive, pp=pp, lag=sync["lag"], sync_rms=sync["rms"],
               reproj=[m["err"] for m in M], offsets=[m["offset"] for m in M], frames=frames)
    Path(out_path).write_text(json.dumps(out, indent=1))
    print(tag, "PP trc frame", pp, "offsets", out["offsets"], "video frames cam0/cam1:",
          [r["cams"][0]["video_frame"] for r in frames], [r["cams"][1]["video_frame"] for r in frames],
          "sync RMS %.0f mm" % (sync["rms"] * 1000))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])

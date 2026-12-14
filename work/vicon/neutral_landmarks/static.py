"""Mean Vicon static-trial marker positions (m) from an OpenSim .trc."""
import numpy as np


def static_markers(path):
    lines = open(path).read().splitlines()
    names = [n for n in lines[3].split("\t")[2:] if n]
    data = np.array([[float(v) if v else np.nan for v in ln.split("\t")[2:2 + 3 * len(names)]]
                     for ln in lines[5:] if ln.strip()])
    m = np.nanmean(data, axis=0).reshape(-1, 3)
    return dict(zip(names, m))

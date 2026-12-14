"""Minimal C3D reader (Intel float or integer files): header, parameters, 3D point data.

read(path) -> dict(rate, first_frame, labels, points (n_frames, n_points, 3) in file units,
                   residual (n_frames, n_points), units, params {GROUP: {NAME: value}},
                   analog_rate, analog_channels)
Invalid points (residual < 0) are NaN.
"""
import struct

import numpy as np


def _param_value(dtype, dims, raw):
    if dtype == -1:                                       # characters
        if not dims:
            return raw.decode("latin-1")
        if len(dims) == 1:
            return raw.decode("latin-1").rstrip()
        width = dims[0]
        count = int(np.prod(dims[1:]))
        return [raw[i * width:(i + 1) * width].decode("latin-1").strip() for i in range(count)]
    fmt = {1: "b", 2: "h", 4: "f"}[abs(dtype)]
    n = int(np.prod(dims)) if dims else 1
    vals = struct.unpack("<" + fmt * n, raw[: n * abs(dtype)])
    return vals[0] if not dims else np.array(vals).reshape(dims[::-1])


def read(path):
    data = open(path, "rb").read()
    param_block = data[0]
    (n_points, analog_per_frame, first, last, max_gap, scale, data_block, analog_per_point,
     rate) = struct.unpack("<HHHHHfHHf", data[2:24])
    p = (param_block - 1) * 512
    n_param_blocks, proc = data[p + 2], data[p + 3]
    if proc != 84:
        raise ValueError(f"processor type {proc} not supported (Intel only)")
    params, groups = {}, {}
    i = p + 4
    end = p + n_param_blocks * 512
    while i < end:
        nlen, gid = struct.unpack("<bb", data[i:i + 2])
        if nlen == 0:
            break
        name = data[i + 2:i + 2 + abs(nlen)].decode("latin-1").upper()
        j = i + 2 + abs(nlen)
        offset = struct.unpack("<h", data[j:j + 2])[0]
        nxt = j + offset if offset else end
        k = j + 2
        if gid < 0:                                       # group
            groups[-gid] = name
            params.setdefault(name, {})
        else:                                             # parameter
            dtype, ndim = struct.unpack("<bB", data[k:k + 2])
            dims = list(data[k + 2:k + 2 + ndim])
            k += 2 + ndim
            size = abs(dtype) * (int(np.prod(dims)) if dims else 1)
            params.setdefault(gid, {})[name] = _param_value(dtype, dims, data[k:k + size])
        i = nxt
    named = {}
    for gid, gname in groups.items():
        named[gname] = params.get(gid, {})
    pt = named.get("POINT", {})
    labels = pt.get("LABELS", [])
    for extra in ("LABELS2", "LABELS3"):
        labels = list(labels) + list(pt.get(extra, []))
    n_frames = last - first + 1
    n_analog = analog_per_frame
    is_float = scale < 0
    word = 4 if is_float else 2
    per_frame = (4 * n_points + n_analog) * word
    start = (data_block - 1) * 512
    raw = data[start:start + per_frame * n_frames]
    fmt = "f" if is_float else "h"
    arr = np.frombuffer(raw, dtype="<" + fmt).reshape(n_frames, -1).astype(float)
    pts = arr[:, : 4 * n_points].reshape(n_frames, n_points, 4)
    xyz = pts[..., :3] * (1.0 if is_float else abs(scale))
    resid = pts[..., 3]                                    # negative = point not valid
    xyz[resid < 0] = np.nan
    xyz[(xyz == 0).all(axis=2)] = np.nan
    an = named.get("ANALOG", {})
    return dict(rate=rate, first_frame=first, labels=list(labels)[:n_points], points=xyz,
                residual=resid, units=pt.get("UNITS", ""), params=named,
                analog_rate=float(an.get("RATE", 0) or 0),
                analog_channels=list(an.get("LABELS", [])))


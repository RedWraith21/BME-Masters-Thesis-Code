"""Eye-marking helper. Stage A: zoomed tiles (absolute px grid) around guesses in their view.
Stage B: tiles in the other view with the epipolar line of each stage-A mark drawn.
Spec JSON: {name: {"A": view, "a": [x, y] (guess or final), "b": [x, y] (guess, stage B)}}.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
from fixcal import corrected  # noqa: E402
from silh import epiline  # noqa: E402

H, F = 36, 6


def tile(img, c, name, line=None, extra=()):
    x0, y0 = int(round(c[0])) - H, int(round(c[1])) - H
    pad = cv2.copyMakeBorder(img, 200, 200, 200, 200, cv2.BORDER_CONSTANT)
    t = pad[y0 + 200:y0 + 200 + 2 * H + 1, x0 + 200:x0 + 200 + 2 * H + 1]
    t = cv2.resize(t, None, fx=F, fy=F, interpolation=cv2.INTER_CUBIC)
    P = lambda q: (int((q[0] - x0) * F + F / 2), int((q[1] - y0) * F + F / 2))
    for v in range((x0 // 2 + 1) * 2, x0 + 2 * H + 1, 2):
        big = v % 10 == 0
        X = P((v, 0))[0]
        cv2.line(t, (X, 0), (X, 10 if big else 4), (0, 255, 255), 1)
        if big:
            cv2.line(t, (X, 0), (X, t.shape[0]), (0, 200, 255), 1, lineType=cv2.LINE_4) if v % 20 == 0 else None
            cv2.putText(t, str(v), (X - 12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    for v in range((y0 // 2 + 1) * 2, y0 + 2 * H + 1, 2):
        big = v % 10 == 0
        Y = P((0, v))[1]
        cv2.line(t, (0, Y), (10 if big else 4, Y), (0, 255, 255), 1)
        if big:
            cv2.line(t, (0, Y), (t.shape[1], Y), (0, 200, 255), 1) if v % 20 == 0 else None
            cv2.putText(t, str(v), (12, Y + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
    if line is not None:
        o, w = line
        p1, p2 = o + w * ((x0 - 50 - o[0]) / w[0]), o + w * ((x0 + 2 * H + 50 - o[0]) / w[0])
        cv2.line(t, P(p1), P(p2), (255, 0, 255), 1)
    for q, col in extra:
        cv2.drawMarker(t, P(q), col, cv2.MARKER_TILTED_CROSS, 12, 1)
    t = cv2.copyMakeBorder(t, 18, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    cv2.putText(t, name, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
    return t


def sheet(tiles, out, cols=3):
    while len(tiles) % cols:
        tiles.append(np.full_like(tiles[0], 255))
    cv2.imwrite(out, np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]))


if __name__ == '__main__':
    person, specf, stage, out = sys.argv[1:5]
    names = sys.argv[5].split(',') if len(sys.argv) > 5 else None
    cs = corrected(1)
    imgs = [cv2.imread(f'{person}_Cam{i}.png') for i in (0, 1)]
    kp = [np.load(f'kp_{person}_{i}.npy') for i in (0, 1)]
    spec = json.load(open(specf))
    tiles = []
    for n, s in spec.items():
        if names and n not in names:
            continue
        a = np.array(s['a'], float)
        if stage == 'A':
            ex = [(kp[s['A']][s['kp'], :2], (255, 0, 0))] if 'kp' in s else []
            tiles.append(tile(imgs[s['A']], a, f"{n} Cam{s['A']} (A)", extra=ex))
        else:
            o, w = epiline(cs, a, s['A'])
            b = np.array(s.get('b', a), float)
            b = o + ((b - o) @ w) * w
            ex = [(kp[1 - s['A']][s['kp'], :2], (255, 0, 0))] if 'kp' in s else []
            tiles.append(tile(imgs[1 - s['A']], b, f"{n} Cam{1 - s['A']} (B)", (o, w), ex))
    sheet(tiles, out)

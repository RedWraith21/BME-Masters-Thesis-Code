"""Straightened scan strips for reading limb edges by eye.

Stage A: for each joint, a strip along the scan line in view A (perpendicular to the limb axis,
through the level point). Stage B (needs edge readings for A): a strip along the epipolar line of
the A midpoint in view B, centered at the point nearest the rough guess.
Strip: s from -L to +L px along the line (columns), t from -T to +T px across it (rows), f x zoom.
Ticks every 2 px along s, labels every 10 px.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
from silh import epiline  # noqa: E402
from tri import triangulate  # noqa: E402
from fixcal import corrected  # noqa: E402

T, F = 30, 5


def strip(img, p, u, L):
    n = np.array([-u[1], u[0]])
    s = np.arange(-L, L + 1e-9, 1.0 / F)
    t = np.arange(-T, T + 1e-9, 1.0 / F)
    S, Tt = np.meshgrid(s, t)
    X = (p[0] + S * u[0] + Tt * n[0]).astype(np.float32)
    Y = (p[1] + S * u[1] + Tt * n[1]).astype(np.float32)
    im = cv2.remap(img, X, Y, cv2.INTER_CUBIC)
    h = 2 * T * F
    for x in range(0, im.shape[1], 6):
        im[T * F, x:x + 3] = (0, 255, 0)
    im = cv2.copyMakeBorder(im, 0, 22, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for k in range(-int(L), int(L) + 1, 2):
        x = int((k + L) * F)
        big = k % 10 == 0
        cv2.line(im, (x, h - (10 if big else 4)), (x, h), (0, 255, 255), 1)
        if big:
            cv2.putText(im, str(k), (x - 8, h + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 1)
    # gradient profile along s (rows t in [-2, 2]), with its main peaks labeled
    band = cv2.remap(cv2.GaussianBlur(img, (0, 0), 0.7), X[(np.abs(t) <= 2)], Y[(np.abs(t) <= 2)],
                     cv2.INTER_LINEAR).astype(float).mean(axis=0)
    g = np.linalg.norm(np.gradient(band, axis=0), axis=1) * F
    H = 70
    pr = np.full((H + 18, im.shape[1], 3), 255, np.uint8)
    gy = (H - g / max(g.max(), 1e-6) * (H - 4)).astype(int)
    for x in range(1, len(gy)):
        cv2.line(pr, (x - 1, gy[x - 1]), (x, gy[x]), (200, 0, 0), 1)
    pk = [i for i in range(1, len(g) - 1) if g[i] >= g[i - 1] and g[i] > g[i + 1]]
    pk = sorted(pk, key=lambda i: -g[i])[:6]
    for i in pk:
        cv2.circle(pr, (i, gy[i]), 3, (0, 0, 255), -1)
        cv2.putText(pr, f'{s[i]:.1f}', (i - 12, H + 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 200), 1)
    return np.vstack([im, pr])


def geom_a(spec):
    p = np.array(spec['level'], float)
    ax = np.array(spec['axisA'][1], float) - np.array(spec['axisA'][0], float)
    u = np.array([-ax[1], ax[0]]) / np.linalg.norm(ax)
    if u[0] < 0:
        u = -u
    return p, u


def geom_b(cs, spec, ma):
    o, w = epiline(cs, ma, spec['A'])
    if w[0] < 0:
        w = -w
    q = np.array(spec['guessB'], float)
    return o + ((q - o) @ w) * w, w


def sheet(items, out):
    W = max(i.shape[1] for _, i in items)
    rows = []
    for name, im in items:
        im = cv2.copyMakeBorder(im, 20, 4, 0, W - im.shape[1], cv2.BORDER_CONSTANT, value=(255, 255, 255))
        cv2.putText(im, name, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)
        rows.append(im)
    cv2.imwrite(out, np.vstack(rows))


if __name__ == '__main__':
    person, specf, stage, out = sys.argv[1:5]
    cs = corrected(1)
    imgs = [cv2.imread(f'{person}_Cam{i}.png') for i in (0, 1)]
    specs = json.load(open(specf))
    items, res = [], {}
    for name, sp in specs.items():
        pa, ua = geom_a(sp)
        if stage == 'A':
            items.append((f"{name} Cam{sp['A']} (A)", strip(imgs[sp['A']], pa, ua, sp['L'])))
            continue
        a1, a2 = sp['edgesA']
        ma = pa + (a1 + a2) / 2 * ua
        pb, ub = geom_b(cs, sp, ma)
        if stage == 'B':
            items.append((f"{name} Cam{1 - sp['A']} (B, epipolar)", strip(imgs[1 - sp['A']], pb, ub, sp['L'])))
            continue
        b1, b2 = sp['edgesB']
        mb = pb + (b1 + b2) / 2 * ub
        P = (ma, mb) if sp['A'] == 0 else (mb, ma)
        X, gap = triangulate(cs, *P)
        res[name] = dict(X=X.tolist(), gap=gap, mA=ma.tolist(), mB=mb.tolist(),
                         widthA=a2 - a1, widthB=b2 - b1)
        print(f'{name:9s} X {np.round(X * 1000)} gap {gap:.1f} mm, widths A {a2-a1:.0f} B {b2-b1:.0f} px')
    if items:
        sheet(items, out)
    else:
        json.dump(res, open(out, 'w'), indent=1)

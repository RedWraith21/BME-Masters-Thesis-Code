"""Joint centers from limb silhouettes in two views.

View A: scan across the limb, perpendicular to the limb axis, through a level point (usually a
lateral joint marker); the midpoint of the two edges is the limb center in A. View B: scan along
the epipolar line of that midpoint, around a rough interior point; the midpoint of the two edges
is the limb center in B. The two centers are triangulated with the corrected cameras.
"""
import json
import sys

import cv2
import numpy as np

sys.path.insert(0, '.')
from tri import triangulate  # noqa: E402
from fixcal import corrected  # noqa: E402


def _sample(img, p, u, s):
    pts = (p[None, :] + s[:, None] * u[None, :]).astype(np.float32)
    return cv2.remap(img, pts[:, 0:1], pts[:, 1:2], cv2.INTER_LINEAR).reshape(len(s), -1)


def edges(img, p, u, inner, outer):
    """Strongest color edge on each side of p along unit direction u, searched between |s| in
    [inner, outer] px. Returns the two edge points and their s values."""
    s = np.arange(-outer, outer + 0.25, 0.25)
    v = _sample(img, p, u, s).astype(float)
    g = np.linalg.norm(np.gradient(v, axis=0), axis=1)
    out = []
    for sign in (-1, 1):
        m = (sign * s >= inner) & (sign * s <= outer)
        i = np.flatnonzero(m)[np.argmax(g[m])]
        out.append(s[i])
    return p + out[0] * u, p + out[1] * u, out


def epiline(cs, pa, ia):
    """Unit direction and a point of the epipolar line in camera 1-ia for image point pa."""
    from tri import _ray
    c, d = _ray(cs[ia], pa)
    cb = cs[1 - ia]
    pts = np.array([c + 1500 * d, c + 6000 * d])
    rvec, _ = cv2.Rodrigues(cb['rotation'])
    e, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec, cb['translation'], cb['intrinsicMat'],
                             cb['distortion'])
    e = e.reshape(-1, 2)
    u = (e[1] - e[0]) / np.linalg.norm(e[1] - e[0])
    return e[0], u


def joint(cs, imgs, spec):
    ia = spec['A']
    img_a, img_b = imgs[ia], imgs[1 - ia]
    p = np.array(spec['level'], float)
    ax = np.array(spec['axisA'][1], float) - np.array(spec['axisA'][0], float)
    u = np.array([-ax[1], ax[0]]) / np.linalg.norm(ax)
    if 'shiftA' in spec:      # level point is a lateral marker: start the scan from inside the limb
        p = p + spec['shiftA'] * u
    e1, e2, _ = edges(img_a, p, u, spec.get('innerA', 3), spec['outerA'])
    ma = (e1 + e2) / 2
    o, w = epiline(cs, ma, ia)
    q = np.array(spec['guessB'], float)
    q = o + ((q - o) @ w) * w           # nearest point of the epipolar line to the guess
    f1, f2, _ = edges(img_b, q, w, spec.get('innerB', 3), spec['outerB'])
    mb = (f1 + f2) / 2
    pa, pb = (ma, mb) if ia == 0 else (mb, ma)
    X, gap = triangulate(cs, pa, pb)
    return dict(A=ia, eA=[e1.tolist(), e2.tolist()], mA=ma.tolist(), eB=[f1.tolist(), f2.tolist()],
                mB=mb.tolist(), X=X.tolist(), gap=gap,
                widthA=float(np.linalg.norm(e1 - e2)), widthB=float(np.linalg.norm(f1 - f2)))


def draw(imgs, res, out, pad=40, f=4):
    tiles = []
    for name, r in res.items():
        for v in (0, 1):
            ia = r['A']
            e = r['eA'] if v == ia else r['eB']
            m = r['mA'] if v == ia else r['mB']
            c = np.array(m)
            x0, y0 = int(c[0]) - pad, int(c[1]) - pad
            t = imgs[v][max(y0, 0):y0 + 2 * pad, max(x0, 0):x0 + 2 * pad].copy()
            t = cv2.resize(t, None, fx=f, fy=f, interpolation=cv2.INTER_CUBIC)
            P = lambda q: (int((q[0] - x0) * f), int((q[1] - y0) * f))
            cv2.line(t, P(e[0]), P(e[1]), (0, 255, 255), 1)
            for q in e:
                cv2.circle(t, P(q), 5, (0, 0, 255), 2)
            cv2.drawMarker(t, P(m), (0, 255, 0), cv2.MARKER_CROSS, 14, 2)
            cv2.putText(t, f'{name} Cam{v}', (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            tiles.append(cv2.copyMakeBorder(t, 2, 2, 2, 2, cv2.BORDER_CONSTANT, value=(255, 255, 255)))
    rows = [np.hstack(tiles[i:i + 4]) if len(tiles[i:i + 4]) == 4 else
            np.hstack(tiles[i:i + 4] + [np.full_like(tiles[0], 255)] * (4 - len(tiles[i:i + 4])))
            for i in range(0, len(tiles), 4)]
    cv2.imwrite(out, np.vstack(rows))


if __name__ == '__main__':
    person, specf, outj, outp = sys.argv[1:5]
    cs = corrected(1)
    imgs = [cv2.GaussianBlur(cv2.imread(f'{person}_Cam{i}.png'), (0, 0), 0.8) for i in (0, 1)]
    specs = json.load(open(specf))
    res = {n: joint(cs, imgs, s) for n, s in specs.items()}
    for n, r in res.items():
        print(f"{n:8s} X(mm) {np.round(np.array(r['X'])*1000)}  gap {r['gap']:.1f}  "
              f"widthA {r['widthA']:.1f}px widthB {r['widthB']:.1f}px")
    json.dump(res, open(outj, 'w'), indent=1)
    draw([cv2.imread(f'{person}_Cam{i}.png') for i in (0, 1)], res, outp)

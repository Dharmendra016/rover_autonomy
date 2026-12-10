#!/usr/bin/env python3
"""Focal length + radial distortion from general motion (Mendonca-Cipolla self-calibration).
For the right K, E = K^T F K has two equal singular values. F per frame pair from tracked
features (RANSAC); search f (and division-model lam) minimising sum (s1-s2)/(s1+s2)."""
import sys
import cv2
import numpy as np


def undist(p, lam, c):
    d = p - c
    return c + d / (1 + lam * (d ** 2).sum(-1, keepdims=True))


frames = []
for path in sys.argv[1:]:
    frames += list(np.load(path)['frames'])
h, w = frames[0].shape
c = np.array([w / 2, h / 2])
pairs = []
for i in range(0, len(frames) - 8, 2):
    g0, g1 = frames[i], frames[i + 8]
    p0 = cv2.goodFeaturesToTrack(g0, 400, 0.01, 7)
    if p0 is None or len(p0) < 60:
        continue
    p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
    q0, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(21, 21), maxLevel=3)
    ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - q0).reshape(-1, 2), axis=1) < 0.5)
    A, B = p0.reshape(-1, 2)[ok], p1.reshape(-1, 2)[ok]
    if len(A) < 60 or np.median(np.linalg.norm(B - A, axis=1)) < 8:
        continue
    pairs.append((A, B))
print(len(pairs), 'pairs with motion')


def cost(f, lam):
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]])
    vals = []
    for A, B in pairs:
        a, b = undist(A, lam, c), undist(B, lam, c)
        F, m = cv2.findFundamentalMat(a, b, cv2.FM_RANSAC, 0.8, 0.999, 2000)
        if F is None or F.shape != (3, 3) or m.sum() < 40:
            continue
        s = np.linalg.svd(K.T @ F @ K, compute_uv=False)
        vals.append((s[0] - s[1]) / (s[0] + s[1]))
    return float(np.median(vals)), len(vals)


rng = np.random.default_rng(0)
best = None
for lam in (-1e-6, -1.5e-6, -2e-6, -2.5e-6, -3e-6, -4e-6):
    row = []
    for f in range(250, 701, 50):
        cv2.setRNGSeed(1)
        v, n = cost(f, lam)
        row.append(v)
        if best is None or v < best[0]:
            best = (v, f, lam)
    print(f'lam {lam:+.1e}: ' + ' '.join(f'{v:.3f}' for v in row))
print('f grid 200..800 step 50; best', best)
v, f0, lam0 = best
fine = [(cost(f, lam0)[0], f) for f in range(f0 - 45, f0 + 46, 15)]
print('fine', fine)
f = min(fine)[1]
print(f'f = {f} px  HFOV {np.degrees(2*np.arctan(w/2/f)):.0f} deg  lam {lam0}')

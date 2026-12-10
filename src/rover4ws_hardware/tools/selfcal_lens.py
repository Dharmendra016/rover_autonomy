#!/usr/bin/env python3
"""Estimate the camera's lens model from ordinary footage - no checkerboard.

1. Distortion (division model, pixel units, centre = image centre):
       x_u = c + (x_d - c) / (1 + lam * r_d^2)
   chosen so straight edges in the scene (doors, cabinets, walls, kerbs) come out straightest:
   for each lam, edge pixels are undistorted and the long LSD segments are scored.
2. Focal length: frame pairs from a rotating camera are related by H = K R K^-1. With the
   undistorted feature tracks, f is the value for which a pure rotation explains the matches best.

    python3 selfcal_lens.py recordings/selfcal-spin-*.npz recordings/selfcal-latency-*.npz
writes camera_lens.yaml (camera_calibration format, with an equivalent OpenCV fisheye-free model:
the node undistorts with cv2.remap from the division model directly).
"""
import sys

import cv2
import numpy as np


def undistort_pts(p, lam, c):
    d = p - c
    r2 = (d ** 2).sum(-1, keepdims=True)
    return c + d / (1 + lam * r2)


def undistort_map(w, h, lam, f_out=None, f_in=None):
    """remap tables: output (undistorted pinhole, focal f_out) -> distorted input pixel."""
    c = np.array([w / 2, h / 2])
    xs, ys = np.meshgrid(np.arange(w), np.arange(h))
    u = np.stack([xs, ys], -1).astype(np.float64) - c
    if f_out is not None:
        u = u * (f_in / f_out)
    ru = np.sqrt((u ** 2).sum(-1))
    # invert r_u = r_d / (1 + lam r_d^2)  ->  lam r_u r_d^2 - r_d + r_u = 0
    with np.errstate(invalid='ignore', divide='ignore'):
        rd = np.where(np.abs(lam * ru) > 1e-12,
                      (1 - np.sqrt(np.maximum(1 - 4 * lam * ru * ru, 0))) / (2 * lam * ru + 1e-30), ru)
    s = np.where(ru > 1e-9, rd / np.maximum(ru, 1e-9), 1.0)
    m = (u * s[..., None] + c).astype(np.float32)
    return m[..., 0], m[..., 1]


def straightness(frames, lam):
    lsd = cv2.createLineSegmentDetector()
    h, w = frames[0].shape
    mx, my = undistort_map(w, h, lam)
    score = 0.0
    for f in frames:
        u = cv2.remap(f, mx, my, cv2.INTER_LINEAR)
        lines = lsd.detect(u)[0]
        if lines is None:
            continue
        L = np.hypot(lines[:, 0, 2] - lines[:, 0, 0], lines[:, 0, 3] - lines[:, 0, 1])
        score += (L[L > 40] ** 2).sum()
    return score


def rot_residual(params, a, b, c, npairs):
    f = params[0]
    K = np.array([[f, 0, c[0]], [0, f, c[1]], [0, 0, 1]])
    Ki = np.linalg.inv(K)
    res = []
    for i in range(npairs):
        R, _ = cv2.Rodrigues(params[1 + 3 * i: 4 + 3 * i])
        H = K @ R @ Ki
        pa = np.c_[a[i], np.ones(len(a[i]))] @ H.T
        res.append((pa[:, :2] / pa[:, 2:3] - b[i]).ravel())
    return np.concatenate(res)


def main(paths):
    frames = []
    for p in paths:
        frames += list(np.load(p)['frames'])
    h, w = frames[0].shape
    c = np.array([w / 2, h / 2])
    sample = frames[::max(1, len(frames) // 24)]
    lams = np.linspace(-2.5e-6, 0.5e-6, 16)
    scores = [straightness(sample, l) for l in lams]
    lam = lams[int(np.argmax(scores))]
    fine = np.linspace(lam - 1e-7, lam + 1e-7, 11)
    lam = fine[int(np.argmax([straightness(sample, l) for l in fine]))]
    print(f'distortion lam = {lam:.3e}  (edge of image moves {(1/(1+lam*(w/2)**2)-1)*100:+.0f}% radially)')

    # focal length from rotation-only homographies between frames ~6 apart
    a_all, b_all = [], []
    for i in range(0, len(frames) - 6, 3):
        g0, g1 = frames[i], frames[i + 6]
        p0 = cv2.goodFeaturesToTrack(g0[: int(h * 0.6)], 300, 0.01, 8)
        if p0 is None or len(p0) < 40:
            continue
        p1, st, _ = cv2.calcOpticalFlowPyrLK(g0, g1, p0, None, winSize=(21, 21), maxLevel=3)
        q0, st2, _ = cv2.calcOpticalFlowPyrLK(g1, g0, p1, None, winSize=(21, 21), maxLevel=3)
        ok = (st.ravel() == 1) & (st2.ravel() == 1) & (np.linalg.norm((p0 - q0).reshape(-1, 2), axis=1) < 0.7)
        A = undistort_pts(p0.reshape(-1, 2)[ok], lam, c)
        B = undistort_pts(p1.reshape(-1, 2)[ok], lam, c)
        if len(A) < 40 or np.median(np.abs(B[:, 0] - A[:, 0])) < 15:
            continue                                   # need real rotation to see f
        Hm, inl = cv2.findHomography(A, B, cv2.RANSAC, 1.5)
        if Hm is None or inl.sum() < 30:
            continue
        a_all.append(A[inl.ravel() == 1]); b_all.append(B[inl.ravel() == 1])
    print(f'{len(a_all)} rotating frame pairs')

    def cost(f):
        tot = []
        for A, B in zip(a_all, b_all):
            ba = np.c_[(A - c) / f, np.ones(len(A))]
            bb = np.c_[(B - c) / f, np.ones(len(B))]
            ba /= np.linalg.norm(ba, axis=1, keepdims=True)
            bb /= np.linalg.norm(bb, axis=1, keepdims=True)
            U, _, Vt = np.linalg.svd(bb.T @ ba)
            D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
            R = U @ D @ Vt                                   # best rotation a -> b
            pa = (R @ ba.T).T
            pa = pa[:, :2] / pa[:, 2:3] * f + c
            tot.append(np.abs(pa - B).ravel())
        e = np.concatenate(tot)
        return float(np.mean(np.minimum(e, 3.0)))            # truncated: parallax outliers
    fs = np.arange(150, 801, 10)
    cs = [cost(f) for f in fs]
    f0 = fs[int(np.argmin(cs))]
    fs2 = np.arange(f0 - 10, f0 + 10.1, 1)
    cs2 = [cost(f) for f in fs2]
    f = float(fs2[int(np.argmin(cs2))])
    for ff, cc in list(zip(fs, cs))[::5]:
        print(f'  f={ff:4.0f} cost {cc:.3f}')
    print(f'focal length (undistorted) f = {f:.1f} px -> HFOV {np.degrees(2*np.arctan(w/2/f)):.0f} deg, '
          f'VFOV {np.degrees(2*np.arctan(h/2/f)):.0f} deg; cost {min(cs2):.3f} px')
    np.save('lens_result.npy', np.array([lam, f, w, h]))


if __name__ == '__main__':
    main(sys.argv[1:])

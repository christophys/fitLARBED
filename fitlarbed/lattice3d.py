# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Three-dimensional reciprocal lattice from LARBED data.

With descan the spot of a reflection stays at its transverse vector g_t for all beam tilts tau; it lights up where the
Ewald sphere passes through it.  Every peak found in a pattern therefore gives a point in three dimensions,

    g_t = A (pixel - beam),      g_z = sqrt(K^2 - |K_t + g_t|^2) - sqrt(K^2 - K_t^2),     K_t = K sin(tau)

(g_z = -g_t.tau - lambda g_t^2 / 2 for small tilts).  1. :func:`find_peaks`, 2. :func:`tilt_map`: rotation and hand of
the tilts against the detector -- for the right one the peaks of a reflection share one g_z; no crystal needed,
3. :func:`orient`: orientation of the known cell, camera length, distortion and tilt map by least squares.
"""
from __future__ import annotations

import itertools
from dataclasses import dataclass, field

import numpy as np

from . import crystal as cr


def find_peaks(data, centres=None, snr=5.0, progress=None):
    """Peaks of all patterns: array (frame, row, column, intensity, signal/noise); positions relative to the mean beam
    position if `centres` (beam position per frame) is given."""
    from scipy.ndimage import gaussian_filter, maximum_filter, median_filter
    out = []
    o = np.arange(-3, 4)
    for idx, b in data.blocks():
        for i, f in zip(idx, b):
            f = np.where(f > 6e4, 0, f)                       # negative counts of 16 bit data
            s = gaussian_filter(f, 1.2)
            m2 = np.repeat(np.repeat(median_filter(f[::2, ::2], 5), 2, 0), 2, 1)[:f.shape[0], :f.shape[1]]
            bg = gaussian_filter(m2, 9, truncate=3)
            a = s - bg
            n = 1.4826 * np.median(np.abs(a - np.median(a))) + 1e-9
            n = n * np.sqrt(np.maximum(bg / max(np.median(bg), 1), 1))
            m = (a == maximum_filter(a, 7)) & (a > snr * n)
            m[:6] = m[-6:] = m[:, :6] = m[:, -6:] = False
            for y, x in np.argwhere(m):
                w = np.clip(a[y - 3:y + 4, x - 3:x + 4], 0, None)
                S = w.sum()
                out.append((i, y + w.sum(1) @ o / S, x + w.sum(0) @ o / S, S, a[y, x] / n[y, x]))
        if progress:
            progress((idx[-1] + 1) / len(data), "peaks")
    P = np.array(out)
    if centres is not None:
        P[:, 1:3] += (centres.mean(0) - centres)[P[:, 0].astype(int)]
    return P


def lift(g, tau, K):
    """3D vectors of peaks with transverse vectors g (n, 2) in patterns with beam tilts tau (n, 2; rad)."""
    kt = np.tan(tau)
    kt = K * kt / np.sqrt(1 + (kt ** 2).sum(1, keepdims=True))
    return np.c_[g, np.sqrt(K * K - ((kt + g) ** 2).sum(1)) - np.sqrt(K * K - (kt ** 2).sum(1))]


def tilt_map(P, tilts, centre, scale, n=8000, width=0.002, step=2.0, r_min=12):
    """Rotation (degrees, modulo 180) and hand of the tilt axes against (row, column), from the peaks alone.

    Score: share of pairs of peaks at the same place in different patterns that have the same g_z (within `width`,
    1/Angstrom).  Returns (angle, hand, score, score of a random angle)."""
    from scipy.spatial import cKDTree
    Q = P[np.hypot(*(P[:, 1:3] - centre).T) > r_min]
    Q = Q[np.argsort(-Q[:, 3])][:n]
    pr = cKDTree(Q[:, 1:3]).query_pairs(1.3, output_type="ndarray")
    i = Q[:, 0].astype(int)
    g = (Q[pr[:, 0], 1:3] - centre) * scale
    dt = (tilts[i[pr[:, 0]]] - tilts[i[pr[:, 1]]]) * 1e-3
    far = np.hypot(*dt.T) * np.hypot(*g.T) > 4 * width
    g, dt = g[far], dt[far]
    res = []
    for hand in (1, -1):
        for a in np.arange(0, 180, step):
            R = rotation2(a, hand)
            res.append((float(np.exp(-((dt @ R.T) * g).sum(1) ** 2 / (2 * width ** 2)).mean()), a, hand))
    s, a, hand = max(res)
    return a, hand, s, float(np.median([r[0] for r in res]))


def rotation2(angle, hand=1):
    c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    return np.array([[c, -s], [s, c]]) @ np.diag([1, hand])


@dataclass
class Orientation:
    """Result of :func:`orient`.  The frame of the 3D vectors is (row, column, -beam direction by right hand)."""
    UB: np.ndarray                  # g = UB hkl, 1/Angstrom
    centre: np.ndarray              # direct beam (row, column)
    A: np.ndarray                   # g_t = A d, d: distortion-corrected pixel offsets
    cubic: np.ndarray               # radial, spiral, two anisotropic third-order terms at `r_ref` pixels
    M: np.ndarray                   # tau (row, column) = M tilt
    r_ref: float = 250.0
    indexed: float = 0.0            # share of the peaks that lie on the lattice
    chance: float = 0.0             # the same for random peaks
    rms: np.ndarray = None          # deviation (row, column, z), 1/Angstrom
    n: int = 0
    info: dict = field(default_factory=dict)

    def undistort(self, d):
        return _cubic(d, self.cubic, self.r_ref)

    def offsets(self, gt):
        """Pixel offsets (row, column) of transverse vectors gt."""
        d0 = np.asarray(gt) @ np.linalg.inv(self.A).T
        d = d0.copy()
        for _ in range(12):
            d = d + d0 - _cubic(d, self.cubic, self.r_ref)
        return d

    def points(self, P, tilts, energy_eV):
        d = self.undistort(P[:, 1:3] - self.centre)
        return lift(d @ self.A.T, tilts[P[:, 0].astype(int)] * 1e-3 @ self.M.T, 1 / cr.wavelength(energy_eV))


def _cubic(d, c, r):
    q = (d ** 2).sum(1, keepdims=True) / r ** 2
    s = np.c_[d[:, 0], -d[:, 1]]
    return d * (1 + c[0] * q) + c[1] * q * d[:, ::-1] * [1, -1] + c[2] * q * s + c[3] * q * d[:, ::-1]


def _unpack(p, scale, base, c0):
    A = scale * np.array([[1 + p[2] + p[3], p[4]], [p[4], 1 + p[2] - p[3]]])
    return c0 + p[:2], A, p[5:9], base + p[9:13].reshape(2, 2)


# prior widths: beam (px), camera length, ellipticity (2), third order (4), tilt map (4)
PRIOR = np.r_[2, 2, .1, .02, .02, .03, .03, .015, .015, [.05] * 4]


def orient(P, tilts, energy_eV, crystal, centre, scale, base, starts, n=20000, shells=(.3, .45, .6, .8, 1.0),
           sigma=(.004, .004, .0025), tol=3.0, scales=(0.0,), prior=PRIOR, r_min=12, allowed=None):
    """Orientation of `crystal` (only its cell is used) that explains most peaks.

    base: 2 x 2 tilt map from :func:`tilt_map`; both signs are tried.  starts: rotation matrices (crystal Cartesian
    axes -> frame) or tuples (matrix, camera length - 1, sign).  The fit starts with the peaks of the smallest |g| and proceeds through the shells."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Ro
    K, B = 1 / cr.wavelength(energy_eV), crystal.rec
    r = np.hypot(*(P[:, 1:3] - centre).T)
    Q = P[r > r_min]
    Q = Q[np.argsort(-Q[:, 3])][:n]
    D, T = Q[:, 1:3], tilts[Q[:, 0].astype(int)] * 1e-3
    w = 1 / np.asarray(sigma)
    rr = r[r > r_min].max()

    def xyz(p, b, D, T):
        c, A, cu, M = _unpack(p, scale, b, centre)
        return lift(_cubic(D - c, cu, rr) @ A.T, T @ M.T, K)

    def stage(R, p, b, lim, loops=3):
        for _ in range(loops):
            x = xyz(p, b, D, T)
            UB = R.as_matrix() @ B
            H = np.round(x @ np.linalg.inv(UB).T)
            e = x - H @ UB.T
            near = np.hypot(*x[:, :2].T) < lim
            ok = near & (np.abs(e * w).max(1) < tol) & (H != 0).any(1)
            if allowed is not None:
                ok &= allowed(H)
            if ok.sum() < 50:
                return R, p, 0.0, None
            Do, To, Ho = D[ok], T[ok], H[ok]

            def f(q):
                U = (Ro.from_rotvec(q[:3]) * R).as_matrix() @ B
                return np.r_[((xyz(q[3:], b, Do, To) - Ho @ U.T) * w).ravel(),
                             q[3:] / prior * np.sqrt(ok.sum()) / 5]
            s = least_squares(f, np.r_[0, 0, 0, p], loss="soft_l1", max_nfev=10,
                              x_scale=np.r_[[.01] * 3, 1, 1, [.01] * 7, [.01] * 4])
            R, p = Ro.from_rotvec(s.x[:3]) * R, s.x[3:]
        return R, p, ok.sum() / near.sum(), (H, ok, e, near)
    cand = []
    todo = [(st[0], (st[1],), (st[2],)) if isinstance(st, tuple) else (st, scales, (1, -1)) for st in starts]
    for R0, sc, signs in todo:
        for s, sg in itertools.product(sc, signs):
            p = np.zeros(13)
            p[2] = s
            R, p, q, det = stage(Ro.from_matrix(R0), p, sg * base, shells[0])
            if det is not None:
                cand.append((q, R, p, sg * base))
    if not cand:
        raise ValueError("no orientation explains the peaks: check cell, camera length and voltage")
    cand.sort(key=lambda t: -t[0])
    best, ranking = None, []
    for q, R, p, b in cand[:max(6, len(starts))] if len(cand) < 60 else cand[:12]:
        for lim in shells[1:]:
            R, p, q, det = stage(R, p, b, lim, 2)
            if det is None:
                break
        if det is None:
            continue
        H, ok, e, near = det
        # capped chi^2 per peak + departure of tilt map and image from pure rotation and scale
        cost = np.minimum(((e[near] * w) ** 2).sum(1), tol ** 2).mean() + 5 * _distortion(_unpack(p, scale, b, centre))
        ranking.append((round(float(cost), 3), round(float(q), 3), R.as_matrix(), p))
        if best is None or cost < best[0]:
            best = (cost, q, R, p, b, det)
    _, q, R, p, b, (H, ok, e, near) = best
    c, A, cu, M = _unpack(p, scale, b, centre)
    vol = np.prod(2 * tol / w) * crystal.volume
    return Orientation(R.as_matrix() @ B, c, A, cu, M, rr, float(q), float(min(vol, 1)), e[ok].std(0), int(ok.sum()),
                       dict(p=p.tolist(), hkl=H[ok].astype(int), peaks=Q[ok], residuals=e[ok], R=R.as_matrix(),
                            camera=float(1 + p[2]), candidates=[round(t[0], 3) for t in cand[:8]],
                            ranking=sorted(ranking, key=lambda t: t[0])))


def _distortion(u):
    """Anisotropy of the image and of the tilt map: 1 - ratio of their singular values."""
    return sum(1 - np.divide(*np.linalg.svd(X)[1][::-1]) for X in (u[1], u[3]))


def offset_starts(R, crystal, axis=2, n=2):
    """Start orientations in which the reciprocal axis `axis` is shifted by up to n steps of the other two.

    A lattice with a small spacing in the layers and a large one between them can be indexed with a wrong offset of the
    layers, at the cost of a sheared image and tilt map: :func:`orient` has to compare the alternatives."""
    from scipy.spatial.transform import Rotation as Ro
    U = np.asarray(R) @ crystal.rec
    i, j = [k for k in range(3) if k != axis]
    out = []
    for a, b in itertools.product(range(-n, n + 1), repeat=2):
        u, v = U[:, axis], U[:, axis] + a * U[:, i] + b * U[:, j]
        x = np.cross(u, v) / np.linalg.norm(u) / np.linalg.norm(v)
        s = np.linalg.norm(x)
        out.append((Ro.from_rotvec(x / s * np.arcsin(min(s, 1))).as_matrix() if s > 1e-9 else np.eye(3)) @ R)
    return out


def rotations(step=6.0):
    """Rotation matrices covering all orientations with about `step` degrees spacing."""
    from scipy.spatial.transform import Rotation as Ro
    n = int(round(8 * np.pi ** 2 / np.radians(step) ** 3))
    i = np.arange(n) + .5                                      # super-Fibonacci spiral (Alexa 2022)
    s, r, R = i / n, np.sqrt(i / n), np.sqrt(1 - i / n)
    a, b = 2 * np.pi * i / np.sqrt(2), 2 * np.pi * i / 1.533751168755204288118041
    return Ro.from_quat(np.c_[r * np.sin(a), r * np.cos(a), R * np.sin(b), R * np.cos(b)]).as_matrix()


def basis_vectors(X, weight, r_max=.45, width=.004, n_points=400, n_out=12):
    """Most frequent difference vectors of the point cloud X (n, 3): (count, vector) -- the lattice without any
    knowledge of the crystal."""
    from scipy.spatial import cKDTree
    tr = cKDTree(X)
    nb = tr.query_ball_point(X, width)
    q = np.array([weight[b].sum() for b in nb])
    used, C = np.zeros(len(X), bool), []
    for i in np.argsort(-q):
        if not used[i] and len(nb[i]) >= 3:
            b = np.array(nb[i])
            C.append((X[b] * weight[b, None]).sum(0) / weight[b].sum())
            used[tr.query_ball_point(X[i], 2 * width)] = True
    C = np.array(C)
    A = np.r_[C[:n_points], np.zeros((1, 3))]
    D = (A[:, None] - A[None]).reshape(-1, 3)
    D = D[(np.linalg.norm(D, axis=1) < r_max)]
    t2 = cKDTree(D)
    c = np.array([len(b) for b in t2.query_ball_point(D, width)])
    used, out = np.linalg.norm(D, axis=1) < 2 * width, []
    for i in np.argsort(-c):
        if used[i]:
            continue
        for s in (1, -1):
            used[t2.query_ball_point(s * D[i], 2 * width)] = True
        out.append((int(c[i]), D[i]))
        if len(out) >= n_out:
            break
    return out, C


def symmetry_agreement(hkl, I, ops=(), friedel=False):
    """R factor of symmetry-related values: (sum |a - b| / sum (a + b), number of pairs); ops: functions hkl -> hkl.
    Pairs h, -h are skipped unless friedel=True, because they agree for any crystal."""
    V = {tuple(h): v for h, v in zip(np.asarray(hkl).tolist(), I)}
    n = s = 0.0
    k = 0
    for h in V:
        for o in ops:
            q = tuple(o(h))
            if q in V and q != h and (friedel or q != (-h[0], -h[1], -h[2])):
                n, s, k = n + abs(V[h] - V[q]), s + V[h] + V[q], k + 1
    return (n / s if s else np.nan), k

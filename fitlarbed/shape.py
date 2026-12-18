# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Size and shape of small crystals from the shape of their Bragg spots.

A spot is the squared Fourier transform |S(q)|^2 of the illuminated crystal, seen through the instrument (beam
convergence, camera).  Flat faces parallel to the beam give streaks along their normals.  For a box of width L along x

    sum over q_y of |S|^2  =  sin^2(pi L q_x) / (pi q_x)^2 ,  with the mean tail 1 / (2 pi^2 q_x^2)   (total area L)

so that beyond the core the *fraction* of the spot's intensity per unit of q_x is 1 / (2 pi^2 L q_x^2): the height of the
streak gives L although its width cannot be resolved, and independent of the instrument's width.  For many particles L is
the mean of area-weighted widths, 1 / <1 / L>.  The streak of finite length ends where the sides are not flat or parallel
(roughness d suppresses it beyond q of about 1 / (4 d))."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def deep_profile(data, centres, offsets, half, n_best=400, exclude=0, saturation=5e4, frames=None, progress=None):
    """Mean spot (2 half + 1 square, normalised to its core) of strong, unsaturated reflections, far into the tails.

    Robust: median over the spots of the normalised pixels, so that neighbours and detector defects drop out.
    Returns (profile with sum-of-core 1, scatter of the mean, number of spots, share of the pixels used)."""
    from scipy.ndimage import shift
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    rr = np.hypot(yy, xx)
    core = rr < 7
    frames = np.arange(len(data)) if frames is None else frames
    cand = []
    for n, i in enumerate(frames):
        f = data[int(i)]
        for j, o in enumerate(offsets):
            q = np.round(centres[i] + o).astype(int)
            if j == exclude or (q < half + 1).any() or (q > np.array(f.shape) - half - 2).any():
                continue
            w = f[q[0] - 6:q[0] + 7, q[1] - 6:q[1] + 7]
            if w.max() > saturation:
                continue
            s = (w - np.median(f[q[0] - 14:q[0] + 15, q[1] - 14:q[1] + 15])).sum()
            if len(cand) < n_best or s > cand[-1][0]:
                w = f[q[0] - half:q[0] + half + 1, q[1] - half:q[1] + half + 1].astype(np.float32)
                others = centres[i] + offsets - (q + 0.0)
                cand.append((float(s), w.copy(), others[(np.abs(others) < half + 12).all(1)]))
                cand.sort(key=lambda t: -t[0])
                del cand[n_best:]
        if progress:
            progress((n + 1) / len(frames), "spot shape")
    if len(cand) < 10:
        raise ValueError("too few strong spots for the particle shape")
    S, W = [], []
    for s, w, oth in cand:
        bad = np.zeros(w.shape, bool)
        for o in oth:                                                # apertures of the neighbours
            if np.hypot(*o) > 4:
                bad |= np.hypot(yy - o[0], xx - o[1]) < 11
        m = np.clip(w - np.median(w[rr < 14]), 0, None) * (rr < 5)
        c = np.array([(m * yy).sum(), (m * xx).sum()]) / m.sum()
        v = shift(w, -c, order=1, mode="nearest")
        S.append(np.where(bad, np.nan, v))
        W.append(v[core].sum())
    S, W = np.array(S), np.array(W)
    return S / W[:, None, None], W, yy, xx


@dataclass
class ShapeResult:
    sides: dict = field(default_factory=dict)      # (name, +1 / -1) -> (strength a of the streak a / q^2, error)
    width: dict = field(default_factory=dict)      # name -> (mean width in Angstrom, lower, upper)
    angles: np.ndarray = None                      # degrees, atan2(row, column)
    azimuth: np.ndarray = None                     # q^2 x intensity fraction per 1/Angstrom^2 in the ring
    profile: np.ndarray = None
    q_range: tuple = ()
    skipped: list = field(default_factory=list)
    notes: list = field(default_factory=list)


def streak_widths(spots, yy, xx, scale, directions, q_range=(0.06, 0.145), stripe=4, side=(7, 11), tails=(), n_boot=40):
    """Mean particle width along the normals of the faces.

    spots: from :func:`deep_profile`; directions: name -> pixel vector (row, column) of the face normal.  For both sides
    of each normal, the intensity within +- stripe pixels of the streak minus that beside it is fitted by a / q^2 in the
    ring q_range, and L = 1 / (2 pi^2 a).  Sides within 25 degrees of a one-sided streak of the detector (`tails`) are
    skipped.  The range given with the width covers the two halves of the ring, both sides and the bootstrap error."""
    P = np.nanmedian(spots, 0)
    rr = np.hypot(yy, xx)
    far = rr > 0.9 * yy.max()
    core = np.nansum((P - np.nanmedian(P[far])) * (rr < 0.35 * yy.max()))
    k = rr * scale
    mid = np.sqrt(q_range[0] * q_range[1])
    r = ShapeResult(profile=P, q_range=tuple(q_range))

    def strength(P, v, lo, hi):
        al, ac = yy * v[0] + xx * v[1], np.abs(xx * v[0] - yy * v[1])
        num = den = 0.0
        for n in range(int(np.ceil(lo / scale)), int(hi / scale) + 1):
            m = np.abs(al - n) <= .5
            i, o = m & (ac <= stripe), m & (ac >= side[0]) & (ac <= side[1])
            y = (np.nanmean(P[i]) - np.nanmean(P[o])) * (2 * stripe + 1) / scale       # fraction per 1/Angstrom
            q = n * scale
            if np.isfinite(y):
                num, den = num + y * q ** 2, den + 1                                  # weights: constant in q^2 y
        return num / max(den, 1) / core
    rng = np.random.default_rng(0)
    boots = [np.nanmedian(spots[rng.integers(0, len(spots), min(len(spots), 150))], 0) for _ in range(n_boot)]
    for name, u in directions.items():
        u = np.asarray(u, float) / np.hypot(*u)
        A = []
        for sg in (1, -1):
            v = sg * u
            if any(v @ np.asarray(t, float) / np.hypot(*t) > np.cos(np.radians(25)) for t in tails):
                r.skipped.append((name, sg))
                continue
            a = strength(P, v, *q_range)
            e = np.std([strength(b, v, *q_range) for b in boots]) * np.sqrt(min(len(spots), 150) / len(spots))
            h = [strength(P, v, q_range[0], mid), strength(P, v, mid, q_range[1])]
            r.sides[(name, sg)] = (a, e)
            A.append((a, e, *h))
        if A:
            A = np.array(A)
            a = A[:, 0].mean()
            lo, hi = min(A[:, 2:].min(), (A[:, 0] - A[:, 1]).min()), max(A[:, 2:].max(), (A[:, 0] + A[:, 1]).max())
            w = lambda x: float(1 / (2 * np.pi ** 2 * x)) if x > 0 else np.inf
            r.width[name] = (w(a), w(hi), w(lo))
    ph = np.degrees(np.arctan2(yy, xx)) % 360
    m = (k >= q_range[0]) & (k < q_range[1])
    r.angles = np.arange(2.0, 360, 4)
    r.azimuth = np.array([np.nanmean((P * k ** 2)[m & (np.abs(ph - x) < 2)]) for x in r.angles]) / core / scale ** 2
    return r


def predicted_width(thicknesses, shares):
    """Width that the streaks should show if the crystals are cubes with this distribution of the projected area over
    the thickness: 1 / <1 / L> (Angstrom)."""
    t, w = np.asarray(thicknesses, float), np.asarray(shares, float)
    return float(w.sum() / (w / t).sum())


def core_width(P, yy, xx, scale, reference=None):
    """rms-like width of the core along the rows and columns: Gaussian sigma (1/Angstrom) from the half maximum."""
    c = P.shape[0] // 2
    b = np.nanmedian(P[np.hypot(yy, xx) > 0.8 * yy.max()])
    out = []
    for line in (P[:, c] - b, P[c] - b):
        h = line[c] / 2
        k = np.flatnonzero(line < h)
        lo, hi = k[k < c].max(), k[k > c].min()
        f = lambda i, j: i + (h - line[i]) / (line[j] - line[i]) * (j - i)
        out.append((f(hi, hi - 1) - f(lo, lo + 1)) * scale / 2.3548)
    return tuple(out)

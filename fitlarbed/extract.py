# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Background-subtracted Bragg intensities from LARBED patterns.

1. :func:`track_beam`      position of the direct beam in every frame (residual descan)
2. :func:`aligned_images`  mean and maximum of the aligned frames
3. :func:`find_lattice`    pixel vectors of two basis reflections (general affine: elliptical distortion included)
4. :func:`spot_profile`    mean shape of the spots -> aperture radius; :func:`streak_fraction` for small crystals
5. :func:`integrate`       aperture sum minus a plane fitted to the surrounding ring (diffuse background: thermal
                           diffuse scattering, support film), tails of neighbouring spots removed iteratively
6. :func:`calibrate_tilts` linear map from microscope tilts to the crystal frame from the Bragg lines

Small crystals: the spots are convolved with the shape transform |S(q)|^2 of the particle.  Its central part has the
width 1 / L (0.005 1/Angstrom for 20 nm) and belongs to the Bragg intensity; the sum over the whole spot is the
intensity averaged over the projected thickness (Parseval), which the model describes with a thickness distribution.
Flat faces add streaks along the face normals that fall off as 1 / q^2: they leave the aperture (fraction
:func:`streak_fraction`, the same for all reflections and therefore absorbed by the scale) and must not be taken for
diffuse background: `streaks` (directions in the pattern) are left out of the background ring.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import crystal as cr


# ------------------------------------------------------------------------------------------------ direct beam
def track_beam(data, start=None, window=None, progress=None):
    """Centroid of the brightest spot in every frame: (n, 2) row, column; outliers are replaced by a smooth
    (second-order) function of the tilt.  start: approximate position (default: from the mean of some frames)."""
    n = len(data)
    window = window or int(np.clip(min(data.shape) // 16, 8, 60))
    if start is None:
        m = np.mean([data[i] for i in np.linspace(0, n - 1, min(n, 12)).astype(int)], 0)
        from scipy.ndimage import uniform_filter
        start = np.unravel_index(uniform_filter(m, 7).argmax(), m.shape)
    r0, c0 = (int(np.clip(np.round(s) - window, 0, None)) for s in start)
    C = np.full((n, 2), np.nan)
    for idx, b in data.blocks():
        w = b[:, r0:r0 + 2 * window, c0:c0 + 2 * window]
        yy, xx = np.mgrid[r0:r0 + w.shape[1], c0:c0 + w.shape[2]]
        for i, f in zip(idx, w):
            m = f * (f > 0.5 * np.percentile(f, 99.8))
            if m.sum() > 0:
                C[i] = (m * yy).sum() / m.sum(), (m * xx).sum() / m.sum()
        if progress:
            progress((idx[-1] + 1) / n, "direct beam")
    ok = np.isfinite(C).all(1)
    if data.tilts is not None and ok.sum() > 20:
        t = data.tilts - data.tilts.mean(0)
        X = np.c_[np.ones(n), t, t[:, 0] ** 2, t[:, 1] ** 2, t[:, 0] * t[:, 1]]
        for _ in range(3):
            co = np.linalg.lstsq(X[ok], C[ok], rcond=None)[0]
            d = np.hypot(*(C - X @ co).T)
            ok = np.isfinite(d) & (d < max(5 * np.median(d[ok]), 1.0))
        C[~ok] = (X @ co)[~ok]
    else:
        C[~ok] = np.nanmedian(C, 0)
    return C


def aligned_images(data, centres, progress=None):
    """(mean, maximum) of the frames, shifted (full pixels) so that the direct beam is at its mean position."""
    c = centres.mean(0)
    mean = mx = None
    for idx, b in data.blocks():
        for i, f in zip(idx, b):
            f = np.roll(f, tuple(np.round(c - centres[i]).astype(int)), (0, 1))
            mean = f.astype(np.float64) if mean is None else mean + f
            mx = f.copy() if mx is None else np.maximum(mx, f)
        if progress:
            progress((idx[-1] + 1) / len(data), "aligned sum")
    return (mean / len(data)).astype(np.float32), mx


# ------------------------------------------------------------------------------------------------ lattice
def peaks(img, sigma=2.5, min_distance=12, n_max=150, snr=6):
    """Spot positions (row, column) in an image after removal of the slowly varying background."""
    from scipy.ndimage import gaussian_filter, maximum_filter
    a = np.log(np.clip(img, 0, None) + 10)
    a = gaussian_filter(a, sigma) - gaussian_filter(a, 5 * sigma)
    s = 1.4826 * np.median(np.abs(a - np.median(a)))
    p = np.argwhere((a == maximum_filter(a, 2 * min_distance + 1)) & (a > snr * s))
    m = min_distance
    p = p[(p > m).all(1) & (p < np.array(img.shape) - m - 1).all(1)]
    return p[np.argsort(-a[tuple(p.T)])][:n_max].astype(float)


def find_lattice(points, centre, ratio=1.0, angle=90.0, length=None, tol=0.12, distortion=0.15):
    """Basis (2 x 2; rows: pixel vectors of the two basis reflections) that explains most points.

    ratio |b2| / |b1| and the angle between the basis reflections come from the crystal; distortion: allowed relative
    deviation (elliptical distortion, skew); length: expected |b1| in pixels (allowed range +-25 %)."""
    d = points - centre
    r = np.hypot(*d.T)
    near = d[(r > 8)][np.argsort(r[r > 8])[:40]]
    best, B = -1.0, None
    ca = np.cos(np.deg2rad(angle))
    for i, a in enumerate(near):
        la = np.hypot(*a)
        if length and abs(la / length - 1) > 0.25:
            continue
        for b in near:
            lb = np.hypot(*b)
            if abs(lb / (la * ratio) - 1) > distortion or abs(a @ b / la / lb - ca) > distortion * 1.2:
                continue
            if a[1] * b[0] - a[0] * b[1] >= 0:                     # one handedness (see calibrate_tilts)
                continue
            M = np.array([a, b])
            h = d @ np.linalg.inv(M)
            hit = np.abs(h - np.round(h)).max(1) < tol
            score = hit.mean() * (hit.sum() / (hit.sum() + 4)) * np.sqrt(abs(np.linalg.det(M)))
            if score > best:
                best, B = score, M
    if B is None:
        raise ValueError("no lattice with the expected ratio and angle found: check the crystal and the zone axis")
    for _ in range(6):                                               # least squares on the indexed points
        h = np.round(d @ np.linalg.inv(B))
        ok = (np.abs(d - h @ B).max(1) < tol * np.hypot(*B[0])) & (h != 0).any(1)
        B = np.linalg.lstsq(h[ok], d[ok], rcond=None)[0]
    return B, float(np.hypot(*(d - h @ B)[ok].T).mean()), int(ok.sum())


def refine_offsets(img, centre, offsets, hmn, radius=10, order=3, snr=5.0):
    """Offsets corrected for the distortion of the projector lenses: centroids of the visible spots of the aligned
    image, fitted by a polynomial of the given order in the two lattice coordinates hmn (no constant term).
    Returns (offsets, rms before, rms after, number of spots)."""
    R = int(radius) + 4
    yy, xx = np.mgrid[-R:R + 1, -R:R + 1]
    rr = np.hypot(yy, xx)
    use, meas = [], []
    for j, o in enumerate(offsets):
        q = np.round(centre + o).astype(int)
        if not hmn[j].any() or (q < R).any() or (q >= np.array(img.shape) - R).any():
            continue
        w = img[q[0] - R:q[0] + R + 1, q[1] - R:q[1] + R + 1]
        b, e = np.median(w[rr > radius]), w[rr > radius].std() + 1e-9
        v = np.clip(w - b, 0, None) * (rr <= radius)
        v = np.clip(v - 0.3 * v.max(), 0, None)
        if v.max() < snr * e:
            continue
        use.append(j)
        meas.append(q - centre + [(v * yy).sum() / v.sum(), (v * xx).sum() / v.sum()])
    use, meas = np.array(use, int), np.array(meas).reshape(-1, 2)
    h = hmn / np.abs(hmn).max()
    ex_ = [(i, j) for i in range(order + 1) for j in range(order + 1 - i) if i + j]
    X = np.stack([h[:, 0] ** i * h[:, 1] ** j for i, j in ex_], 1)
    if len(use) < 2 * X.shape[1]:
        return offsets, np.nan, np.nan, len(use)
    ok = np.ones(len(use), bool)
    for _ in range(4):
        co = np.linalg.lstsq(X[use][ok], meas[ok], rcond=None)[0]
        d = np.hypot(*(meas - X[use] @ co).T)
        ok = d < max(3 * np.median(d[ok]), 0.5)
    before = float(np.sqrt((np.hypot(*(meas - offsets[use])[ok].T) ** 2).mean()))
    inside = (np.abs(hmn) <= np.abs(hmn[use][ok]).max(0) + 1).all(1)          # no extrapolation far outside
    return np.where(inside[:, None], X @ co, offsets), before, float(np.sqrt((d[ok] ** 2).mean())), int(ok.sum())


def basis_info(frame, hkl1, hkl2):
    """(ratio, angle in degrees, |g1|) of two basis reflections."""
    a, b = frame.g(hkl1)[:2], frame.g(hkl2)[:2]
    la, lb = np.hypot(*a), np.hypot(*b)
    return lb / la, float(np.degrees(np.arccos(a @ b / la / lb))), la


def in_plane(hkl, hkl1, hkl2):
    """Coefficients (m, n) with hkl = m hkl1 + n hkl2."""
    M = np.array([hkl1, hkl2], float)
    c = np.linalg.lstsq(M.T, np.asarray(hkl, float).T, rcond=None)[0].T
    if np.abs(c @ M - hkl).max() > 1e-6:
        raise ValueError("a reflection is not in the plane of the basis reflections")
    return c


# ------------------------------------------------------------------------------------------------ spot shape
def spot_profile(data, centres, offsets, n_best=300, half=20, exclude=0, frames=None, progress=None):
    """Mean normalised shape of the strongest spots (2 half + 1 square) and its encircled fraction.

    offsets: (reflections, 2) pixel vectors from the direct beam; exclude: index of the direct beam in it."""
    cand = []
    frames = np.linspace(0, len(data) - 1, min(len(data), 200)).astype(int) if frames is None else frames
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    rr = np.hypot(yy, xx)
    for n, i in enumerate(frames):
        f = data[i]
        for j, o in enumerate(offsets):
            if j == exclude:
                continue
            p = centres[i] + o
            q = np.round(p).astype(int)
            if (q < half + 3).any() or (q > np.array(f.shape) - half - 4).any():
                continue
            w = f[q[0] - half:q[0] + half + 1, q[1] - half:q[1] + half + 1]
            b = np.median(w[rr > half - 3])
            s = (w - b)[rr < half / 2]
            m = (w - b) * (rr < half / 2)
            if m.max() < 20 or s.sum() <= 0 or w.max() > 6e4:
                continue
            m = np.clip(m, 0.2 * m.max(), None) - 0.2 * m.max()
            c = np.array([(m * yy).sum(), (m * xx).sum()]) / m.sum()
            cand.append((s.sum(), w - b, c))
        if progress:
            progress((n + 1) / len(frames), "spot shape")
    if not cand:
        raise ValueError("no spots strong enough for the mean shape")
    cand.sort(key=lambda t: -t[0])
    from scipy.ndimage import shift
    P = np.mean([shift(w / s, -c, order=1) for s, w, c in cand[:n_best]], 0)
    P -= np.median(P[rr > half - 2])
    rad = np.arange(1, half - 1)
    enc = np.array([P[rr <= r].sum() for r in rad])
    return P, rad, enc / enc.max()


def streak_fraction(size, radius):
    """Share of the intensity of a cube (edge `size`, Angstrom; faces parallel to the beam) scattered beyond `radius`
    (1/Angstrom) into the streaks of its shape transform: twice the tail of sinc^2."""
    return 2 / (np.pi ** 2 * size * radius)


# ------------------------------------------------------------------------------------------------ integration
@dataclass
class ExtractOptions:
    r_in: float = 9.0               # aperture radius in pixels
    r_gap: float = 2.0              # gap between aperture and background ring
    r_out: float = 18.0             # outer radius of the ring
    clip: float = 3.0               # robust plane fit: pixels beyond clip * sigma are left out
    streaks: list = field(default_factory=list)   # directions (row, column) of streaks, two-sided
    tails: list = field(default_factory=list)     # one-sided streak directions (e.g. shutter smear)
    streak_width: float = 3.0       # half width of the excluded stripes in pixels
    saturation: float = 6.0e4       # apertures with a pixel above are invalid
    gain: float = 1.0               # counts per electron (noise estimate)
    min_ring: int = 25              # fewer background pixels: invalid


def bad_pixels(mean_raw, centre, lines=True, k=12.0, keep=70):
    """Mask (True = bad) of detector rows / columns darker or brighter than their neighbourhood in the mean of the
    frames as recorded (read-out defects)."""
    from scipy.ndimage import median_filter
    m = np.zeros(mean_raw.shape, bool)
    if not lines:
        return m
    for ax in (0, 1):
        d = mean_raw - median_filter(mean_raw, (1, 41) if ax == 0 else (41, 1))
        n = d.shape[1 - ax]
        # medians over segments along the line, so that half lines are found, too
        segs = np.array_split(np.arange(d.shape[ax]), 8)
        B = np.zeros((8, n), bool)
        for i, g in enumerate(segs):
            v = np.median(d.take(g, axis=ax), axis=ax)
            e = 1.4826 * np.median(np.abs(v - np.median(v))) + 1e-9 + 2e-4 * np.percentile(mean_raw, 99)
            B[i] = np.abs(v - np.median(v)) > k * e
        # a defect runs along the line: at least three segments in a row (Bragg spots fill one or two)
        C = np.pad(B, ((2, 2), (0, 0)))
        run = np.zeros_like(B)
        for o in range(3):
            run |= C[2 - o:10 - o] & C[3 - o:11 - o] & C[4 - o:12 - o]
        for i, g in enumerate(segs):
            bad = run[i]
            if bad.mean() < 0.1:
                for b in np.flatnonzero(bad):
                    if ax == 0:
                        m[g[0]:g[-1] + 1, max(b - 1, 0):min(b + 2, n)] = True
                    else:
                        m[max(b - 1, 0):min(b + 2, n), g[0]:g[-1] + 1] = True
    if centre is not None:                                # the glare of the direct beam is not a defect
        y, x = np.ogrid[:m.shape[0], :m.shape[1]]
        m &= np.hypot(y - centre[0], x - centre[1]) > keep
    return m


def saturation_level(data, centres, offsets=None, n=60, half=6, flat=0.12):
    """Counts above which the camera clips, or None.  Clipped spots have a flat top: at least nine pixels within
    `flat` of the 3rd brightest one (looked for in the direct beam, the brightest spot)."""
    lev = []
    for i in np.linspace(0, len(data) - 1, min(n, len(data))).astype(int):
        y, x = np.round(centres[i]).astype(int)
        w = np.sort(data[i][max(y - half, 0):y + half + 1, max(x - half, 0):x + half + 1].ravel())[::-1]
        w = w[w < 6.5e4]
        if len(w) > 20 and w[2] > 500 and w[11] > (1 - flat) * w[2]:
            lev.append(np.median(w[:12]))
    if len(lev) < 0.5 * min(n, len(data)):
        return None
    return float(np.median(lev))


def integrate(frame, pos, opt: ExtractOptions, mask=None, iterations=1, profile=None):
    """Background-subtracted intensities at pos (row, column) of one pattern.

    Returns dict(I, sigma, bg (background under the aperture), raw (sum without subtraction), valid).  With a spot
    `profile` (array centred on its middle pixel, sum 1) and iterations > 1, the tails of all spots outside their
    apertures are subtracted from the pattern before the background is fitted again."""
    R = int(np.ceil(opt.r_out)) + 1
    f = np.pad(np.asarray(frame, float), R, constant_values=np.nan)
    if mask is not None:
        f[np.pad(mask, R, constant_values=True)] = np.nan
    pos = np.atleast_2d(pos)
    q = np.round(pos).astype(int)
    inside = ((q >= 0) & (q < frame.shape)).all(1)
    qc = np.clip(q, 0, np.array(frame.shape) - 1)
    o = np.arange(-R, R + 1)
    rows, cols = qc[:, 0, None, None] + R + o[None, :, None], qc[:, 1, None, None] + R + o[None, None, :]
    dy = (qc[:, 0, None, None] + o[None, :, None]) - pos[:, 0, None, None]
    dx = (qc[:, 1, None, None] + o[None, None, :]) - pos[:, 1, None, None]
    dy, dx = np.broadcast_arrays(dy, dx)
    r = np.hypot(dy, dx)
    ap = np.clip(opt.r_in + .5 - r, 0, 1)
    ring = (r > opt.r_in + opt.r_gap) & (r <= opt.r_out)
    d2 = ((pos[:, None] - pos[None]) ** 2).sum(-1)                 # rings of neighbours do not include apertures
    for j in range(len(pos)):
        for k in np.flatnonzero((d2[j] > 0) & (d2[j] < (opt.r_out + opt.r_in + opt.r_gap) ** 2)):
            v = pos[k] - pos[j]
            ring[j] &= np.hypot(dy[j] - v[0], dx[j] - v[1]) > opt.r_in + opt.r_gap / 2
    for two, dirs in ((True, opt.streaks), (False, opt.tails)):
        for v in dirs:
            v = np.asarray(v, float) / np.hypot(*v)
            along, across = dy * v[0] + dx * v[1], np.abs(dx * v[0] - dy * v[1])
            ring &= ~((across < opt.streak_width) & (True if two else along > 0))
    w0 = f[rows, cols]
    good = np.isfinite(w0)
    n_ap = ap.sum((1, 2))
    hole = (ap * ~good).sum((1, 2)) / n_ap
    sat = ((ap > 0) & good & (np.nan_to_num(w0) > opt.saturation)).any((1, 2))
    ring &= good
    w0 = np.nan_to_num(w0)
    I, corr = None, 0.0
    for it in range(max(1, iterations if profile is not None else 1)):
        w = w0 - corr
        use = ring.copy()
        X = np.stack([np.ones_like(dy), dy / opt.r_out, dx / opt.r_out], -1)
        for _ in range(3):
            u = use[..., None] * X
            N = np.einsum("jabm,jabn->jmn", u, X) + 1e-6 * np.eye(3)
            co = np.linalg.solve(N, np.einsum("jabm,jab->jm", u, w)[..., None])[..., 0]
            res = w - np.einsum("jabm,jm->jab", X, co)
            n = np.maximum(use.sum((1, 2)), 1)
            sd = np.sqrt((res ** 2 * use).sum((1, 2)) / np.maximum(n - 3, 1))
            use = ring & (np.abs(res) < opt.clip * np.maximum(sd, 1e-12)[:, None, None])
        plane = np.einsum("jabm,jm->jab", X, co)
        bg = (plane * ap).sum((1, 2))
        own = (w * ap * good).sum((1, 2))
        own = own + (plane * ap * ~good).sum((1, 2))
        I = own - bg
        if profile is not None:
            h = profile.shape[0] // 2
            frac = _sample(profile, dy, dx, h)
            enc = (frac * ap).sum((1, 2))
            I = I / np.maximum(enc, 0.3)
            if it + 1 < iterations:
                corr = frac * np.maximum(I, 0)[:, None, None] * (ap < .5)
                for j in range(len(pos)):
                    for k in np.flatnonzero((d2[j] > 0) & (d2[j] < (opt.r_out + h) ** 2)):
                        v = pos[k] - pos[j]
                        corr[j] += max(I[k], 0) * _sample(profile, dy[j] - v[0], dx[j] - v[1], h)
    npix = ap.sum((1, 2))
    nr = np.maximum(use.sum((1, 2)), 1)
    var = npix * sd ** 2 * (1 + npix / nr) + opt.gain * np.maximum(I, 0)
    valid = inside & ~sat & (hole < 0.1) & (ring.sum((1, 2)) >= opt.min_ring)
    return dict(I=I, sigma=np.sqrt(var), bg=bg, raw=own, valid=valid)


def _sample(P, dy, dx, h):
    """Bilinear samples of the profile at offsets (dy, dx)."""
    y, x = np.asarray(dy) + h, np.asarray(dx) + h
    i, j = np.floor(y).astype(int), np.floor(x).astype(int)
    ok = (i >= 0) & (j >= 0) & (i < 2 * h) & (j < 2 * h)
    i, j = np.clip(i, 0, 2 * h - 1), np.clip(j, 0, 2 * h - 1)
    a, b = y - i, x - j
    return ok * ((1 - a) * (1 - b) * P[i, j] + a * (1 - b) * P[i + 1, j] + (1 - a) * b * P[i, j + 1]
                 + a * b * P[i + 1, j + 1])


@dataclass
class Intensities:
    """Extracted data set: arrays (patterns, reflections); tilts in mrad (crystal frame after calibrate_tilts)."""
    hkl: np.ndarray
    tilts: np.ndarray
    I: np.ndarray
    sigma: np.ndarray
    valid: np.ndarray
    bg: np.ndarray = None
    raw: np.ndarray = None
    meta: dict = field(default_factory=dict)

    def save(self, path):
        import json
        a = {k: v for k, v in dict(hkl=self.hkl, tilts=self.tilts, I=np.float32(self.I), sigma=np.float32(self.sigma),
                                   valid=self.valid, bg=self.bg, raw=self.raw).items() if v is not None}
        for k in ("bg", "raw"):
            if k in a:
                a[k] = np.float32(a[k])
        np.savez_compressed(path, meta=json.dumps(self.meta, default=lambda v: np.asarray(v).tolist()), **a)

    @classmethod
    def load(cls, path):
        import json
        z = np.load(path, allow_pickle=False)
        g = lambda k: z[k] if k in z.files else None
        return cls(z["hkl"], z["tilts"], z["I"], z["sigma"], z["valid"], g("bg"), g("raw"), json.loads(str(z["meta"])))


def extract(data, centres, offsets, hkl, opt: ExtractOptions, mask=None, profile=None, progress=None, stop=None):
    """Intensities of all reflections in all frames (offsets: pixel vectors from the direct beam)."""
    n, m = len(data), len(hkl)
    out = {k: np.zeros((n, m)) for k in ("I", "sigma", "bg", "raw")}
    valid = np.zeros((n, m), bool)
    for idx, b in data.blocks():
        for i, f in zip(idx, b):
            r = integrate(f, centres[i] + offsets, opt, mask, 2 if profile is not None else 1, profile)
            for k in out:
                out[k][i] = r[k]
            valid[i] = r["valid"]
        if progress:
            progress((idx[-1] + 1) / n, "intensities")
        if stop and stop():
            raise InterruptedError
    return Intensities(np.asarray(hkl), np.array(data.tilts), out["I"], out["sigma"], valid, out["bg"], out["raw"],
                       dict(options=asdict(opt), energy_eV=data.energy_eV))


# ------------------------------------------------------------------------------------------------ tilt calibration
def _lines(inten, frame, energy_eV, rel_min=0.1, iterations=12):
    """Map from microscope tilts t (mrad) to the crystal frame: tau = M t + o, from the Bragg lines.

    A reflection g is at its Bragg position where K tau.g = -g^2 / 2.  The brightest tilts of every reflection
    scatter around this line, which gives linear equations for M and o.  Not used: reflections whose maximum is
    weaker than rel_min of the strongest or lies at the rim of the scan (Bragg position outside).  Both hands of the
    indexing are tried.  Returns [dict(M, o, rms, sing) or None] for the hands (False, True)."""
    K = 1 / cr.wavelength(energy_eV)
    t0 = inten.tilts.mean(0)
    t = inten.tilts - t0
    rad = np.hypot(*t.T)
    rim = rad > 0.92 * rad.max()
    W = np.where(inten.valid, np.clip(inten.I, 0, None), 0)
    top = np.sort(W, 0)[-max(3, len(W) // 200):].mean(0)
    strongest = np.sort(top[1:])[-3:].mean()
    cand = []
    for j in range(len(inten.hkl)):
        if not np.any(inten.hkl[j]) or top[j] < rel_min * strongest or inten.valid[:, j].mean() < 0.5:
            continue
        pk = np.flatnonzero(W[:, j] > 0.5 * top[j])
        if len(pk) >= 3 and rim[pk].mean() < 0.35:
            cand.append((j, pk))
    res = []
    for flip in (False, True):
        g = frame.g(flip_hkl(inten.hkl, frame) if flip else inten.hkl)[:, :2]
        if len(cand) < 4:
            break
        A, b, n = [], [], []
        for k, (j, pk) in enumerate(cand):
            gl = np.hypot(*g[j])
            e = g[j] / gl
            c = np.ones(len(pk))
            B = np.c_[e[0] * t[pk], e[1] * t[pk], e[0] * c, e[1] * c]
            A.append(B * W[pk, j][:, None])
            b.append(-gl / (2 * K) * 1e3 * W[pk, j])
            n.append(W[pk, j].sum())
        sharp = np.hypot(*g[[j for j, _ in cand]].T)          # bands are narrower in proportion to 1 / |g|
        rw = sharp.copy()
        for _ in range(iterations):
            P = np.concatenate([a * r / m for a, r, m in zip(A, rw, n)])
            q = np.concatenate([a * r / m for a, r, m in zip(b, rw, n)])
            p = np.linalg.lstsq(P, q, rcond=None)[0]
            d = np.array([abs((a @ p - v).sum()) / m for a, v, m in zip(A, b, n)])     # mean deviation per reflection
            d = d * sharp / sharp.max()
            s = np.median(d) + 1e-3
            rw = sharp / (1 + (d / (2 * s)) ** 2)
        M, o = p[:4].reshape(2, 2), p[4:]
        res.append(dict(M=M, o=o - M @ t0, rms=float(np.median(d)), flip=flip, used=len(cand),
                        sing=np.linalg.svd(M)[1].tolist()))
    if not res:
        raise ValueError("too few reflections with a clear Bragg maximum for the tilt calibration")
    return res


def lag_tilts(tilts, lag):
    """Tilts interpolated `lag` frames earlier (the camera may lag behind the scan)."""
    n = np.arange(len(tilts), dtype=float)
    return np.stack([np.interp(n - lag, n, tilts[:, k]) for k in (0, 1)], 1)


def _serpentine(t):
    """True if rows are scanned alternately forwards and backwards (then a lag can be measured)."""
    d = np.gradient(t, axis=0)
    v = d @ np.linalg.svd(d - d.mean(0), full_matrices=False)[2][0]
    s = np.where(np.abs(v) > 0.6 * np.median(np.abs(v)), np.sign(v), 0.0)
    return min((s > 0).sum(), (s < 0).sum()) >= 0.2 * len(t)


def calibrate_tilts(inten, frame, energy_eV, fit_lag=False, rel_min=0.03, max_patterns=2500):
    """Map from microscope tilts t (mrad) to the crystal frame, tau = M t(n - lag) + o, from the Bragg bands.

    Start: linear solution for the centres of the bands (:func:`_lines`, both hands of the indexing).  Then bands of
    the shape 1 / (1 + (s_g / w)^2), one amplitude per reflection and one common width w, are fitted to the
    intensities, which is not biased by bands that are cut off by the rim of the scan.  fit_lag: the time lag (frames)
    between the images and the recorded tilts of a serpentine scan is fitted, too.
    Returns dict(M, o, lag, rms (mrad: deviation of single reflections), width, flip, used, sing (scale factors))."""
    from scipy.optimize import least_squares
    K = 1 / cr.wavelength(energy_eV)
    start = _lines(inten, frame, energy_eV)
    t, t0 = inten.tilts, inten.tilts.mean(0)
    W = np.where(inten.valid, np.clip(inten.I, 0, None), 0.0)
    top = np.sort(W, 0)[-max(3, len(W) // 200):].mean(0)
    js = np.flatnonzero(inten.hkl.any(1) & (top > rel_min * np.sort(top[inten.hkl.any(1)])[-3:].mean())
                        & (inten.valid.mean(0) > 0.5))
    sub = np.unique(np.linspace(0, len(t) - 1, min(len(t), max_patterns)).astype(int))
    Y, V = np.sqrt(W[np.ix_(sub, js)] / top[js]), inten.valid[np.ix_(sub, js)]
    best = None
    for flip in (False, True):
        g = frame.g(flip_hkl(inten.hkl, frame) if flip else inten.hkl)[js][:, :2]
        gl = np.hypot(*g.T)

        def excitation(p):
            tau = (lag_tilts(t, p[6] if fit_lag else 0.0)[sub] - t0) @ p[:4].reshape(2, 2).T + p[4:6]
            return -(tau * 1e-3 @ g.T) - gl ** 2 / (2 * K)

        def res(p, full=False):
            T = 1 / np.sqrt(1 + (excitation(p) / np.exp(p[-1])) ** 2) * V
            a = (T * Y).sum(0) / np.maximum((T * T).sum(0), 1e-9)
            r = (Y - a * T) * V
            return r if full else r.ravel()
        s = start[flip] if start[flip] is not None else start[not flip]
        M0, o0 = s["M"], s["o"] + s["M"] @ t0
        if start[flip] is None or s["sing"][0] > 1.6 * s["sing"][1]:           # implausible: nearest similarity
            u, d, v = np.linalg.svd(M0)
            M0 = u @ v * d.mean()
        lags = (0.0, 1.0) if fit_lag else (None,)
        for l0 in lags:
            for w0 in (2e-3, 6e-3):
                p0 = np.r_[M0.ravel(), o0, [] if l0 is None else [l0], np.log(w0)]
                f = least_squares(res, p0, x_scale=np.r_[[.02] * 4, 1, 1, [] if l0 is None else [.3], .3], max_nfev=40)
                if best is None or f.cost < best[0]:
                    best = (f.cost, f.x, flip, res, excitation, gl)
    cost, p, flip, res, excitation, gl = best
    M = p[:4].reshape(2, 2)
    # spread of single reflections: shift of every band against its neighbours' common map
    s, w = excitation(p), np.exp(p[-1])
    T = 1 / np.sqrt(1 + (s / w) ** 2) * V
    a = (T * Y).sum(0) / np.maximum((T * T).sum(0), 1e-9)
    dT = -a * T ** 3 * s / w ** 2
    shift = (dT * (Y - a * T) * V).sum(0) / np.maximum((dT ** 2).sum(0), 1e-9)
    return dict(M=M, o=p[4:6] - M @ t0, lag=float(p[6]) if fit_lag else 0.0, rms=float(np.median(np.abs(shift) / gl) * 1e3),
                width=float(w), flip=flip, used=len(js), sing=np.linalg.svd(M)[1].tolist())


def flip_hkl(hkl, frame):
    """hkl of the mirrored pattern: y -> -y in the frame (needs a lattice with this symmetry, else unchanged)."""
    c = frame.crystal
    g = frame.g(hkl) * [1, -1, 1]
    h = g @ frame.axes @ np.linalg.inv(c.rec.T)
    r = np.round(h)
    return r.astype(int) if np.abs(h - r).max() < 1e-3 else np.asarray(hkl)


def apply_calibration(inten, cal, frame):
    h = flip_hkl(inten.hkl, frame) if cal["flip"] else inten.hkl
    return Intensities(h, inten.tilts @ np.asarray(cal["M"]).T + cal["o"], inten.I, inten.sigma, inten.valid,
                       inten.bg, inten.raw, dict(inten.meta, tilt_map=dict(M=np.asarray(cal["M"]).tolist(),
                                                                          o=np.asarray(cal["o"]).tolist(),
                                                                          flip=bool(cal["flip"]), rms=cal["rms"])))

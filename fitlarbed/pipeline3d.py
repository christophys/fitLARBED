# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""From raw patterns to intensities indexed in three dimensions (reflections of several Laue zones).

mode "crystal"  sharp Bragg bands: every peak of every pattern is lifted to three dimensions, the known cell is fitted
                to the point cloud (:mod:`fitlarbed.lattice3d`).  Example: KNbO, |a| = 27.5 A across the beam.
mode "film"     thin film with the zone axis near the beam: spots form a two-dimensional lattice, the reflections of
                one spot overlap along the rod.  Orientation, tilt map and thickness follow from the intensity along
                the rods, compared with the known structure (kinematic).  Example: Bi2Se3.
"""
from __future__ import annotations

import itertools
from dataclasses import asdict, dataclass, field

import numpy as np

from . import crystal as cr
from . import extract as ex
from . import lattice3d as l3
from .pipeline import ExtractSettings, _part


@dataclass
class Settings3D:
    mode: str = "crystal"            # or "film"
    gmax: float = 0.9
    s_max: float = 0.012             # reflections that come closer than this to the Ewald sphere (1/Angstrom)
    beam: tuple = ()
    scale: float = 0.0               # 1/Angstrom per pixel; 0: from the file
    spot_sigma: float = 0.0          # Gaussian width of the spots in pixels; 0: measured
    surface: tuple = ()              # hkl of the surface (film)
    g1: tuple = (1, 0, 0)            # basis of the pattern (film)
    g2: tuple = (0, 1, 0)
    thickness: float = 60.0          # start value (film)
    start: object = None             # start orientation (3 x 3, crystal Cartesian axes -> row, column, beam)


@dataclass
class State3D:
    centres: np.ndarray = None
    peaks: np.ndarray = None
    cloud: np.ndarray = None         # peaks in three dimensions (1/Angstrom)
    orientation: object = None
    frame: cr.Frame = None
    offsets: np.ndarray = None
    hkl: np.ndarray = None
    sigma: float = 0.0
    thickness: float = 0.0
    tilt_map: np.ndarray = None
    scale: float = 0.0               # 1/Angstrom per pixel, found with the lattice
    notes: list = field(default_factory=list)


def start_rotations(crystal, C, weight, n_vec=40, rel=.12, angle=7.0, r_max=.35, keep=12, width=.006, scales=None):
    """Orientations that map short reciprocal lattice vectors onto frequent difference vectors of the point cloud C,
    ranked by the share of the cloud on the lattice (camera length free within `scales`)."""
    from scipy.spatial.transform import Rotation as Ro
    vec, centres = l3.basis_vectors(C, weight, r_max=r_max, n_out=n_vec)
    V = np.array([v for _, v in vec])
    n = [max(1, int(np.ceil(r_max * (1 + rel) * np.linalg.norm(a)))) for a in crystal.cell]
    h = np.array([q for q in itertools.product(*[range(-min(m, 4), min(m, 4) + 1) for m in n]) if any(q)])
    G = crystal.g(h)
    ok = np.linalg.norm(G, axis=1) < r_max
    G = G[ok]
    lv, lg = np.linalg.norm(V, axis=1), np.linalg.norm(G, axis=1)
    near = centres[np.linalg.norm(centres, axis=1) < max(.35, 4 * lg.min())][:300]
    inv = np.linalg.inv(crystal.rec)
    scales = np.arange(.9, 1.11, .02) if scales is None else scales
    found = []
    for i, j in itertools.combinations(range(min(len(V), 14)), 2):
        cv = V[i] @ V[j] / lv[i] / lv[j]
        if abs(cv) > .97:
            continue
        a, b = np.flatnonzero(abs(lg / lv[i] - 1) < rel), np.flatnonzero(abs(lg / lv[j] - 1) < rel)
        for p in a:
            cg = G[b] @ G[p] / lg[b] / lg[p]
            for q in b[np.abs(np.degrees(np.arccos(np.clip(cg, -1, 1)) - np.arccos(cv))) < angle]:
                A = np.array([V[i] / lv[i], V[j] / lv[j], np.cross(V[i], V[j]) / np.linalg.norm(np.cross(V[i], V[j]))])
                B = np.array([G[p] / lg[p], G[q] / lg[q], np.cross(G[p], G[q]) / np.linalg.norm(np.cross(G[p], G[q]))])
                R = Ro.align_vectors(A, B)[0].as_matrix()
                best = (0, 1.0)
                for s in scales:
                    x = near * s @ R
                    d = (x - np.round(x @ inv.T) @ crystal.rec.T)
                    best = max(best, (float(np.mean(np.exp(-(d ** 2).sum(1) / (2 * width ** 2)))), float(s)))
                found.append((best[0], R, best[1]))
    found.sort(key=lambda t: -t[0])
    out = []
    for q, R, s in found:
        if all(np.degrees(np.arccos(np.clip((np.trace(R.T @ o[0]) - 1) / 2, -1, 1))) > 1.5 for o in out):
            out.append((R, s - 1))
        if len(out) >= keep:
            break
    return out, vec


def locate(data, crystal, s: Settings3D, progress=None, state=None):
    """Beam, peaks and orientation (mode "crystal")."""
    st = state or State3D()
    scale = s.scale or data.scale
    E = data.energy_eV
    if st.peaks is None:
        st.centres = ex.track_beam(data, s.beam or None, progress=_part(progress, 0, .15))
        st.peaks = l3.find_peaks(data, st.centres, progress=_part(progress, .15, .8))
    c, P, t = st.centres.mean(0), st.peaks, data.tilts
    a, hand, score, rand = l3.tilt_map(P, t, c, scale)
    st.notes.append(f"tilt axes: rotation {a:.0f} deg (modulo 180), hand {hand:+d}; {100 * score:.0f} % of the peak pairs "
                    f"agree in three dimensions (random: {100 * rand:.0f} %)")
    base = l3.rotation2(a, hand)
    if s.start is not None:
        starts = [np.asarray(s.start, float)]
    else:
        starts = []
        for sg in (1, -1):                                           # the sign of the tilts is not known yet
            Q = P[np.hypot(*(P[:, 1:3] - c).T) > 12]
            Q = Q[np.argsort(-Q[:, 3])][:12000]
            X = l3.lift((Q[:, 1:3] - c) * scale, t[Q[:, 0].astype(int)] * 1e-3 @ (sg * base).T,
                        1 / cr.wavelength(E))
            starts += [(R, f, sg) for R, f in start_rotations(crystal, X, Q[:, 3])[0]]
    if progress:
        progress(.85, "orientation")
    pr = l3.PRIOR.copy()
    o = l3.orient(P, t, E, crystal, c, scale, base, starts, scales=(-.04, 0, .04, .08), prior=pr, n=8000,
                  shells=(.3, .5, .8))
    best = None
    for ax in range(3):                                              # wrong offsets between dense layers
        k = [i for i in range(3) if i != ax]
        if np.linalg.norm(crystal.rec[:, ax]) < 2 * max(np.linalg.norm(crystal.rec[:, i]) for i in k):
            continue
        p = l3.orient(P, t, E, crystal, c, scale, base, l3.offset_starts(o.info["R"], crystal, ax),
                      scales=(o.info["camera"] - 1,), prior=pr)
        if best is None or p.info["ranking"][0][0] < best.info["ranking"][0][0]:
            best = p
    o = best or l3.orient(P, t, E, crystal, c, scale, base, [o.info["R"]], scales=(o.info["camera"] - 1,), prior=pr)
    st.orientation = o
    st.cloud = np.c_[o.points(P[np.argsort(-P[:, 3])][:20000], t, E), np.sort(P[:, 3])[::-1][:20000]]
    st.frame = cr.Frame(crystal, (0, 0, 1), (1, 0, 0), matrix=o.info["R"], surface=s.surface)
    st.tilt_map = o.M
    uvw = st.frame.axes[2] @ np.linalg.inv(crystal.cell)
    st.notes.append(f"{100 * o.indexed:.0f} % of the {len(o.info['peaks']) / o.indexed:.0f} strongest peaks on the lattice (by chance "
                    f"{100 * o.chance:.0f} %), deviation {o.rms[0] * 1e3:.1f}, {o.rms[1] * 1e3:.1f}, {o.rms[2] * 1e3:.1f} "
                    "x 10^-3 1/A (row, column, beam)")
    st.scale = float(scale * o.info["camera"])
    st.notes.append("camera length x %.3f; beam along [%s] (direct lattice, zero tilt)" % (
        o.info["camera"], " ".join("%.2f" % v for v in uvw / np.abs(uvw).max())))
    return st


def spot_table(st, crystal, data, s):
    """Reflections within reach, their pixel offsets (measured where enough peaks were found) and the spot width."""
    o = st.orientation
    tau = data.tilts @ o.M.T
    h = cr.reflections_3d(st.frame, s.gmax, tau, s.s_max, data.energy_eV)
    off = o.offsets(st.frame.g(h)[:, :2])
    H, Q = o.info["hkl"], o.info["peaks"]
    look = {tuple(a): i for i, a in enumerate(h.tolist())}
    i = np.array([look.get(tuple(a), -1) for a in H.tolist()])
    m = i >= 0
    n = np.bincount(i[m], minlength=len(h))
    w = np.bincount(i[m], Q[m, 3], len(h))
    d = np.stack([np.bincount(i[m], (Q[m, 1 + k] - o.centre[k]) * Q[m, 3], len(h)) / np.maximum(w, 1e-9) for k in (0, 1)],
                 1)
    seen = (n >= 4) & (np.hypot(*(d - off).T) < 4)
    from scipy.spatial import cKDTree                              # others: mean shift of the nearest seen ones
    tr = cKDTree(off[seen])
    dd, j = tr.query(off, k=min(12, int(seen.sum())))
    sh = (d - off)[seen]
    off = np.where(seen[:, None], d, off + np.median(sh[j], 1))
    off[0] = 0
    c = o.centre
    ok = ((c + off > 8) & (c + off < np.array(data.shape) - 8)).all(1)
    st.hkl, st.offsets = h[ok], off[ok]
    st.notes.append(f"{ok.sum() - 1} reflections within reach on the detector, {int(seen.sum())} of them with measured "
                    "positions")
    return st


def fit_spots(frame, pos, sigma, bg_size=21, along=0, saturation=6e4):
    """Intensities of close spots: Gaussian profiles of common width fitted jointly to the pattern.

    Background: running median of `bg_size` pixels along the columns (along=0), which also removes read-out smear.
    Returns dict(I, sigma, valid, bg)."""
    import scipy.sparse as sp
    from scipy.ndimage import median_filter
    f = np.asarray(frame, float)
    f = np.where(f > 6.4e4, f - 65536, f)                           # negative counts stored as 16 bit
    size = (bg_size, 1) if along == 0 else (1, bg_size)
    R = int(np.ceil(3 * sigma)) + 1
    q = np.round(pos).astype(int)
    inside = ((q >= R) & (q < np.array(f.shape) - R)).all(1)
    o = np.arange(-R, R + 1)
    j = np.flatnonzero(inside)
    y, x = q[j, 0, None, None] + o[None, :, None], q[j, 1, None, None] + o[None, None, :]
    r2 = (y - pos[j, 0, None, None]) ** 2 + (x - pos[j, 1, None, None]) ** 2
    g = np.exp(-r2 / (2 * sigma ** 2)) / (2 * np.pi * sigma ** 2)
    g = g * (r2 <= (3 * sigma) ** 2)
    idx = (np.broadcast_to(y, g.shape) * f.shape[1] + np.broadcast_to(x, g.shape)).ravel()
    A = sp.csr_matrix((g.ravel(), (idx, np.repeat(np.arange(len(j)), g[0].size))), (f.size, len(j)))
    N = (A.T @ A + 1e-6 * sp.eye(len(j)) / sigma ** 2).tocsc()
    from scipy.sparse.linalg import splu
    lu, I, b = splu(N), np.zeros(len(j)), None
    for _ in range(3):                                               # background without the fitted spots
        b = median_filter(f - (A @ np.maximum(I, 0)).reshape(f.shape), size)
        d = f - b
        I = lu.solve(A.T @ d.ravel())
    res = 1.4826 * np.median(np.abs(d - np.median(d)))
    out = {k: np.zeros(len(pos)) for k in ("I", "sigma", "bg")}
    out["I"][j] = I
    out["sigma"][j] = np.sqrt(res ** 2 * 4 * np.pi * sigma ** 2 + np.maximum(I, 0))
    out["bg"][j] = b[q[j, 0], q[j, 1]]
    top = f[np.broadcast_to(y, g.shape), np.broadcast_to(x, g.shape)].max((1, 2))
    valid = inside.copy()
    valid[j] &= top < saturation
    out["valid"] = valid
    return out


def spot_width(data, centres, st, n=400):
    """Gaussian sigma (pixels) of the strong, isolated peaks."""
    P = st.peaks
    r = np.hypot(*(P[:, 1:3] - centres.mean(0)).T)
    Q = P[(r > 20)]
    Q = Q[np.argsort(-Q[:, 3])][20:20 + n]
    o, w = np.arange(-3, 4), []
    for i in np.unique(Q[:, 0].astype(int)):
        f = data[i]
        for q in Q[Q[:, 0] == i]:
            y, x = np.round(q[1:3] + centres[i] - centres.mean(0)).astype(int)
            v = f[y - 3:y + 4, x - 3:x + 4]
            v = np.clip(v - np.median(f[y - 9:y + 10, x - 9:x + 10]), 0, None)
            if v.shape == (7, 7) and v.sum() > 0:
                a, b = v.sum(1), v.sum(0)
                m = [np.average(o ** 2, weights=k) - np.average(o, weights=k) ** 2 for k in (a, b)]
                w.append(np.sqrt(np.mean(m)))
    return float(np.median(w)) * .92                                  # tails cut at 3 pixels


def extract_crystal(data, st, s, progress=None, stop=None):
    o, n = st.orientation, len(data)
    st.sigma = s.spot_sigma or spot_width(data, st.centres, st)
    st.notes.append(f"spot width {st.sigma:.2f} px (Gaussian sigma)")
    m = len(st.hkl)
    out = {k: np.zeros((n, m), np.float32) for k in ("I", "sigma", "bg")}
    valid = np.zeros((n, m), bool)
    shift = o.centre - st.centres.mean(0)
    for idx, b in data.blocks():
        for i, f in zip(idx, b):
            r = fit_spots(f, st.centres[i] + shift + st.offsets, st.sigma)
            for k in out:
                out[k][i] = r[k]
            valid[i] = r["valid"]
        if progress:
            progress((idx[-1] + 1) / n, "intensities")
        if stop and stop():
            raise InterruptedError
    valid[:, 0] = False
    return ex.Intensities(st.hkl, data.tilts @ o.M.T, out["I"], out["sigma"], valid, out["bg"], None,
                          dict(energy_eV=data.energy_eV, settings=asdict(s), frame=st.frame.to_dict(),
                               notes=list(st.notes)))


# ------------------------------------------------------------------------------------------------ thin films
def orient_film(inten, offsets, crystal, g1, g2, energy_eV, thickness, scale, n_grid=9, span=.16, twin=None,
                g_range=(.1, 1.05), progress=None):
    """Orientation of a film from the intensities along the rods (kinematic, known structure).

    The zone axis g1 x g2 is tilted by d (tangent, along row and column) against the beam; also fitted: thickness, camera
    length, tilt map.  All inequivalent indexings of the two-dimensional lattice are tried.  twin: 3 x 3 matrix of a
    twin that covers half of the area.  Returns dict(R, M, thickness, cc, hkl, ...)."""
    from scipy.optimize import least_squares
    lam = cr.wavelength(energy_eV)
    hk = ex.in_plane(inten.hkl, g1, g2).round().astype(int)
    g1, g2 = np.array(g1), np.array(g2)
    z = np.cross(crystal.g(g1), crystal.g(g2))
    ax = int(np.argmax(np.abs(np.cross(g1, g2))))                     # axis of the rods: a*, b* or c*
    e = np.eye(3, dtype=int)[ax]
    ez = crystal.g(e)
    if np.linalg.norm(np.cross(ez, z)) > 1e-3 * np.linalg.norm(ez) * np.linalg.norm(z):
        raise ValueError("the rods have to be along a reciprocal axis perpendicular to g1, g2")
    L, cs = np.arange(-9, 10), np.linalg.norm(ez)
    Y = np.sqrt(np.clip(inten.I, 0, None)) * inten.valid
    G0 = offsets * scale
    r = np.hypot(*G0.T)
    js = np.flatnonzero((r > g_range[0]) & (r < g_range[1]))
    Y, V, t = Y[:, js], inten.valid[:, js], inten.tilts * 1e-3
    m11, m12, m22 = (crystal.g(a) @ crystal.g(b) for a, b in ((g1, g1), (g1, g2), (g2, g2)))
    ops = []                                                           # symmetries of the two-dimensional metric
    for q in itertools.product((-1, 0, 1), repeat=4):
        A = np.array(q).reshape(2, 2)
        M2 = np.array([[m11, m12], [m12, m22]])
        if abs(round(np.linalg.det(A))) == 1 and np.abs(A @ M2 @ A.T - M2).max() < 1e-3 * m11:
            ops.append(A)

    tables = {}

    def table(A, j):
        k = (tuple(A.ravel()), j)
        if k not in tables:
            a = hk[j] @ A
            h = a[0] * g1 + a[1] * g2 + L[:, None] * e
            h = h[cr.lattice_allowed(crystal, h)]
            tables[k] = h @ e, crystal.ug(h, energy_eV)
        return tables[k]

    def curve(p, A, sg):
        th = t @ (sg * (np.array([[0, 1.], [1, 0]]) + p[4:8].reshape(2, 2))).T
        out = np.zeros((len(t), len(js)))
        for c, j in enumerate(js):
            g = G0[j] * (1 + p[3])
            x = -(th @ g) - lam * (g @ g) / 2 - g @ p[:2]               # place on the rod (1/Angstrom)
            l, U = table(A, j)
            out[:, c] = np.abs((U * np.sinc((x[:, None] - l * cs) * p[2])).sum(1) * p[2]) ** 2
        return out

    def model(p, A, sg):
        I = curve(p, A, sg)
        if twin is not None:
            q = p.copy()
            I = .5 * I + .5 * curve(q, np.round(A @ np.asarray(twin)[:2, :2]).astype(int), sg)
        return np.sqrt(I) * V
    cc = lambda m: float((m * Y).sum() / np.sqrt((m * m).sum() * (Y * Y).sum() + 1e-30))
    grid = list(itertools.product(np.linspace(-span, span, n_grid), repeat=2))
    res, full = [], (t, Y, V)
    part = slice(None, None, max(1, len(t) // 250))                    # coarse search with some of the patterns
    t, Y, V = t[part], Y[part], V[part]
    for A in ops:
        for sg in (1, -1):
            for d in grid:
                res.append((cc(model(np.r_[d, thickness, 0, 0, 0, 0, 0], A, sg)), A, sg, d))
        if progress:
            progress(.7 * (len(res) / (2 * len(ops) * len(grid))), "orientation of the film")
    res.sort(key=lambda q: -q[0])
    best, (t, Y, V) = None, full
    for c0, A, sg, d in res[:16]:
        def f(p):
            m = model(p, A, sg)
            k = (m * Y).sum() / (m * m).sum()
            return np.r_[((k * m - Y) / Y.std()).ravel(), p[3:] * 300]
        p = least_squares(f, np.r_[d, thickness, 0, 0, 0, 0, 0], x_scale=[.01, .01, 5, .01, .02, .02, .02, .02],
                          max_nfev=20).x
        # proper orientation: frame vectors of g1, g2 and the film normal
        B = np.linalg.lstsq((hk[js] @ A).astype(float), G0[js] * (1 + p[3]), rcond=None)[0]
        W = np.array([np.r_[B[0], B[0] @ p[:2]], np.r_[B[1], B[1] @ p[:2]],
                      np.r_[-p[:2], 1] / np.sqrt(1 + p[:2] @ p[:2]) * cs])
        C = np.array([crystal.g(g1), crystal.g(g2), ez])
        if np.linalg.det(W) * np.linalg.det(C) < 0:
            continue
        q = cc(model(p, A, sg))
        if best is None or q > best["cc"] + 1e-4:
            u, _, v = np.linalg.svd(C.T @ W)
            best = dict(cc=q, p=p, A=A, sg=sg, R=(u @ v).T, thickness=float(p[2]), camera=float(1 + p[3]),
                        M=sg * (np.array([[0, 1.], [1, 0]]) + p[4:8].reshape(2, 2)))
    if best is None:
        raise ValueError("no orientation of the film found")
    h = hk @ best["A"] @ np.array([g1, g2])
    for i, a in enumerate(h):                                          # an allowed reflection of every rod
        for l in sorted(L, key=abs):
            if cr.lattice_allowed(crystal, np.array([a + l * e]))[0]:
                h[i] = a + l * e
                break
    best["hkl"] = h
    return best


def refine_film(inten, frame, energy_eV, layers=(1, 2, 3, 4, 5, 6, 8), n_patterns=350, g_range=(.1, 1.35),
                progress=None):
    """Tilt map and orientation of a film from the positions of the maxima on the rods, without structure factors.

    Every rod is a sum of maxima at the allowed places l (of the crystal or of a twin rotated by 180 degrees about the
    normal), each with a free height, on a constant background; their common profile is a mixture of sinc^2 of
    `layers` repeats.  The absolute scale of the tilts follows from the bands of +g and -g, which are lambda |g| apart.
    Returns dict(tilts: corrected tilts (mrad), M, offset, R)."""
    from scipy.optimize import least_squares, nnls
    X, n0, K = frame.crystal, frame.normal, 1 / cr.wavelength(energy_eV)
    ax = int(np.argmax([abs(v) for v in frame.surface])) if len(frame.surface) else 2
    e = np.eye(3, dtype=int)[ax]
    cs = float(np.linalg.norm(X.g(e)))
    G = frame.g(inten.hkl)
    gp = G - (G @ n0)[:, None] * n0
    r = np.linalg.norm(gp, axis=1)
    J = [j for j in np.argsort(r) if g_range[0] < r[j] < g_range[1] and inten.valid[:, j].mean() > .2]
    flat = inten.hkl * (1 - e)
    LL = np.arange(-12, 13)
    allowed = {}
    for j in J:
        ok = np.zeros(len(LL), bool)
        for s in (1, -1):
            ok |= cr.lattice_allowed(X, s * flat[j] + LL[:, None] * e)
        allowed[j] = LL[ok]
    step = min([np.diff(v).min() for v in allowed.values() if len(v) > 1] + [1])
    t = inten.tilts
    sel = np.arange(len(t))[:: max(1, len(t) // n_patterns)]
    q = np.array(layers, float) / (max(int(round(_repeat(X, e))), 1) * cs)         # thickness of whole layers

    def place(p, j, tt):
        k = K * cr.directions(tt @ (np.eye(2) + p[2:6].reshape(2, 2)).T + p[:2] * 1e3)
        a, b = k @ n0, 2 * k @ gp[j] + gp[j] @ gp[j]
        return -a + np.sqrt(np.maximum(a * a - b, 0))

    def resid(p, full=False):
        out, num, den = [], 0.0, 0.0
        for j in J:
            i = sel[inten.valid[sel, j]]
            if len(i) < 40:
                continue
            I = inten.I[i, j]
            w = 1 / (.08 * np.abs(I) + .03 * max(np.percentile(I, 99), 1e-9))
            z = place(p, j, t[i])
            ls = allowed[j][(allowed[j] * cs > z.min() - cs) & (allowed[j] * cs < z.max() + cs)]
            A = np.stack([np.ones(len(z))] + [np.sinc((z - l * cs) * T) ** 2 for l in ls for T in q], 1)
            c = nnls(A * w[:, None], I * w)[0]
            d = (A @ c - I)
            num, den = num + np.abs(d).sum(), den + np.abs(I).sum()
            d = d * w
            out.append(d / np.sqrt(1 + (d / 4) ** 2) / np.sqrt(len(i)))
        return (np.concatenate(out), num / den) if full else np.concatenate(out)
    starts = []
    for sc in (-.1, 0, .1, .2):                                        # the recorded tilts may be off by 10 - 20 %
        for a in (-.06, 0, .06):
            p = np.r_[0, 0, sc, -a, a, sc]
            starts.append((float((resid(p) ** 2).sum()), p))
    starts.sort(key=lambda v: v[0])
    best = None
    xs = np.r_[.005, .005, [.02] * 4]
    for i, (_, p) in enumerate(starts[:3]):
        f = least_squares(resid, p, x_scale=xs, diff_step=1e-3, max_nfev=10)
        if best is None or f.cost < best.cost:
            best = f
        if progress:
            progress((i + 1) / 3, "tilt map of the film")
    p = best.x
    M = np.eye(2) + p[2:6].reshape(2, 2)
    return dict(tilts=t @ M.T + p[:2] * 1e3, M=M, offset=p[:2] * 1e3, R=float(resid(p, True)[1]), step=int(step))


def _repeat(crystal, e):
    """Number of layers per cell along e that the lattice centring produces (3 for rhombohedral, hexagonal axes)."""
    l = np.arange(1, 13)
    ok = cr.lattice_allowed(crystal, l[:, None] * e)
    return l[ok][0] if ok.any() else 1


def extract_film(data, crystal, s, progress=None, stop=None):
    """Two-dimensional lattice -> rod intensities -> orientation.  Returns (Intensities, State3D)."""
    from . import pipeline as pl
    z = np.cross(crystal.g(s.g1), crystal.g(s.g2))
    x = crystal.g(s.g1) / np.linalg.norm(crystal.g(s.g1))
    z = z / np.linalg.norm(z)
    flat = cr.Frame(crystal, (0, 0, 1), tuple(s.g1), matrix=np.array([x, np.cross(z, x), z]))
    n = int(np.ceil(s.gmax / min(np.linalg.norm(crystal.g(s.g1)), np.linalg.norm(crystal.g(s.g2))) * 1.3))
    hk = np.array([(i, j) for i in range(-n, n + 1) for j in range(-n, n + 1)])
    h = hk @ np.array([s.g1, s.g2])
    r = np.linalg.norm(crystal.g(h), axis=1)
    h = h[r <= s.gmax][np.argsort(r[r <= s.gmax], kind="stable")]
    es = ExtractSettings(g1=s.g1, g2=s.g2, gmax=s.gmax, beam=s.beam, scale=s.scale, calibrate=False, ring_width=6)
    q, st2 = pl.run(data, flat, es, _part(progress, 0, .7), stop, hkl=h)
    o = orient_film(q, st2.offsets, crystal, s.g1, s.g2, data.energy_eV, s.thickness, s.scale or data.scale,
                    progress=_part(progress, .7, .9))
    st = State3D(centres=st2.centres, offsets=st2.offsets, hkl=o["hkl"], thickness=o["thickness"], tilt_map=o["M"])
    st.scale = float((s.scale or data.scale) * o["camera"])
    st.frame = cr.Frame(crystal, (0, 0, 1), tuple(s.g1), matrix=o["R"], surface=s.surface or tuple(
        np.eye(3, dtype=int)[int(np.argmax(np.abs(np.cross(s.g1, s.g2))))].tolist()))
    a = np.degrees(np.arccos(st.frame.normal[2]))
    st.notes = st2.notes + [f"film tilted by {a:.1f} deg against the beam, thickness about {o['thickness']:.0f} A, camera "
                            f"length x {o['camera']:.3f}, correlation with the kinematic rods {o['cc']:.2f}"]
    q = ex.Intensities(o["hkl"], data.tilts @ o["M"].T, q.I, q.sigma, q.valid, q.bg, q.raw,
                       dict(energy_eV=data.energy_eV, settings=asdict(s), frame=st.frame.to_dict(), rods=True,
                            thickness=o["thickness"], notes=list(st.notes)))
    r = refine_film(q, st.frame, data.energy_eV, progress=_part(progress, .9, 1))
    q.tilts = r["tilts"]
    sv = np.linalg.svd(r["M"])[1]
    st.tilt_map = r["M"] @ st.tilt_map
    st.notes.append(f"tilts corrected with the places of the maxima on the rods: scale {sv[0]:.2f} / {sv[1]:.2f}, offset "
                    f"{r['offset'][0]:.0f}, {r['offset'][1]:.0f} mrad (residual {100 * r['R']:.0f} % with free heights)")
    q.meta["notes"] = list(st.notes)
    st.orientation = o
    return q, st


def run3d(data, crystal, s: Settings3D, progress=None, stop=None, state=None):
    """Raw data -> (Intensities with three-dimensional hkl and tilts in the frame, State3D with the Frame)."""
    if s.mode == "film":
        return extract_film(data, crystal, s, progress, stop)
    st = locate(data, crystal, s, _part(progress, 0, .6), state)
    spot_table(st, crystal, data, s)
    return extract_crystal(data, st, s, _part(progress, .6, 1), stop), st

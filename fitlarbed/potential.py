# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""The potential in real space: L1 regularisation that favours sharply peaked potentials, the L-curve for its weight,
and the potential in 3D (volume, iso-surfaces, projections along any direction by the Fourier slice theorem)."""
from __future__ import annotations

import numpy as np
import torch

from . import crystal as cr

VOLT = 150.4121                    # h^2 / (2 m0 e) in V A^2: V = U * VOLT / gamma


# ---------------------------------------------------------------------------------------------- L1 regularisation
class Sparsity:
    """Mean absolute deviation of the potential from its median, over quasi-random points of the unit cell, in units of
    the rms potential expected from the envelope of |U| (dimensionless, about 0.5 to 1 for a random potential, small for
    sharp atoms on a flat background).  The median stands for the (unknown) mean inner potential, so the penalty is
    smallest for a flat background with few, sharp peaks.  Points in 3D also serve zone-axis (2D) data: there the
    potential is constant along the zone axis, and the points sample its projection uniformly."""

    def __init__(self, hkl, env, device, n=2048, seed=0):
        from scipy.stats import qmc
        f = qmc.Sobol(3, scramble=True, seed=seed).random(n)
        ph = 2 * np.pi * f @ np.asarray(hkl, float).T
        self.E = torch.as_tensor(np.exp(1j * ph), dtype=torch.complex64, device=device)
        self.sigma = float(np.sqrt(2 * np.sum(np.asarray(env, float) ** 2))) or 1.0

    def __call__(self, v):
        """v: structure factors (complex tensor, one of each pair g, -g)."""
        V = 2 * (self.E @ v.to(torch.complex64)).real
        return (V - V.detach().median()).abs().mean() / self.sigma


def corner(misfit, penalty):
    """Index of the corner of the L-curve: largest curvature of (log misfit, log penalty), Menger curvature of three
    neighbouring points.  The two ends cannot be the corner."""
    x, y = np.log(np.maximum(misfit, 1e-30)), np.log(np.maximum(penalty, 1e-30))
    n = len(x)
    if n < 3:
        return int(np.argmin(np.asarray(misfit) * np.asarray(penalty)))
    sx, sy = np.ptp(x) or 1.0, np.ptp(y) or 1.0                          # both axes on the same footing
    x, y = x / sx, y / sy
    best, k = -np.inf, 1
    for i in range(1, n - 1):
        a, b, c = np.array([x[i - 1], y[i - 1]]), np.array([x[i], y[i]]), np.array([x[i + 1], y[i + 1]])
        area2 = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
        d = np.linalg.norm(b - a) * np.linalg.norm(c - b) * np.linalg.norm(c - a)
        kappa = 2 * area2 / d if d > 0 else 0.0
        if kappa > best:                                                 # convex towards the origin: positive
            best, k = kappa, i
    return k


def l_curve(fit, lambdas, epochs, progress=None, stop=None):
    """L-curve of the L1 weight: for every weight in `lambdas`, `epochs` epochs from the same state (the current one of
    `fit`, with a fresh optimiser and step schedule), so that all weights are compared after the same effort.  Returns
    dict(lam, misfit, penalty, R, u, best); afterwards the fit holds the solution at the corner and its weight."""
    lam = np.sort(np.asarray(lambdas, float))
    m = fit.model
    start = {k: v.detach().clone() for k, v in m.named_parameters()}
    e0, h0, n0 = fit.epoch, list(fit.history), fit.o.epochs
    out = dict(lam=lam, misfit=[], penalty=[], R=[], u=[], state=[], history=[])
    for i, w in enumerate(lam):
        with torch.no_grad():
            for k, v in m.named_parameters():
                v.copy_(start[k])
        fit.o.l1, fit.o.epochs, fit.epoch, fit.history = float(w), int(epochs), 0, []
        fit._optimizer()
        fit.run(progress=(lambda q, t, i=i, w=w: progress((i + q) / len(lam), f"L1 weight {w:g}: {t}")) if progress
                else None, stop=stop, every=max(1, epochs // 5))
        with torch.no_grad():
            out["penalty"].append(float(fit.sparsity(m.potentials()[0])))
        out["misfit"].append(fit.evaluate())
        out["R"].append(fit.history[-1][1])
        out["u"].append(m.u())
        out["state"].append({k: v.detach().clone() for k, v in m.named_parameters()})
        out["history"].append(list(fit.history))
        if stop and stop():
            break
    n = len(out["misfit"])
    lam = out["lam"] = lam[:n]
    k = corner(out["misfit"], out["penalty"]) if n else 0
    with torch.no_grad():
        for name, v in m.named_parameters():
            v.copy_((out["state"][k] if n else start)[name])
    fit.o.l1 = float(lam[k]) if n else fit.o.l1
    fit.history = h0 + (out["history"][k] if n else [])
    fit.epoch = len(fit.history)
    fit.o.epochs = max(n0, fit.epoch)
    fit._optimizer()
    for q in ("state", "history"):
        out.pop(q)
    out.update(best=k, misfit=np.array(out["misfit"]), penalty=np.array(out["penalty"]), R=np.array(out["R"]))
    return out


def l_curve_figure(lc):
    from matplotlib.figure import Figure
    f = Figure(figsize=(11, 3.6), layout="constrained")
    a, b = f.subplots(1, 2)
    k = lc["best"]
    a.loglog(lc["misfit"], lc["penalty"], "o-", color="#257de0", ms=5)
    a.loglog(lc["misfit"][k], lc["penalty"][k], "o", ms=12, mfc="none", mec="#f47230", mew=2)
    for m, p, w in zip(lc["misfit"], lc["penalty"], lc["lam"]):
        a.annotate(f"{w:g}", (m, p), textcoords="offset points", xytext=(5, 4), fontsize=8)
    a.set(xlabel="misfit (chi2)", ylabel="L1 of the potential (rel.)", title=f"L-curve: corner at L1 weight {lc['lam'][k]:g}")
    x = np.where(lc["lam"] > 0, lc["lam"], np.nan)
    b.semilogx(x, 100 * lc["R"], "o-", color="#257de0")
    b.axvline(lc["lam"][k] if lc["lam"][k] > 0 else np.nan, color="#f47230")
    b.set(xlabel="L1 weight", ylabel="R (%)", title="R against the weight")
    for q in (a, b):
        q.spines[["top", "right"]].set_visible(False)
    return f


# ---------------------------------------------------------------------------------------------- the potential in 3D
def zone_frame(frame):
    """The frame of the nominal zone axis: a measured orientation (frame.matrix, 3D lattices) is slightly off the zone
    axis, which would weaken the reflections of the zero-order Laue zone in a projection."""
    if getattr(frame, "matrix", None) is None:
        return frame
    try:
        return cr.Frame(frame.crystal, tuple(frame.zone), tuple(frame.gx))
    except (ValueError, TypeError):
        return frame


def is_3d(hkl, frame, tol=1e-3):
    """True if the reflections reach beyond the zero-order Laue zone (the structure factors describe a volume)."""
    return bool(len(hkl)) and float(np.abs(zone_frame(frame).g(hkl)[:, 2]).max()) > tol


def view_axes(frame, tilt_x, tilt_y):
    """Rows e1, e2, n in crystal Cartesian axes: the frame turned by tilt_x about its x axis, then by tilt_y about its
    y axis (degrees).  n is the viewing (projection) direction; at 0, 0 the zone axis."""
    a, b = np.radians(tilt_x), np.radians(tilt_y)
    rx = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    ry = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]])
    R = ry @ rx                                                          # columns: turned frame axes, in frame coords
    return R.T @ zone_frame(frame).axes


def volume(u, hkl, crystal, energy_eV, n=None):
    """Potential (V) on a grid of fractional coordinates of the unit cell, by FFT: array (N1, N2, N3)."""
    hkl = np.asarray(hkl, int)
    if n is None:
        n = [int(np.clip(4 * np.abs(hkl[:, i]).max() + 2, 12, 72)) if len(hkl) else 12 for i in range(3)]
    A = np.zeros(n, complex)
    idx = tuple((hkl % np.array(n)).T)
    np.add.at(A, idx, u)
    np.add.at(A, tuple((-hkl % np.array(n)).T), np.conj(u))
    V = np.fft.ifftn(A).real * np.prod(n)
    return V * VOLT / cr.gamma(energy_eV)


def projection(u, hkl, frame, energy_eV, tilt_x=0.0, tilt_y=0.0, slab=30.0, n=200, cells=1.5):
    """Projected potential along the turned direction n (Fourier slice theorem): the mean over a slab of thickness `slab`
    (Angstrom) centred at the origin keeps every U_g with the weight sinc(g.n slab); for slab -> infinity only the
    plane g.n = 0.  Returns (x, y in Angstrom along e1, e2, map in V)."""
    e = view_axes(frame, tilt_x, tilt_y)
    g = cr_g(frame, hkl) @ e.T                                           # components along e1, e2, n
    w = np.sinc(g[:, 2] * slab) if slab > 0 else (np.abs(g[:, 2]) < 1e-6).astype(float)
    c = frame.crystal
    ext = cells * max(np.linalg.norm(c.cell @ zone_frame(frame).axes[:2].T, axis=1))
    x = np.linspace(0, ext, n)
    e1, e2 = np.exp(2j * np.pi * np.outer(x, g[:, 0])), np.exp(2j * np.pi * np.outer(x, g[:, 1]))
    v = 2 * ((e1 * (u * w)) @ e2.T).real
    return x, x, v * VOLT / cr.gamma(energy_eV)


def cr_g(frame, hkl):
    """g vectors in crystal Cartesian axes."""
    return frame.crystal.g(hkl)


def isosurface(V, crystal, axes, level, cells=1):
    """Triangles (vertices in the coordinates of `axes`, faces) of the iso-surface V = level, over cells^3 unit cells."""
    from skimage.measure import marching_cubes
    T = np.tile(V, (cells,) * 3)
    T = np.pad(T, ((0, 1),) * 3, mode="wrap")                           # closes surfaces at the cell boundary
    step = max(1, int(np.ceil(max(T.shape) / 90)))
    vert, faces, _n, _v = marching_cubes(T, level, step_size=step, allow_degenerate=False)
    frac = vert / np.array(V.shape)
    return frac @ crystal.cell @ axes.T, faces


def figure3d(u, hkl, frame, energy_eV, tilt_x=0.0, tilt_y=0.0, slab=30.0, level=0.5, cells=1, V=None):
    """Iso-surface of the potential and its projection, both seen along the same turned direction."""
    from matplotlib.figure import Figure
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.colors import LightSource
    c = frame.crystal
    V = volume(u, hkl, c, energy_eV) if V is None else V
    e = view_axes(frame, tilt_x, tilt_y)
    f = Figure(figsize=(12, 5.2), layout="constrained")
    ax = f.add_subplot(1, 2, 1, projection="3d")
    med = float(np.median(V))
    lev = med + level * (V.max() - med)
    try:
        vert, faces = isosurface(V, c, e, lev, cells)
        tri = vert[faces]
        nrm = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        nrm /= np.maximum(np.linalg.norm(nrm, axis=1, keepdims=True), 1e-12)
        shade = LightSource(azdeg=315, altdeg=45).shade_normals(nrm)
        col = np.array([0.15, 0.49, 0.88])[None] * (0.35 + 0.65 * shade[:, None])
        ax.add_collection3d(Poly3DCollection(tri, facecolors=np.c_[col, np.ones(len(col))], edgecolor="none"))
    except (ValueError, RuntimeError, ImportError) as ex:
        ax.text2D(0.05, 0.5, f"no iso-surface: {ex}", transform=ax.transAxes)
    corners = np.array([[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)], float) * cells
    p = corners @ c.cell @ e.T
    for i in range(8):
        for j in range(i + 1, 8):
            if np.abs(corners[i] - corners[j]).sum() == cells:          # edges of the (super)cell
                ax.plot(*p[[i, j]].T, color="#9c9c9c", lw=0.8)
    lo, hi = p.min(0), p.max(0)
    r = (hi - lo).max() / 2
    mid = (hi + lo) / 2
    ax.set(xlim=(mid[0] - r, mid[0] + r), ylim=(mid[1] - r, mid[1] + r), zlim=(mid[2] - r, mid[2] + r))
    ax.set_box_aspect((1, 1, 1))
    ax.set_proj_type("persp", focal_length=0.4)
    ax.view_init(elev=90, azim=-90)                                      # looking along -n: e1 right, e2 up
    ax.set_axis_off()
    ax.set_title(f"Iso-surface at {lev:.0f} V ({100 * level:.0f} % from median to maximum)", fontsize=10)
    b = f.add_subplot(1, 2, 2)
    x, y, m = projection(u, hkl, frame, energy_eV, tilt_x, tilt_y, slab)
    im = b.imshow(m.T, origin="lower", extent=(0, x[-1], 0, y[-1]), cmap="gray")
    f.colorbar(im, ax=b, label="V", shrink=.8)
    zone = e[2] @ c.rec                                                  # direction in units of a, b, c
    zone = zone / np.abs(zone).max()
    b.set(xlabel="along e1 (Å)", ylabel="along e2 (Å)",
          title=f"Projection along [{zone[0]:.2f} {zone[1]:.2f} {zone[2]:.2f}], slab {slab:g} Å")
    return f

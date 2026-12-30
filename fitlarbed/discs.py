# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""LARBED discs (intensity of a reflection against the beam tilt): smooth interpolation on a grid finer than the tilts,
and the whole pattern, every disc at the place of its reflection g, as a figure for publications."""
from __future__ import annotations

import io

import numpy as np

from . import crystal as cr


def refined_tilts(fit, tilts=None):
    """Beam tilts (mrad, crystal frame) as refined by a fit: tilt map, offset, tilt of single frames and the map of the
    local crystal tilt; the tilts of the data if the fit has none of these."""
    import torch
    m = getattr(fit, "model", None)
    t = np.asarray(tilts if tilts is not None else fit.inten.tilts, float)
    if m is None or not all(hasattr(m, a) for a in ("t_tilts", "tmap", "offset", "dtilt", "t_mid")):
        return t
    with torch.no_grad():
        q = m.t_tilts + (m.t_tilts - m.t_mid) @ m.tmap.T + m.offset + m.dtilt
        if "tilt" in getattr(m.opt, "field", ()) and hasattr(m, "f_B"):
            q = q + m.f_B @ m.field_tilt
    return q.cpu().numpy().astype(float)


class Interpolator:
    """Values given at the beam tilts of a scan, on a regular grid that is finer than the tilts (Clough-Tocher: smooth,
    C1).  Grid points farther than `reach` times the tilt step from the next tilt (outside the scan, holes) are NaN."""

    def __init__(self, tilts, step=None, reach=1.2):
        from scipy.spatial import Delaunay, cKDTree
        self.t = np.asarray(tilts, float)
        self.tree = cKDTree(self.t)
        self.step = float(np.median(self.tree.query(self.t, k=2)[0][:, 1])) if step is None else step
        self.reach = reach * self.step
        self.tri = Delaunay(self.t)
        self.centre = (self.t.min(0) + self.t.max(0)) / 2
        self.radius = float(np.linalg.norm(self.t - self.centre, axis=1).max())

    def grid(self, n=160):
        """(x, y) axes of an n x n grid over the scan (mrad)."""
        lo, hi = self.t.min(0), self.t.max(0)
        h = (hi - lo).max() / 2 + self.step / 2
        c = self.centre
        return np.linspace(c[0] - h, c[0] + h, n), np.linspace(c[1] - h, c[1] + h, n)

    def __call__(self, values, n=160):
        """values: (tilts,) or (tilts, k) with NaN where not measured.  Returns x, y, maps (k, n, n), index [k, iy, ix]."""
        from scipy.interpolate import CloughTocher2DInterpolator
        from scipy.spatial import Delaunay
        v = np.asarray(values, float)
        one = v.ndim == 1
        v = v[:, None] if one else v
        x, y = self.grid(n)
        X, Y = np.meshgrid(x, y)
        P = np.c_[X.ravel(), Y.ravel()]
        far = self.tree.query(P)[0] > self.reach
        out = np.full((v.shape[1], n * n), np.nan)
        ok = np.isfinite(v)
        same = [j for j in range(v.shape[1]) if ok[:, j].all()]
        if same:
            out[same] = CloughTocher2DInterpolator(self.tri, v[:, same])(P).T
        near = self.tree.query(P)[1]
        for j in range(v.shape[1]):                                       # reflections with gaps: their own triangles
            k = ok[:, j]
            if j in same or k.sum() < 4:
                continue
            try:
                out[j] = CloughTocher2DInterpolator(Delaunay(self.t[k]), v[k, j])(P)
            except Exception:  # noqa: BLE001 (degenerate)
                continue
            out[j, ~k[near]] = np.nan                                      # not measured there
        out[:, far] = np.nan
        out = out.reshape(-1, n, n)
        return x, y, (out[0] if one else out)


def _norm(scale, vmin, vmax):
    from matplotlib.colors import LogNorm, Normalize
    if scale == "log":
        return LogNorm(vmin=max(vmin, vmax * 1e-6), vmax=vmax)
    return Normalize(vmin=vmin, vmax=vmax)


def default_range(I, hkl, scale):
    """(min, max) that show the diffracted beams: the direct beam saturates, as in the usual display."""
    d = np.asarray(I, float)[:, np.asarray(hkl).any(1)]
    d = d[np.isfinite(d)]
    if not len(d):
        return 0.0, 1.0
    hi = float(np.quantile(d, .999))
    return (hi * 1e-3 if scale == "log" else 0.0), hi


def pattern_figure(I, tilts, hkl, frame, energy_eV, gmax=1.0, scale="linear", vmin=None, vmax=None, n=160, size=9.0,
                   title="", interp=None, cmap="magma", label="intensity (arb. u.)"):
    """The whole LARBED pattern: the disc of every reflection with |g| <= gmax (in the plane of the pattern) at λg, its
    intensity against the beam tilt on a fine grid.  The tilts are in the crystal frame, like g, so Bragg lines run normal
    to g.  The discs are magnified (they would be far smaller than the distances of the spots); the figure states both
    scales: the diameter of a disc in mrad of tilt, and λ|g| of the nearest spot."""
    from matplotlib.figure import Figure
    hkl = np.asarray(hkl)
    I = np.asarray(I, float)
    lam = cr.wavelength(energy_eV)
    g = frame.g(hkl)
    gxy = g[:, :2]
    glen = np.linalg.norm(gxy, axis=1)
    sel = np.flatnonzero((glen <= gmax + 1e-9) & np.isfinite(I).any(0))
    if not len(sel):
        raise ValueError("no measured reflection with |g| up to %g 1/Å" % gmax)
    pos = gxy[sel] * lam * 1e3                                           # scattering angle, mrad
    if len(sel) > 1:
        from scipy.spatial import cKDTree
        d = cKDTree(pos).query(pos, k=2)[0][:, 1]
        dmin = float(np.min(d[d > 1e-9])) if (d > 1e-9).any() else 1.0
    else:
        dmin = 1.0
    ip = interp or Interpolator(tilts)
    x, y, maps = ip(I[:, sel], n)
    if vmin is None or vmax is None:
        a, b = default_range(I[:, sel], hkl[sel], scale)
        vmin, vmax = (a if vmin is None else vmin), (b if vmax is None else vmax)
    if vmax <= vmin:
        raise ValueError("max must be larger than min")
    R = 0.47 * dmin                                                      # disc radius in the figure (mrad of λg)
    mag = R / ip.radius                                                  # magnification of the discs
    hx, hy = (x - ip.centre[0]) * mag, (y - ip.centre[1]) * mag
    f = Figure(figsize=(size, size * .9), layout="constrained", facecolor="white")
    ax = f.add_subplot()
    ax.set_facecolor("black")
    norm = _norm(scale, vmin, vmax)
    im = None
    for k, (p, m) in enumerate(zip(pos, maps)):
        m = np.where(np.isfinite(m), np.clip(m, norm.vmin if scale == "log" else -np.inf, None), np.nan)
        im = ax.imshow(np.ma.masked_invalid(m), origin="lower", extent=(p[0] + hx[0], p[0] + hx[-1], p[1] + hy[0],
                                                                         p[1] + hy[-1]),
                       cmap=cmap, norm=norm, interpolation="bilinear")
    lo = pos.min(0) - np.array([1.1, 1.45]) * R
    hi = pos.max(0) + np.array([1.1, 1.45]) * R
    ax.set(xlim=(lo[0], hi[0]), ylim=(lo[1], hi[1]), aspect="equal", xticks=[], yticks=[])
    # ---- scales: diameter of a disc (tilt) and distance from the origin to the nearest spot (λ|g|)
    fs = max(8, size * 1.1)
    arrow = dict(arrowstyle="<->", color="white", lw=1.2, shrinkA=0, shrinkB=0)
    gl = glen[sel]
    if len(pos) > 1:                                                     # two neighbouring spots of the lowest row
        from scipy.spatial.distance import pdist, squareform
        D = squareform(pdist(pos))
        pairs = [(a, b) for a in range(len(pos)) for b in range(len(pos)) if a != b and abs(D[a, b] - dmin) < .02 * dmin
                 and pos[a, 0] < pos[b, 0] - 1e-9]
        if pairs:
            a, b = min(pairs, key=lambda p: (pos[p[0], 1] + pos[p[1], 1], pos[p[0], 0]))
            y = min(pos[a, 1], pos[b, 1]) - 1.12 * R
            pa, pb = np.array([pos[a, 0], y]), np.array([pos[b, 0], y])
            ax.annotate("", pa, pb, arrowprops=arrow)
            for e in (a, b):
                ax.plot([pos[e, 0]] * 2, [pos[e, 1], y], color="white", lw=.6, ls=":")
            dg = g[sel[b], :2] - g[sel[a], :2]
            dh = hkl[sel[b]] - hkl[sel[a]]
            ax.text(*((pa + pb) / 2 - np.array([0, .04 * R])), f"λ|g| = {D[a, b]:.1f} mrad   (|g| = "
                    f"{np.linalg.norm(dg):.3f} 1/Å, {' '.join(map(str, dh))})", color="white", ha="center", va="top",
                    fontsize=fs * .75)
    top = pos[np.lexsort((pos[:, 0], -pos[:, 1]))[0]]                   # highest disc, the left one of them
    c = top + np.array([-R, 1.08 * R])
    ax.annotate("", c, c + np.array([2 * R, 0]), arrowprops=arrow)
    ax.text(c[0] + R, c[1] + .04 * R, f"disc: {2 * ip.radius:.1f} mrad of beam tilt", color="white", ha="center",
            va="bottom", fontsize=fs * .75)
    for k, p in enumerate(pos):
        ax.text(p[0] + R * .72, p[1] + R * .72, " ".join(map(str, hkl[sel][k])), color="#cccccc", ha="center",
                va="center", fontsize=fs * .7)
    cb = f.colorbar(im, ax=ax, shrink=.85, pad=.01)
    cb.set_label(label + (", log scale" if scale == "log" else ""), fontsize=fs)
    if title:
        ax.set_title(title, fontsize=fs)
    return f


def figure_bytes(fig, fmt="png", dpi=300):
    b = io.BytesIO()
    fig.savefig(b, format=fmt, dpi=dpi)
    return b.getvalue()

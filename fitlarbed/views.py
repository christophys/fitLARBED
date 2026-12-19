# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Which beams does the model include?  The reciprocal lattice with the Ewald sphere from the side and from above (after
the display of QEDA), with strong, weak and neglected reflections."""
from __future__ import annotations

import numpy as np

from scipy.spatial import cKDTree

from . import crystal as cr
from .model import beam_limits, excitation, measured_strength, same_spot, select_beams, twin_rotations

STRONG, WEAK, OUT, INK = "#257de0", "#f47230", "#b4b4b4", "#333333"


def lattice_points(frame, gmax, depth):
    """Allowed reflections with a transverse length <= gmax and |g_z| <= depth."""
    c = frame.crystal
    r = np.hypot(gmax, depth)
    n = [int(np.ceil(r * np.linalg.norm(c.cell[i]))) for i in range(3)]
    h = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
    g = frame.g(h)
    h = h[(np.hypot(g[:, 0], g[:, 1]) <= gmax) & (np.abs(g[:, 2]) <= depth)]
    return h[cr.lattice_allowed(c, h)]


def beams_at(frame, opt, tilts, inten=None, hkl=None, depth=None):
    """Reflections around the Ewald sphere and their role: dict(hkl, g, s (tilts, n), role (n): 2 strong, 1 weak, 0 out;
    the largest role over the tilts, limits)."""
    tilts = np.atleast_2d(tilts)
    K = 1 / cr.wavelength(opt.energy_eV)
    h = lattice_points(frame, 1.12 * opt.gmax, depth) if hkl is None else hkl
    s = excitation(frame, h, tilts, K)
    g = frame.g(h)
    zone = np.abs(h @ np.asarray(frame.zone, float)) < .5
    inside = (np.linalg.norm(g, axis=1) <= opt.gmax) & (opt.laue | zone)       # 2D models: zero-order Laue zone only
    role, lim, r = np.zeros(len(h), int), np.zeros((2, len(h))), None
    if inten is not None:
        j = same_spot(frame, inten.hkl, h, opt.rods)
        r = np.where(j >= 0, measured_strength(inten, tilts)[:, j], np.nan)
    if getattr(opt, "kind", "beams") == "layers":                               # whole rods (h k), all coupled exactly
        n = frame.normal
        role[np.linalg.norm(g - (g @ n)[:, None] * n, axis=1) <= opt.gmax] = 2
    elif inside.any():
        hs = h[inside]
        lim_ = beam_limits(frame, hs, opt)
        role_ = np.zeros(len(hs), int)
        for D in twin_rotations(frame, opt.twins):
            sD = excitation(frame, hs, tilts, K, D)
            q = r[:, inside] if r is not None and np.allclose(D, np.eye(3)) else np.full(sD.shape, np.nan)
            if np.allclose(D, np.eye(3)):
                st, wk = select_beams(frame, hs, sD, opt, q)
                role_ = np.maximum(role_, np.where(st, 2, np.where(wk, 1, 0)).max(0))
        role[inside] = role_
        if lim_ is not None:
            lim[:, inside] = lim_
    return dict(hkl=h, g=g, s=s, role=role, limits=lim, strength=r, tilts=tilts)


def shortest_direction(frame, opt):
    """Direction (degrees, -90 ... 90) of the shortest reflections in the pattern: a cut along it meets many of them."""
    nf = frame.normal if opt.rods else np.array([0, 0, 1.0])
    g = frame.g(lattice_points(frame, opt.gmax, .4 * opt.gmax if opt.rods else .02))
    p = (g - np.multiply.outer(g @ nf / nf[2], nf))[:, :2]
    m = np.hypot(*p.T)
    if not (m > .02).any():
        return 0.0
    p, m = p[m > .02], m[m > .02]
    p = p[m < m.min() + 1e-3]
    p = p[np.lexsort((-p[:, 1].round(4), -p[:, 0].round(4)))[0]]
    return float((np.degrees(np.arctan2(p[1], p[0])) + 90) % 180 - 90)


def ewald_figure(frame, opt, scan, shown=None, inten=None, azimuth=None, slab=None):
    """scan: all beam tilts (mrad); shown: index of one pattern, None: the whole scan.  azimuth: direction in the pattern
    (degrees from the x axis) of the vertical cut seen from the side; None: along the shortest reflections."""
    from matplotlib.figure import Figure
    from matplotlib.lines import Line2D
    K, scan = 1 / cr.wavelength(opt.energy_eV), np.atleast_2d(scan)
    mid = scan.mean(0)
    one = scan[shown] if shown is not None else mid
    nf = frame.normal if opt.rods else np.array([0, 0, 1.0])     # members of a rod count as one place in the pattern
    foot = lambda g: g - np.multiply.outer(g @ nf / nf[2], nf)
    if azimuth is None:
        azimuth = shortest_direction(frame, opt)
    u = np.array([np.cos(np.radians(azimuth)), np.sin(np.radians(azimuth))])
    v = np.array([-u[1], u[0]])
    G = 1.12 * opt.gmax
    q = np.linspace(-G, G, 400)

    def sphere(t, x, y=0.0):
        """Height of the Ewald sphere for the beam tilt t (mrad) above the place x u + y v."""
        k = K * cr.directions(t)[0]
        p = k[:2] + np.multiply.outer(x, u) + np.multiply.outer(y, v)
        return np.sqrt(K * K - (p ** 2).sum(-1)) - k[2]
    along = (scan - mid) @ u
    ends = scan[[along.argmin(), along.argmax()]]
    lo = np.min([sphere(t, q) for t in (*ends, one)], 0)
    hi = np.max([sphere(t, q) for t in (*ends, one)], 0)
    n0 = abs(opt.s_weak) if opt.selection != "coupling" else .02
    depth = max(abs(lo.min()), abs(hi.max())) + max(2 * n0, .03)
    some = scan if len(scan) <= 160 else scan[np.linspace(0, len(scan) - 1, 160).astype(int)]
    b = beams_at(frame, opt, some if shown is None else one, inten, depth=depth)
    g, role = b["g"], b["role"]
    f = Figure(figsize=(14, 6.4 if inten is None else 9.6), layout="constrained")
    top = f.subfigures(1, 1) if inten is None else f.subfigures(2, 1, height_ratios=[1.5, 1])
    a, rest = (top, None) if inten is None else (top[0], top[1])
    side, plan = a.subplots(1, 2, width_ratios=[1.75, 1])

    # ---- from the side
    base = foot(g)[:, :2]
    x, y = g[:, :2] @ u, base @ v
    slab = slab or .03
    cut = np.abs(y) <= slab
    layers = getattr(opt, "kind", "beams") == "layers"
    z0 = sphere(one, q)
    if not layers and opt.selection != "data":
        i = cut & (b["limits"][1] > 0)
        for k, c, al in ((1, WEAK, .16), (0, STRONG, .22)):
            if i.any():
                xx, o = np.unique(x[i].round(6), return_index=True)
                w = np.interp(q, xx, b["limits"][k][i][o])
                w = np.where(np.abs(q) <= opt.gmax, w, np.nan)
                if shown is None:
                    side.fill_between(q, lo - w, hi + w, color=c, alpha=al, lw=0)
                else:
                    side.fill_between(q, z0 - w, z0 + w, color=c, alpha=al, lw=0)
    side.plot(q, z0, color=INK, lw=1.6)
    for t in ends:
        side.plot(q, sphere(t, q), color=INK, lw=1, ls=":")
    if layers:                                                  # rods along the normal of the film
        for p in np.unique(foot(g[cut & (role > 0)]).round(5), axis=0):
            e = np.array([-2 * depth, 2 * depth])
            side.plot(p[:2] @ u + e * (nf[:2] @ u) / nf[2], p[2] + e, color=STRONG, lw=1, alpha=.5)
    big = 26 if cut.sum() < 400 else 12

    def dots(ax, X, Y, sel):
        for k in (0, 1, 2):
            m = sel & (role == k)
            ax.scatter(X[m], Y[m], s=big if k else big * .55, lw=.8 if k == 0 else .5, zorder=2 + k,
                       facecolor={0: "none", 1: WEAK, 2: STRONG}[k], edgecolor={0: OUT, 1: "w", 2: "w"}[k])
    dots(side, x, g[:, 2], cut)
    side.set(xlim=(-G, G), ylim=(-depth, depth), ylabel="along the zone axis (1/Å)",
             xlabel=f"in the pattern, {azimuth:.0f}° from the x axis (1/Å)")
    side.set_title("Ewald sphere from the side (height stretched)", fontsize=11)
    h = [Line2D([], [], marker="o", ls="", color=STRONG, label="strong: coupled exactly"),
         Line2D([], [], marker="o", ls="", color=WEAK, label="weak: perturbation"),
         Line2D([], [], marker="o", ls="", mfc="none", color=OUT, label="not included"),
         Line2D([], [], color=INK, lw=1.6, label="Ewald sphere, " + ("centre of the scan" if shown is None else
                                                                  "this pattern")),
         Line2D([], [], color=INK, lw=1, ls=":", label="at the ends of the scan")]
    if layers:
        h = [h[0], *h[2:]]
        h[0].set_label("rods, coupled exactly")
    a.legend(handles=h, loc="outside lower center", ncol=5, frameon=False, fontsize=9.5)

    # ---- from above: the reflection of every spot that matters most
    key = np.array([min(i) for i in cKDTree(base).query_ball_point(base, 2e-3)])          # spot of each reflection
    best = np.lexsort((np.abs(b["s"]).min(0), -role, key))
    first = best[np.unique(key[best], return_index=True)[1]]
    sel = np.zeros(len(g), bool)
    sel[first] = True
    sel &= (role > 0) | (np.abs(b["s"]).min(0) < max(4 * n0, .03))
    phi = np.linspace(0, 2 * np.pi, 200)
    plan.plot(opt.gmax * np.cos(phi), opt.gmax * np.sin(phi), color=INK, lw=1, ls="-.")
    if shown is not None:                                       # zero-order Laue circle: s_g = 0
        c, r = -K * cr.directions(one)[0, :2], K * np.hypot(*cr.directions(one)[0, :2])
        plan.plot(c[0] + r * np.cos(phi), c[1] + r * np.sin(phi), color=INK, lw=1.2)
    dots(plan, g[:, 0], g[:, 1], sel)
    for sg in (-1, 1):
        plan.plot(G * u[0] * q / G + sg * slab * v[0], G * u[1] * q / G + sg * slab * v[1], color=OUT, lw=.7)
    plan.set(xlim=(-G, G), ylim=(-G, G), aspect="equal", xlabel="x in the pattern (1/Å)", ylabel="y (1/Å)")
    plan.set_title("From above; grey lines: the cut on the left", fontsize=11)

    # ---- how strong are they in the data
    if rest is not None:
        p, w = rest.subplots(1, 2, width_ratios=[1.75, 1])
        r = b["strength"]
        use = np.isfinite(r) & b["hkl"].any(1)[None]
        cat = np.zeros(r.shape, int) + (2 if layers else 0)
        if not layers:
            ins = (np.linalg.norm(g, axis=1) <= opt.gmax) & (opt.laue | (np.abs(b["hkl"] @ np.asarray(
                frame.zone, float)) < .5))
            if ins.any():
                st, wk = select_beams(frame, b["hkl"][ins], b["s"][:, ins], opt, r[:, ins])
                cat[:, ins] = np.where(st, 2, np.where(wk, 1, 0))
        if opt.rods:                                            # a rod's intensity belongs to its reflection next to it
            k2 = np.abs(b["s"])
            for i in range(len(r)):
                o = np.lexsort((k2[i], key))
                m = np.zeros(len(g), bool)
                m[o[np.unique(key[o], return_index=True)[1]]] = True
                use[i] &= m
        i, j = np.nonzero(use)
        if len(i) > 12000:
            k = np.random.default_rng(0).choice(len(i), 12000, replace=False)
            i, j = i[k], j[k]
        S, V, C = np.abs(b["s"][i, j]), np.clip(r[i, j], 3e-5, 2), cat[i, j]
        for k, c, l in ((0, OUT, 1), (1, WEAK, 2), (2, STRONG, 3)):
            p.scatter(np.maximum(S[C == k], 1e-5), V[C == k], s=9 if len(i) > 1500 else 20, color=c, lw=0, alpha=.6, zorder=l)
        if opt.selection == "data" and not layers:
            for val, c in ((opt.i_strong, STRONG), (opt.i_weak, WEAK)):
                p.axhline(val, color=c, lw=1.2, ls="--")
        elif opt.selection == "excitation" and not layers:
            for val, c in ((opt.s_strong, STRONG), (opt.s_weak, WEAK)):
                if val > 0:
                    p.axvline(val, color=c, lw=1.2, ls="--")
        p.set(xscale="log", yscale="log", xlabel="distance from the Ewald sphere |s| (1/Å)", xlim=(1e-4, None),
              ylabel="measured intensity (relative)")
        p.set_title("Measured strength of the beams" + (" in this pattern" if shown is not None else ", whole scan"),
                    fontsize=11)
        tot = V.sum() or 1
        n = [(C == k).sum() / len(b["tilts"]) for k in (2, 1, 0)]
        bars = [100 * V[C == k].sum() / tot for k in (2, 1, 0)]
        w.barh([2, 1, 0], bars, color=[STRONG, WEAK, OUT], height=.55)
        for yy, val in zip((2, 1, 0), bars):
            w.text(val + 1.5, yy, f"{val:.1f} %", va="center", fontsize=10)
        w.set_yticks([2, 1, 0], ["strong", "weak", "not included"])
        w.set(xlim=(0, 118), xlabel="share of the measured diffracted intensity (%)")
        w.set_title("What each group carries", fontsize=11)
        for q_ in (p, w):
            q_.spines[["top", "right"]].set_visible(False)
    return f


def beam_counts(frame, opt, scan, inten=None):
    """Mean numbers of strong and weak beams per pattern (fast: without setting up the model)."""
    t = scan if len(scan) <= 60 else scan[np.linspace(0, len(scan) - 1, 60).astype(int)]
    n = np.zeros(2)
    for x in t:
        b = beams_at(frame, opt, x, inten, depth=None, hkl=cr.reflections_3d(frame, opt.gmax, x, .1, opt.energy_eV)
                     if opt.laue else cr.reflections(frame, opt.gmax))
        n += [(b["role"] == 2).sum(), (b["role"] == 1).sum()]
    return n / len(t)

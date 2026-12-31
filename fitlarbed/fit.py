# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Refinement of structure factors, thickness and orientation against extracted LARBED intensities."""
from __future__ import annotations

import json
import os
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch

from . import crystal as cr
from .files import load_npz, replace
from .model import LarbedModel, ModelOptions


@dataclass
class FitOptions:
    epochs: int = 400
    lr: float = 0.02                  # step of U_g relative to the expected |U_g| at this |g|
    lr_geometry: float = 0.01         # step of ln(thickness), spread; tilt offset in units of 0.1 mrad * 10
    batch: int = 0                    # patterns per step (0: all; smaller = stochastic, faster per epoch)
    thickness_from_data: bool = False # start thickness from the kinematic rocking curves (20 - 2000 A), for all starts
    subset: float = 1.0               # fraction of the patterns (tilts) fitted; < 1: a random subset, drawn anew every
    subset_every: int = 5             # ... so many epochs, other subsets for other seeds (the misfit reported: all)
    scale: str = "global"             # or "pattern": one intensity scale per pattern
    rel_error: float = 0.05           # error model: sigma^2 + (rel_error I)^2 + (floor I_max)^2
    floor: float = 1e-4
    g_data: float = 0.0               # only reflections with |g| <= g_data are compared (0: all)
    s_data: float = 0.0               # only |s_g| <= s_data (0: all)
    use_000: bool = False             # compare the direct beam, too (not if it is saturated)
    prior: float = 1e-3               # weight of sum |U/U_expected|^2 (Wilson prior)
    start: str = "kinematic"          # structure | disturbed (by up to 40 %) | kinematic |
                                      # patterson (kinematic, zero phases) | random |
                                      # triplet (phases from three-beam interference, triplet.py; beam model) |
                                      # triplet_first (seed 0: triplet, seed 1: near_zero, further seeds: kinematic) |
                                      # near_zero (kinematic magnitudes, phases random within +-0.01 rad)
    refine_thickness: bool = True
    refine_offset: bool = True
    refine_tilt_map: bool = False     # 2 x 2 map of the tilts (rotation, scales, shear)
    frame_tilt: float = 0.0           # > 0: tilt of every frame refined, prior sigma in mrad
    seed: int = 0
    background: bool = False          # a constant added to every reflection (diffuse and multiply scattered intensity
                                      # inside the aperture), fitted, relative to the largest intensity
    field_smooth: float = 1.0         # penalty of the curvature of the maps (model option field), in units of the
                                      # data misfit for a kink of 10 mrad, or 1 in ln(share), per control point
    robust: float = 0.0               # > 0: Geman-McClure limit in units of sigma
    refine_convergence: bool = False  # semi-angle of the illumination (model option convergence > 0 is the start)
    kinematic_weight: float = 0.0     # fraction of the epochs in which weakly dynamical intensities weigh more
                                      # (weights 1 / max_h C2, G. Kornilov), sliding to uniform
    kinematic_fixed: bool = True      # the 1 / C2 weights during all epochs (as in Kornilov's larbed-ann; with squares
                                      # times the variance weights); kinematic_weight > 0 lets them slide to uniform instead
    loss: str = "squares"             # squares: weighted squares with 1 / (sigma^2 + (rel I)^2 + floor^2) |
                                      # poisson: Poisson deviance 2 W [b I_P - I_E + I_E log(I_E / (b I_P))] (Kornilov),
                                      # W = the 1 / C2 weights (else 1), b = sum W I_E / sum W I_P
    l1: float = 0.0                   # weight of the L1 norm of the potential in real space (potential.Sparsity): favours
                                      # sharp peaks on a flat background; choose it with the L-curve (potential.l_curve)
    flip_every: int = 0               # potential flipping (flipping.py) every so many epochs (0: off)
    flip_until: float = 0.6           # ... during this fraction of the epochs; then the data alone
    flip_k: float = 1.0               # threshold delta = k sigma(V)
    flip_weight: float = 1.0          # weight of the flipped potential, relative to the median data curvature
    flip_cycles: int = 20             # flip -> combine cycles per step (phase extension from the data-fixed reflections)
    flip_band: bool = False           # band flipping (only -delta < V < delta)


def kinematic_start(model, I, use, rng, centro):
    """|U_g| from the summed intensities (two-beam proportionality), scaled to the expected magnitudes; random phases
    (signs for centrosymmetric crystals); reflections without data: expected magnitude times 0.3."""
    s = np.abs(model.excitation())
    w = use & (s < 0.01)
    k = np.maximum(np.where(w, I, 0).sum(0) / np.maximum(w.sum(0), 1), 0) ** .5
    seen = w.sum(0) >= 3
    look = {tuple(h): i for i, h in enumerate(model.uhkl)}
    mag = np.full((len(model.uhkl), 2), np.nan)
    for j in np.flatnonzero(seen):
        h = tuple(model.hkl[j])
        for sgn, hh in enumerate((h, tuple(-np.array(h)))):
            if hh in look:
                mag[look[hh], sgn] = k[j]
    m = np.nanmean(np.where(np.isnan(mag).all(1, keepdims=True), 0, mag), 1)
    has = ~np.isnan(mag).all(1)
    if has.any():
        m = m * np.sqrt((model.env[has] ** 2).sum() / (m[has] ** 2).sum())
    m = np.where(has, m, 0.3 * model.env)
    ph = rng.integers(0, 2, len(m)) * np.pi if centro else rng.uniform(0, 2 * np.pi, len(m))
    return m * np.exp(1j * ph)


def second_order(model, thickness, chunk=64):
    """Strength of multiple scattering (patterns, reflections): the largest coefficient C2 of the second-order terms
    U_(g-h) U_h in the expansion of the diffracted amplitude, over all intermediate beams h.

    C2 = |T^2 exp[0, T a_h, T a_g]| (second divided difference, a = A_gg, T = i pi t / K_n).  G. Kornilov weights the
    intensities in larbed-ann with 1 / C2 (option expCoeff): intensities far from the Bragg condition, which are
    nearly kinematic, then guide the fit.  Neglected reflections get NaN."""
    s = model.excitation() * 2 * model.K                        # A_gg
    k = cr.directions(model.tilts) @ model.normal.cpu().numpy()
    cat, out = model.category(), np.full(s.shape, np.nan)
    for p in range(len(s)):
        j = np.flatnonzero(cat[p])
        x = 1j * np.pi * thickness / (model.K * k[p]) * s[p, j]
        e = np.exp(x)

        def first(a, ea):                                      # exp[0, a]
            small = np.abs(a) < 1e-4
            return np.where(small, 1 + a / 2, (ea - 1) / np.where(small, 1, a))
        f0 = first(x, e)
        d = x[:, None] - x[None]
        near = np.abs(d) < 1e-4
        with np.errstate(all="ignore"):
            c = (f0[:, None] - f0[None]) / np.where(near, 1, d)
            z = np.where(np.abs(x) < 1e-4, 1, x)
            same = np.where(np.abs(x) < 1e-4, .5, (e * (x - 1) + 1) / z ** 2)
        c = np.where(near, (same[:, None] + same[None]) / 2, c)
        out[p, j] = np.abs(c).max(0)
    return out * (np.pi * thickness / model.K) ** 2


def align_origin(u, ref, hkl, zone):
    """Remove the arbitrary origin (and, for non-centrosymmetric fits, nothing else): returns u exp(2 pi i h.r) with
    the in-plane shift r that maximises Re sum ref* u, and its correlation with ref."""
    H = np.asarray(hkl, float)
    ax = [i for i in range(3) if np.ptp(H[:, i]) > 0][:2]
    if len(ax) < 2:
        ax = [0, 1]
    c = np.conj(ref) * u
    n = [int(4 * np.abs(H[:, a]).max() + 8) for a in ax]
    x, y = np.arange(n[0]) / n[0], np.arange(n[1]) / n[1]
    E1, E2 = np.exp(2j * np.pi * np.outer(x, H[:, ax[0]])), np.exp(2j * np.pi * np.outer(y, H[:, ax[1]]))
    S = ((E1 * c) @ E2.T).real
    i, j = np.unravel_index(S.argmax(), S.shape)
    from scipy.optimize import minimize
    f = lambda p: -(c * np.exp(2j * np.pi * (H[:, ax[0]] * p[0] + H[:, ax[1]] * p[1]))).real.sum()
    p = minimize(f, [x[i], y[j]], method="Nelder-Mead", options=dict(xatol=1e-6, fatol=1e-12)).x
    v = u * np.exp(2j * np.pi * (H[:, ax[0]] * p[0] + H[:, ax[1]] * p[1]))
    return v, float((np.conj(ref) * v).real.sum() / np.sqrt((abs(ref) ** 2).sum() * (abs(v) ** 2).sum() + 1e-30))


def compare(u, ref, hkl, frame, edges=(0.0, 0.3, 0.5, 0.7, 1.0, 1.4, 2.0, 3.0)):
    """Errors per shell of |g| after alignment of the origin: list of dict(lo, hi, n, R, cc)."""
    v, cc = align_origin(u, ref, hkl, frame.zone)
    g = np.linalg.norm(frame.g(hkl), axis=1)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (g > lo) & (g <= hi) & (abs(ref) > 1e-9)
        if m.any():
            a, b = v[m], ref[m]
            rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), R=float(abs(a - b).sum() / abs(b).sum()),
                             cc=float((a * b.conj()).real.sum() / np.sqrt((abs(a) ** 2).sum() * (abs(b) ** 2).sum()
                                                                        + 1e-30))))
    return rows, v, cc


class Fit:
    """Fit of a :class:`model.LarbedModel` to intensities (:class:`extract.Intensities`)."""

    def __init__(self, frame, inten, mopt: ModelOptions, fopt: FitOptions, thickness, device=None, selection_data=None):
        self.frame, self.o, self.inten = frame, fopt, inten
        self.model = LarbedModel(frame, inten.tilts, mopt, device=device, thickness=thickness,
                                 data=selection_data or inten)
        m, dev = self.model, self.model.dev
        look = {tuple(h): j for j, h in enumerate(inten.hkl)}
        col = np.array([look.get(tuple(h), -1) for h in m.hkl])
        cat = m.category()
        if mopt.rods:                                        # one comparison per rod, at its first reflection
            n = frame.normal
            tr = lambda h: (lambda g: g - (g @ n)[:, None] * n)(frame.g(h))
            from scipy.spatial import cKDTree
            d, j = cKDTree(tr(inten.hkl)).query(tr(m.hkl))
            first = np.zeros(len(m.hkl), bool)
            first[np.unique(m.rod, return_index=True)[1]] = True
            col = np.where((d < 2e-3) & first, j, -1)
            best = np.zeros((len(m.tilts), m.rod.max() + 1), cat.dtype)
            np.maximum.at(best.T, m.rod, cat.T)
            cat = best[:, m.rod]
        self.col = col
        I = np.where(col >= 0, inten.I[:, col], 0.0)
        sg = np.where(col >= 0, inten.sigma[:, col], 1.0)
        use = np.where(col >= 0, inten.valid[:, col], False) & (cat > 0) & np.isfinite(I) & np.isfinite(sg)
        if not fopt.use_000:
            use[:, 0] = False
        g = np.linalg.norm(frame.g(m.hkl) - (frame.g(m.hkl) @ frame.normal)[:, None] * frame.normal
                           if mopt.rods else frame.g(m.hkl), axis=1)
        if fopt.g_data:
            use &= g <= fopt.g_data
        if fopt.s_data:
            use &= np.abs(m.excitation()) <= fopt.s_data
        if not use.any():
            raise ValueError("no measured reflection can be compared with the model")
        self.norm = float(np.quantile(I[use], 0.9999))
        I, sg = I / self.norm, sg / self.norm
        w = use / (sg ** 2 + (fopt.rel_error * I) ** 2 + fopt.floor ** 2)
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.I, self.w, self.use, self.n_obs = f(I), f(w), use, int(use.sum())
        if fopt.loss not in ("squares", "poisson"):
            raise ValueError(f"unknown loss {fopt.loss}")
        self.wp = f(use.astype(float))                                    # weights of the Poisson deviance
        self.kin_raw = None
        self.log_bg = torch.nn.Parameter(torch.full((len(m.hkl),), -7.0, device=dev), requires_grad=fopt.background)
        self.kin = None
        self.I_np = I
        self.thickness_estimate = None
        if fopt.thickness_from_data:
            from .triplet import kinematic
            t_k, _, info = kinematic(self, np.geomspace(20.0, 2000.0, 400))
            self.thickness_estimate = dict(thickness=t_k, error=info["error"], single=info["single"], edge=info["edge"])
            if not info["edge"]:
                m.log_t.data = torch.tensor(float(np.log(t_k)), device=m.dev)
        if fopt.kinematic_weight > 0 or fopt.kinematic_fixed:
            c2 = second_order(m, self.mean_thickness())
            if mopt.rods:                                    # smallest value of the rod's reflections
                q = np.full((len(c2), m.rod.max() + 1), np.inf)
                np.minimum.at(q.T, m.rod, np.where(np.isfinite(c2), c2, np.inf).T)
                c2 = q[:, m.rod]
            k = np.where(use & np.isfinite(c2), 1 / np.maximum(c2, 1e-12), 0)
            lim = np.quantile(k[use], 0.99)
            k = np.minimum(k, lim)
            self.kin = f(k * (w * use).sum() / max((w * k).sum(), 1e-30))        # same total weight
            self.kin_raw = f(k / max(k[use].max(), 1e-30))                        # W = W* / max W* (Kornilov)
        self.I_np, self.epoch, self.s, self.history = I, 0, None, []
        rng = np.random.default_rng(fopt.seed)
        self.subset_rng, self.subset_now = np.random.default_rng([fopt.seed, 4242]), None
        kind = fopt.start
        if kind == "triplet_first":
            kind = {0: "triplet", 1: "near_zero"}.get(fopt.seed, "kinematic")
        if kind == "structure":
            u0 = frame.crystal.ug(m.uhkl, mopt.energy_eV)
        elif kind == "near_zero":
            u0 = np.abs(kinematic_start(m, I, use, rng, mopt.centro))
            if not mopt.centro:
                u0 = u0 * np.exp(1j * rng.uniform(-0.01, 0.01, len(u0)))
        elif kind in ("kinematic", "patterson"):
            u0 = kinematic_start(m, I, use, rng, mopt.centro)
            if kind == "patterson":
                u0 = np.abs(u0) + 0j
        elif kind == "triplet":
            from .triplet import TripletOptions, triplet_start
            u0 = kinematic_start(m, I, use, rng, mopt.centro)
            self.set_u(u0)
            try:
                r = triplet_start(self, TripletOptions(seed=fopt.seed))
            except ValueError as e:                  # twins or rods: not (yet) possible
                if fopt.start != "triplet_first":
                    raise
                self.triplet = dict(skipped=str(e))
            else:
                u0, self.triplet = r["u"][0], {k: r[k] for k in ("gain", "lam", "Q", "H", "thickness")}
                m.log_t.data = torch.tensor(float(np.log(r["thickness"])), device=m.dev)
        elif kind == "disturbed":
            u0 = frame.crystal.ug(m.uhkl, mopt.energy_eV) * rng.uniform(.6, 1.4, len(m.uhkl))
        else:
            ph = rng.integers(0, 2, len(m.env)) * np.pi if mopt.centro else rng.uniform(0, 2 * np.pi, len(m.env))
            u0 = m.env * np.exp(1j * ph)
        self.set_u(u0)
        self.u_start = u0.copy()
        self._optimizer()

    def set_u(self, u):
        q = np.c_[(u / self.model.env).real, (u / self.model.env).imag]
        self.model.x.data = torch.as_tensor(q, dtype=torch.float32, device=self.model.dev)

    def _optimizer(self):
        m, o = self.model, self.o
        m.log_t.requires_grad_(o.refine_thickness and m.t_nodes is None)
        m.log_w.requires_grad_(o.refine_thickness and m.t_nodes is not None)
        m.offset.requires_grad_(o.refine_offset)
        m.dtilt.requires_grad_(o.frame_tilt > 0)
        m.tmap.requires_grad_(o.refine_tilt_map)
        m.twin_logit.requires_grad_(len(m.D) > 1)
        m.log_conv.requires_grad_(o.refine_convergence and m.opt.convergence > 0)
        gr = [dict(params=[p for p in (m.x, m.xa) if p.requires_grad], lr=o.lr),
              dict(params=[p for p in (m.log_t, m.log_spread) if p.requires_grad], lr=o.lr_geometry * 0.2),
              dict(params=[p for p in (m.log_w,) if p.requires_grad], lr=o.lr_geometry * 5),
              dict(params=[p for p in (m.kappa, m.offset) if p.requires_grad], lr=o.lr_geometry),
              dict(params=[p for p in (m.dtilt,) if p.requires_grad], lr=o.lr_geometry),
              dict(params=[p for p in (m.twin_logit,) if p.requires_grad], lr=o.lr_geometry * 5),
              dict(params=[p for p in (self.log_bg,) if p.requires_grad], lr=0.1),
              dict(params=[p for p in (m.bend,) if p.requires_grad], lr=o.lr_geometry * 5),
              dict(params=[p for p in (m.field_bend,) if p.requires_grad], lr=o.lr_geometry * 5),
              dict(params=[p for p in (m.field_tilt,) if p.requires_grad], lr=o.lr_geometry * 10),
              dict(params=[p for p in (m.field_thick, m.field_twin) if p.requires_grad], lr=o.lr_geometry * 2),
              dict(params=[p for p in (m.log_conv,) if p.requires_grad], lr=o.lr_geometry * 2),
              dict(params=[p for p in (m.tmap,) if p.requires_grad], lr=o.lr_geometry * 0.1)]
        self.opt = torch.optim.Adam([g for g in gr if g["params"]])
        self.lr0 = [g["lr"] for g in self.opt.param_groups]

    def kin_blend(self):
        """Share of the 1 / C2 weights now (1 at the start, 0 at the end of the kinematic epochs)."""
        if self.kin is None:
            return 0.0
        if self.o.kinematic_weight <= 0:                      # kinematic_fixed alone: in all epochs
            return 1.0
        return 1.0 - min(1.0, self.epoch / max(self.o.kinematic_weight * self.o.epochs, 1e-9))

    def weights_now(self, p=None):
        """Weights of the misfit terms now (patterns p): squares: 1 / variance times the C2 share; poisson: W."""
        p = slice(None) if p is None else p
        w = self.wp[p] if self.o.loss == "poisson" else self.w[p]
        a = self.kin_blend()
        if a > 0:
            k = (self.kin_raw if self.o.loss == "poisson" else self.kin)[p]
            w = w * (a * k + (1 - a))
        return w

    def scale_sums(self, Im, p):
        w = self.weights_now(p)
        if self.o.loss == "poisson":
            return (w * self.I[p]).sum(), (w * Im).sum()
        return (w * self.I[p] * Im).sum(), (w * Im * Im).sum()

    def _misfit(self, p, sums):
        """Sum of weighted squares (or Poisson deviances) of the patterns p with the current scale."""
        Im, Io, w = self.model.intensities(p), self.I[p], self.weights_now(p)
        if self.o.background:
            Io = Io - torch.exp(self.log_bg)[None]
        if self.o.loss == "poisson":
            if self.o.scale == "pattern":
                s = ((w * Io).sum(1) / (w * Im).sum(1).clamp_min(1e-20))[:, None]
            else:
                with torch.no_grad():
                    sums[0] += float((w * Io).sum())
                    sums[1] += float((w * Im).sum())
                s = self.s if self.s else sums[0] / max(sums[1], 1e-20)
            mu, y = (s * Im).clamp_min(1e-8), Io.clamp_min(0)
            d = 2 * w * (mu - y + y * torch.log(y.clamp_min(1e-12) / mu))
            with torch.no_grad():
                sums[2] += float(((Io - s * Im).abs() * (w > 0)).sum())
                sums[3] += float((self.I[p] * (w > 0)).sum())
            return d.sum()
        if self.o.scale == "pattern":
            s = ((w * Io * Im).sum(1) / (w * Im * Im).sum(1).clamp_min(1e-20))[:, None]
        else:
            with torch.no_grad():
                sums[0] += float((w * Io * Im).sum())
                sums[1] += float((w * Im * Im).sum())
            s = self.s if self.s else sums[0] / max(sums[1], 1e-20)
        d2 = w * (Io - s * Im) ** 2
        if self.o.robust > 0:
            d2 = d2 / (1 + d2 / self.o.robust ** 2)
        with torch.no_grad():
            sums[2] += float(((Io - s * Im).abs() * (w > 0)).sum())
            sums[3] += float((self.I[p] * (w > 0)).sum())
        return d2.sum()

    def patterns(self):
        """The patterns fitted in this epoch: all, or the current random subset (o.subset < 1)."""
        o, P = self.o, len(self.I)
        if not 0 < o.subset < 1:
            return None
        if self.subset_now is None or self.epoch % max(o.subset_every, 1) == 0:
            n = max(1, int(round(o.subset * P)))
            self.subset_now = np.sort(self.subset_rng.choice(P, n, replace=False))
        return self.subset_now

    def step_epoch(self, rng):
        o, P = self.o, len(self.I)
        sub = self.patterns()
        if sub is None:
            order = rng.permutation(P) if o.batch else self.model.order
        else:
            order = rng.permutation(sub) if o.batch else self.model.order[np.isin(self.model.order, sub)]
        Ps = len(order)
        size = o.batch or Ps
        total, sums = 0.0, [0.0] * 4
        f = 0.5 * (1 + np.cos(np.pi * min(1.0, self.epoch / max(o.epochs, 1)))) * 0.95 + 0.05
        warm = min(1.0, (self.epoch + 1) / 10)
        for g, l in zip(self.opt.param_groups, self.lr0):
            g["lr"] = float(l * f * warm)
        for a in range(0, Ps, size):
            b = order[a:a + size]
            self.opt.zero_grad()
            self.model.bend_shift = float(rng.uniform(-.5, .5)) if len(self.model.opt.bend) else 0.0
            for c in range(0, len(b), self.model.opt.chunk):
                q = np.sort(b[c:c + self.model.opt.chunk]) if o.batch else b[c:c + self.model.opt.chunk]
                L = self._misfit(q, sums) / self.n_obs * (P / len(b))
                L.backward()
                total += float(L.detach()) * len(b) / Ps
            if o.prior > 0:
                (o.prior * (self.model.x ** 2).sum(1).mean()).backward()
            if o.l1 > 0:
                (o.l1 * self.sparsity(self.model.potentials()[0])).backward()
            if o.frame_tilt > 0:
                (((self.model.dtilt / o.frame_tilt) ** 2).sum() / self.n_obs).backward()
            if self.model.opt.field:
                (o.field_smooth * self._roughness()).backward()
            self.opt.step()
        self.model.bend_shift = 0.0
        if o.scale == "global":
            self.s = sums[0] / max(sums[1], 1e-20)
        self.epoch += 1
        self.history.append([total, sums[2] / max(sums[3], 1e-20), self.mean_thickness(),
                             *self.model.offset.detach().cpu().tolist(), float(self.model.kappa.detach())])
        return total

    @property
    def sparsity(self):
        """L1 measure of the potential (potential.Sparsity), made when first needed."""
        if getattr(self, "_sparsity", None) is None:
            from .potential import Sparsity
            self._sparsity = Sparsity(self.model.uhkl, self.model.env, self.model.dev)
        return self._sparsity

    def _roughness(self):
        m, r = self.model, 0.0
        for f, unit in ((m.field_tilt, 10.0), (m.field_thick, 1.0), (m.field_twin, 1.0), (m.field_bend, 10.0)):
            if f.requires_grad:
                r = r + ((m.f_D @ f / unit) ** 2).sum() + 1e-2 * ((f / (3 * unit)) ** 2).sum()
        return r / len(m.f_B.T) * 1e-1

    def evaluate(self, patterns=None):
        """Misfit of the same patterns every time, without changing anything (comparison of starts)."""
        P, chunk = len(self.I), self.model.opt.chunk
        p = np.arange(0, P, max(1, P // 250)) if patterns is None else np.asarray(patterns)
        kin, self.kin, sums = self.kin, None, [0.0] * 4
        try:
            with torch.no_grad():
                if self.o.scale != "pattern" and not self.s:
                    Im = torch.cat([self.model.intensities(p[c:c + chunk]) for c in range(0, len(p), chunk)])
                    a, b = self.scale_sums(Im, p)
                    self.s = float(a / b.clamp_min(1e-20))
                t = sum(float(self._misfit(p[c:c + chunk], sums)) for c in range(0, len(p), chunk))
        finally:
            self.kin = kin
        return t / max(1, int(self.use[p].sum()))

    def forget(self):
        """Start the averages of the optimiser for the structure factors anew (after a jump)."""
        for q in (self.model.x, getattr(self.model, "xa", None)):
            self.opt.state.pop(q, None)

    def mean_thickness(self):
        if "thickness" in self.model.opt.field:
            return float(self.model.local()["thickness"].mean())
        with torch.no_grad():
            t, w = self.model.thicknesses()
            return float((t * w).sum())

    def run(self, epochs=None, progress=None, stop=None, every=10, checkpoint=None, seconds=None,
            hook=None):
        """Epochs until o.epochs (or `epochs` more); checkpoint: file written every minute and at the end;
        hook(fit): called after every epoch (particle swarm)."""
        rng = np.random.default_rng([self.o.seed, self.epoch])
        end = self.o.epochs if epochs is None else self.epoch + epochs
        t0 = tc = time.time()
        while self.epoch < end:
            self.step_epoch(rng)
            if not np.isfinite(self.history[-1][0]):
                raise FloatingPointError("the misfit is not finite: use a smaller step (lr)")
            if self.o.flip_every > 0:
                from .flipping import maybe_flip
                maybe_flip(self)
            if hook:
                hook(self)
            if progress and (self.epoch % every == 0 or self.epoch == end):
                progress(self.epoch / end, "epoch %d: chi2 %.3f, R %.1f %%, t %.1f A" % (
                    self.epoch, self.history[-1][0], 100 * self.history[-1][1], self.history[-1][2]))
            if checkpoint and time.time() - tc > 60:
                self.save(checkpoint)
                tc = time.time()
            if stop and stop():
                break
            if seconds and time.time() - t0 > seconds:
                break
        if checkpoint:
            self.save(checkpoint)
        return self

    # ------------------------------------------------------------------ results
    def on_data(self, common=False):
        """Fitted intensities in the layout and on the scale of the data (patterns, reflections); NaN: not modelled.
        common: one intensity scale for all patterns, also if the fit has one per pattern (smooth maps)."""
        bg = np.exp(self.log_bg.detach().cpu().numpy())[None] if self.o.background else 0.0
        Im, w, Io = self.model.simulate(), self.w.cpu().numpy(), self.I_np - bg
        s = ((w * Io * Im).sum(1) / np.maximum((w * Im * Im).sum(1), 1e-20))[:, None] if self.o.scale == "pattern" else \
            (self.s or 1.0)
        if common and self.o.scale == "pattern":
            s = float((w * Io * Im).sum() / max((w * Im * Im).sum(), 1e-20))
        M = np.full(self.inten.I.shape, np.nan)
        j = np.flatnonzero(self.col >= 0)
        M[:, self.col[j]] = ((Im * s + bg) * self.norm)[:, j]
        return M

    def weights_on_data(self):
        """The weights of the misfit terms now (squares: 1 / variance times the share of the 1 / C2 weights; poisson:
        W) in the layout of the data, normalised to their largest value; NaN: not compared."""
        with torch.no_grad():
            w = self.weights_now().cpu().numpy()
        M = np.full(self.inten.I.shape, np.nan)
        j = np.flatnonzero(self.col >= 0)
        M[:, self.col[j]] = np.where(w[:, j] > 0, w[:, j], np.nan)
        return M / np.nanmax(M) if np.isfinite(M).any() else M

    def result(self):
        m = self.model
        rows = None
        ref = self.frame.crystal.ug(m.uhkl, m.opt.energy_eV)
        rows, v, cc = compare(m.u(), ref, m.uhkl, self.frame)
        with torch.no_grad():
            va = m.potentials()[1].cpu().numpy()
            th = m.thicknesses()
        return dict(u=m.u(), u_aligned=v, u_absorptive=va, u_start=self.u_start, u_model=ref, hkl=m.uhkl, shells=rows,
                    cc=cc, history=np.array(self.history), thickness=self.mean_thickness(),
                    thickness_nodes=th[0].cpu().numpy(), thickness_shares=th[1].cpu().numpy(),
                    spread=float(torch.exp(m.log_spread.detach())) if m.opt.thickness_points > 1 else 0.0,
                    offset=m.offset.detach().cpu().numpy(), dtilt=m.dtilt.detach().cpu().numpy(), tmap=m.tmap.detach().cpu().numpy(),
                    **({"local_" + k: v for k, v in m.local().items()} if m.opt.field else {}),
                    convergence=float(torch.exp(m.log_conv.detach())) if m.opt.convergence > 0 else 0.0,
                    background=np.exp(self.log_bg.detach().cpu().numpy()) * self.norm if self.o.background else 0.0,
                    bend=m.bend.detach().cpu().numpy(), twin_shares=m.shares().detach().cpu().numpy(), kappa=float(m.kappa.detach()), scale=float(self.s or 0) * self.norm, n_obs=self.n_obs)

    def save(self, path):
        r = self.result()
        meta = {k: r.pop(k) for k in ("shells", "cc", "thickness", "spread", "kappa", "scale", "convergence",
                                      "n_obs")}
        meta.update(epoch=self.epoch, model=asdict(self.model.opt), fit=asdict(self.o),
                    crystal=self.frame.crystal.to_dict(), zone=list(map(float, self.frame.zone)),
                    gx=list(map(float, self.frame.gx)), frame=self.frame.to_dict(), norm=self.norm, s=self.s)
        st = {"p_" + k: v.detach().cpu().numpy() for k, v in self.model.named_parameters()}
        st["p_log_bg"] = self.log_bg.detach().cpu().numpy()
        tmp = str(path) + ".part.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), **r, **st)
        replace(tmp, path)
        torch.save(self.opt.state_dict(), str(path) + ".opt")

    def restore(self, path):
        """Continue from a checkpoint written by save (same data and options)."""
        z = load_npz(path)
        meta = json.loads(str(z["meta"]))
        if z["hkl"].shape != self.model.uhkl.shape or (z["hkl"] != self.model.uhkl).any():
            raise ValueError("the checkpoint belongs to another set of reflections")
        for k, v in self.model.named_parameters():
            v.data = torch.as_tensor(z["p_" + k], dtype=v.dtype, device=v.device).reshape(v.shape)
        if "p_log_bg" in z:
            self.log_bg.data = torch.as_tensor(z["p_log_bg"], dtype=self.log_bg.dtype, device=self.log_bg.device)
        self.epoch, self.s, self.history = meta["epoch"], meta["s"], z["history"].tolist()
        if os.path.exists(str(path) + ".opt"):
            self.opt.load_state_dict(torch.load(str(path) + ".opt", map_location=self.model.dev, weights_only=True))
        return self


def make_fit(frame, inten, mopt, fopt, thickness, device=None, **film):
    """Fit with the beam model or the layer model (option kind); film: file, progress, stop for the layer model."""
    if mopt.kind == "layers":
        from .layers import LayerFit
        return LayerFit(frame, inten, mopt, fopt, thickness, device, **film)
    return Fit(frame, inten, mopt, fopt, thickness, device)


def thickness_scan(frame, inten, mopt, fopt, values, device=None, n_patterns=60, progress=None):
    """Misfit of the known structure for several thicknesses (start value of the fit): (values, R factors)."""
    rng = np.random.default_rng(0)
    p = np.sort(rng.choice(len(inten.tilts), min(n_patterns, len(inten.tilts)), replace=False))
    from .extract import Intensities
    sub = Intensities(inten.hkl, inten.tilts[p], inten.I[p], inten.sigma[p], inten.valid[p])
    f = Fit(frame, sub, mopt, FitOptions(**{**asdict(fopt), "start": "structure"}), values[0], device, inten)
    out = []
    for i, t in enumerate(values):
        f.model.log_t.data.fill_(float(np.log(t)))
        Im = f.model.simulate() * f.use
        w, Io = f.w.cpu().numpy(), f.I_np * f.use
        s = (w * Io * Im).sum() / (w * Im * Im).sum() if fopt.scale == "global" else \
            ((w * Io * Im).sum(1) / np.maximum((w * Im * Im).sum(1), 1e-20))[:, None]
        out.append(abs(Io - s * Im).sum() / Io.sum())
        if progress:
            progress((i + 1) / len(values), f"thickness {t:.0f} A")
    return np.asarray(values), np.array(out)

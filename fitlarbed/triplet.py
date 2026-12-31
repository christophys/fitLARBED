# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Phases from three-beam interference: a start for the fit (triplet start) and jumps out of a local minimum.

Expansion (Koch & Spence, J. Phys. A 36, 803 (2003); Koch, Ultramicroscopy 247, 113701 (2023)).  The amplitude of beam
g at the exit surface, psi = exp(T A) e_0 with T = i pi t / K_n, is a sum over scattering paths

    psi_g = T exp[0, x_g] U_g  +  T^2 sum_h exp[0, x_h, x_g] U_(g-h) U_h  +  ...,      x = T A_gg,

(exp[...]: divided differences of the exponential), so that to third order in U

    I_g = c1 |U_g|^2 + 2 Re sum_h c1* c2_h U_g* U_(g-h) U_h,          c1 = T exp[0, x_g], c2_h = T^2 exp[0, x_h, x_g].

The phase of every term is the triplet invariant Phi = phi_h + phi_(g-h) - phi_g.

Steps of the triplet start:

1. Thickness and |U_g| from the kinematic rocking curves |c1|^2 |U_g|^2 (Koch 2023, step 1): for each trial thickness
   one linear regression per disc, unweighted, intensities with |s_g| < 0.03 1/A; the thickness error from a bootstrap
   over the reflections.
2. For every measured intensity j (pattern, disc) the strongest paths h, ranked by |c2_h U_(g-h) U_h|.
3. Calibration against the full model (Hopkins et al., bioRxiv 2026.12.21.775898, "sweep factor"): the Bloch-wave
   intensities for several random phase sets and their inverses are regressed on the path sums x_j(phi),
   I_j = b_j + a_j x_j.  b_j is the intensity without phase information (two-beam extinction and everything else that
   averages out), a_j the factor of the interference, and the correlation r_j^2 says how far the three-beam picture
   holds for this intensity -- a measure of how dynamical it is, like C2 against C1.  It weights the intensity in the
   score.
4. Score (Hopkins et al.): the residuals of the data from s m_g b_j, with one multiplier m_g per disc profiled out, are
   projected onto the predicted interference, Q(phi) = sum_j f_j a_j x_j(phi) = Re sum_t W_t exp(i Phi_t), with all paths
   of the same phase sum Phi_t combined.  Q is the slope at zero of the improvement 2 lambda Q - lambda^2 H of the
   weighted squares when a fraction lambda of the interference is added.
5. Simulated annealing of the phases on Q, many starts at once, reflections taken in by their coupling (the strongest
   quarter first); the starts are ranked by the improvement max_lambda (2 lambda Q - lambda^2 H), lambda <= 1.
6. The best are refined with the full model (Fit).

Re-linearisation (relinearise): around the current solution of a fit the Bloch-wave intensities are expanded in the same
paths, I(phi) ~ I(phi0) + a_j (x_j(phi) - x_j(phi0)), with a_j again regressed on Bloch-wave intensities, now for small
random changes of the phases.  The phases are annealed on the exact weighted squares of this surrogate; then the fit
continues with the full model, and a jump is kept only if the misfit is lower."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TripletOptions:
    max_paths: int = 34              # intermediate beams per intensity
    sets: int = 8                    # random phase sets for the calibration (each with its inverse)
    starts: int = 64                 # annealing runs (in parallel)
    sweeps: tuple = (300, 60, 60)    # sweeps for the strongest quarter, half, all of the reflections
    greedy: int = 10                 # sweeps at zero temperature at the end of each stage
    keep: int = 4                    # starts handed to the fit
    kinematic: bool = True           # thickness and |U_g| from the kinematic rocking curves (else: those of the fit)
    thicknesses: tuple = ()          # trial thicknesses for step 1 (Angstrom; (): 0.25 ... 3 times the fit's)
    calibrated: bool = True          # weight r_j^2 of the calibration in the score
    seed: int = 0


# ---------------------------------------------------------------------------------------------- expansion coefficients
def _first(x):
    """exp[0, x] = (e^x - 1) / x."""
    small = np.abs(x) < 1e-4
    return np.where(small, 1 + x / 2 + x * x / 6, (np.exp(x) - 1) / np.where(small, 1, x))


def _same(x):
    """exp[0, x, x] = (e^x (x - 1) + 1) / x^2."""
    small = np.abs(x) < 1e-3
    z = np.where(small, 1, x)
    return np.where(small, .5 + x / 3 + x * x / 8, (np.exp(x) * (x - 1) + 1) / z ** 2)


def _second(xh, xg):
    """exp[0, x_h, x_g] for all pairs (h along the last axis)."""
    fh, fg = _first(xh), _first(xg)
    d = xh[None, :] - xg[:, None]
    near = np.abs(d) < 1e-4
    with np.errstate(all="ignore"):
        c = (fh[None, :] - fg[:, None]) / np.where(near, 1, d)
    return np.where(near, (_same(xh)[None, :] + _same(xg)[:, None]) / 2, c)


def geometry(model, thickness):
    """T = i pi t / K_n (patterns) and A_gg (patterns, reflections) of the main domain at the fitted tilts."""
    with torch.no_grad():
        p = torch.arange(len(model.tilts), device=model.dev)
        k = model.directions(p)
        a = -(2 * model.K * k @ model.g.T) - (model.g ** 2).sum(1)
        kn = model.K * (k @ model.normal)
    return 1j * np.pi * thickness / kn.cpu().numpy(), a.cpu().numpy()


def beams(model, p):
    s, w = model.strong[p], model.weak[p]
    b = np.r_[s[s >= 0], w[w >= 0]]
    return b[b != 0]


def kinematic(fit, thicknesses=None, s_max=0.03, boot=200, seed=0):
    """Step 1: thickness and |U_g| from the kinematic rocking curves I = A_g |c1|^2 (|c1|^2 ~ sin^2(pi t s) / (pi s)^2),
    one amplitude per reflection and one thickness for all, fitted to the single intensities with |s_g| < s_max
    (unweighted squares: the weights of the fit, and the 1 / C2 weights, would favour the tails, where dynamical and
    diffuse scattering broaden the curves and the crystal looks thinner).
    Returns (thickness, |U| of the unique reflections or NaN, info) with info: misfit per trial thickness (table), the
    error from a bootstrap over the reflections (error), the thicknesses of the single reflections (single: median,
    16 % and 84 % quantiles) and whether the result lies at the edge of the trial range (edge).  The scale of |U| is set
    by the expected magnitudes (as in fit.kinematic_start)."""
    m, y, use = fit.model, fit.I_np, fit.use.copy()
    use[:, 0] = False
    if thicknesses is None or len(thicknesses) == 0:
        thicknesses = fit.mean_thickness() * np.geomspace(.25, 3.0, 400)
    ts = np.asarray(thicknesses, float)
    s = np.abs(m.excitation())
    use &= s < s_max
    ref = np.flatnonzero(use.sum(0) >= 8)
    S = np.zeros((len(ts), len(ref)))
    U2 = np.zeros((len(ts), y.shape[1]))
    for i, t in enumerate(ts):
        T, a = geometry(m, t)
        c1 = np.abs(T[:, None] * _first(T[:, None] * a)) ** 2                   # (patterns, reflections)
        ww = use.astype(float)
        num, den = (ww * y * c1).sum(0), (ww * c1 * c1).sum(0)
        u2 = np.where(den > 0, num / np.maximum(den, 1e-300), 0).clip(0)
        U2[i] = u2
        S[i] = (ww * (y - u2 * c1) ** 2).sum(0)[ref]
    tot = S.sum(1)
    k = int(tot.argmin())

    def refine(c, k):                                         # parabola through the three lowest points
        if 0 < k < len(ts) - 1:
            x, f = np.log(ts[k - 1:k + 2]), c[k - 1:k + 2]
            d = f[0] - 2 * f[1] + f[2]
            if d > 0:
                return float(np.exp(x[1] + (x[1] - x[0]) * (f[0] - f[2]) / (2 * d)))
        return float(ts[k])

    t = refine(tot, k)
    rng = np.random.default_rng(seed)
    bs = [refine(c, int(c.argmin())) for c in (S[:, rng.integers(0, len(ref), len(ref))].sum(1) for _ in range(boot))]
    single = np.array([refine(S[:, j], int(S[:, j].argmin())) for j in range(len(ref))])
    info = dict(table=np.c_[ts, tot / max(tot.min(), 1e-300)], error=float(np.std(bs)) if len(ref) > 1 else np.nan,
                single=tuple(np.percentile(single, [50, 16, 84])) if len(ref) else (np.nan,) * 3,
                edge=k in (0, len(ts) - 1), reflections=len(ref))
    u2 = U2[k]
    seen = (use.sum(0) >= 3) & (u2 > 0)
    look = {tuple(h): i for i, h in enumerate(m.uhkl)}
    mag = np.full((len(m.uhkl), 2), np.nan)
    for j in np.flatnonzero(seen):
        h = tuple(m.hkl[j])
        for sg, hh in enumerate((h, tuple(-np.array(h)))):
            if hh in look:
                mag[look[hh], sg] = np.sqrt(u2[j])
    A = np.nanmean(np.where(np.isnan(mag).all(1, keepdims=True), 0, mag), 1)
    has = ~np.isnan(mag).all(1)
    if has.any():
        A = A * np.sqrt((m.env[has] ** 2).sum() / (A[has] ** 2).sum())
    return t, np.where(has, A, np.nan), info


class Paths:
    """Three-beam paths of all compared intensities.  pix: index of the intensity (pattern pp, reflection gg),
    K: coefficient 2 c1* c2 |U_g U_(g-h) U_h| (times the absorption factor), var / co: unique reflections and their
    coefficients in the phase sum (up to three, co = 0 unused)."""

    def __init__(self, model, use, thickness, A, max_paths=34):
        idx, cj = model.idx.cpu().numpy() - 1, model.conj.cpu().numpy()
        sgn = np.where(cj, -1, 1)
        T, a = geometry(model, thickness)
        kap = float(model.kappa.detach()) if model.opt.absorption == "proportional" else 0.0
        fac = (1 + 1j * kap) ** 2 * (1 - 1j * kap)
        Amp = np.nan_to_num(np.asarray(A, float))
        pp, gg, pix, K, var, co = [], [], [], [], [], []
        for p in range(len(a)):
            B = beams(model, p)
            obs = B[use[p, B]]
            obs = obs[idx[obs, 0] >= 0]
            if not len(obs) or len(B) < 2:
                continue
            x = T[p] * a[p]
            c1 = T[p] * _first(x[obs])
            c2 = T[p] ** 2 * _second(x[B], x[obs])                               # (obs, B)
            ig, igh, ih = idx[obs, 0][:, None], idx[obs[:, None], B[None]], idx[B, 0][None]
            ok = (igh >= 0) & (ih >= 0) & (obs[:, None] != B[None])
            mag = np.abs(c2) * Amp[igh.clip(0)] * Amp[ih.clip(0)] * ok
            n = min(max_paths, len(B))
            top = np.argpartition(-mag, n - 1, axis=1)[:, :n]
            r = np.arange(len(obs))[:, None]
            keep = mag[r, top] > 0
            j0 = len(pp)
            pp += [p] * len(obs)
            gg += list(obs)
            rr, hh = np.nonzero(keep)
            hcol = top[rr, hh]
            g, h = obs[rr], B[hcol]
            pix.append(j0 + rr)
            K.append(2 * np.conj(c1[rr]) * c2[rr, hcol] * Amp[idx[g, 0]] * Amp[idx[g, h]] * Amp[idx[h, 0]] * fac)
            var.append(np.c_[idx[g, 0], idx[g, h], idx[h, 0]])
            co.append(np.c_[-sgn[g, 0], sgn[g, h], sgn[h, 0]])
        if not pix:
            raise ValueError("no three-beam paths: no compared intensity with two known transfers")
        self.pp, self.gg = np.array(pp), np.array(gg)
        self.pix, self.K = np.concatenate(pix), np.concatenate(K)
        v, c = np.concatenate(var), np.concatenate(co)
        # the same reflection twice in one path: one variable with coefficient +-2 (or 0)
        for i, j in ((0, 1), (0, 2), (1, 2)):
            s = (v[:, i] == v[:, j]) & (c[:, j] != 0)
            c[s, i] += c[s, j]
            c[s, j] = 0
        o = np.argsort(np.where(c != 0, v, 1 << 30), axis=1)
        self.var, self.co = np.take_along_axis(v, o, 1), np.take_along_axis(c, o, 1)
        self.n_pix, self.n_var = len(self.pp), len(model.uhkl)

    def phase_sum(self, phi):
        """Phi of every path for phase sets phi (S, unique reflections) -> (S, paths)."""
        return (phi[:, self.var] * self.co).sum(-1)

    def x(self, phi):
        """Interference x_j(phi) (S, intensities) = sum over the paths of Re[K exp(i Phi)]."""
        phi = np.atleast_2d(phi)
        t = (self.K[None] * np.exp(1j * self.phase_sum(phi))).real
        out = np.zeros((len(phi), self.n_pix))
        for s in range(len(phi)):
            out[s] = np.bincount(self.pix, t[s], self.n_pix)
        return out

    def triplets(self, f):
        """Paths with the same phase sum combined: (vars (n, 3), coefs (n, 3), W (n)) with W = sum f_j K."""
        v, c, K = self.var.copy(), self.co.copy(), f[self.pix] * self.K
        first = np.where(c[:, 0] != 0, c[:, 0], np.where(c[:, 1] != 0, c[:, 1], c[:, 2]))
        flip = first < 0                                    # canonical sign: the first coefficient positive
        c[flip] *= -1
        K = np.where(flip, np.conj(K), K)
        v = np.where(c != 0, v, -1)
        live = (c != 0).any(1)
        key = np.c_[v, c][live]
        u, inv = np.unique(key, axis=0, return_inverse=True)
        W = np.zeros(len(u), complex)
        np.add.at(W, inv.ravel(), K[live])
        self.t_of = np.full(len(K), -1)
        self.t_of[live] = inv.ravel()
        return u[:, :3], u[:, 3:], W


# ------------------------------------------------------------------------------------------------------- calibration
def _simulate(model, u):
    from .fit import Fit                                                 # noqa: F401 (import order)
    old = model.x.data.clone()
    try:
        model.x.data = torch.as_tensor(np.c_[(u / model.env).real, (u / model.env).imag], dtype=torch.float32,
                                       device=model.dev)
        return model.simulate()
    finally:
        model.x.data = old


def _regress(I, x):
    """Per intensity over the sets: I = b + a x; (b, a, r^2)."""
    xm, im = x.mean(0), I.mean(0)
    dx, di = x - xm, I - im
    vx, vi, cxy = (dx * dx).mean(0), (di * di).mean(0), (dx * di).mean(0)
    a = np.where(vx > 0, cxy / np.maximum(vx, 1e-300), 0.0)
    r2 = np.where((vx > 0) & (vi > 0), cxy ** 2 / np.maximum(vx * vi, 1e-300), 0.0)
    return im - a * xm, a, r2


def random_phases(rng, n, S, centro):
    return rng.integers(0, 2, (S, n)) * np.pi if centro else rng.uniform(0, 2 * np.pi, (S, n))


def calibrate(model, paths, A, sets, rng, centro):
    """Step 3: (b, a, r^2) per intensity from the full model with random phase sets and their inverses."""
    Amp = np.nan_to_num(A)
    phi = random_phases(rng, paths.n_var, sets, centro)
    phi = np.r_[phi, random_phases(rng, paths.n_var, sets, True) if centro else -phi]     # centric: -phi = phi
    I = np.array([_simulate(model, Amp * np.exp(1j * q))[paths.pp, paths.gg] for q in phi])
    return _regress(I, paths.x(phi))


# ----------------------------------------------------------------------------------------------------------- score
class Score:
    """Q(phi) = Re sum_t W_t exp(i Phi_t) and the improvement 2 lambda Q - lambda^2 H for the data of a fit."""

    def __init__(self, fit, paths, b, a, r2, calibrated=True, family=True):
        y = fit.I_np[paths.pp, paths.gg]
        w = fit.w.cpu().numpy()[paths.pp, paths.gg] * (np.clip(r2, 0, 1) if calibrated else 1.0)
        self.paths, self.b, self.a, self.w, self.y = paths, b, a, w, y
        disc = np.unique(paths.gg, return_inverse=True)[1].ravel()
        self.disc, nd = disc, disc.max() + 1
        s = (w * y * b).sum() / max((w * b * b).sum(), 1e-300)
        m = np.bincount(disc, w * y * b, nd) / np.maximum(np.bincount(disc, w * b * b, nd), 1e-300) / s
        if not family:
            m[:] = 1.0
        self.family = family
        self.mb = s * m[disc]                                          # s m_g
        r = y - self.mb * b
        q = (w * r * r).sum() / max(len(y) - nd, 1)
        self.q = q
        if not family:                                                 # one scale only: R r = P r - P b (b'P r)/(b'P b)
            r = r - b * (w * b * r).sum() / max((w * b * b).sum(), 1e-300)
        self.f = w * r * self.mb * a / q                               # (P r)_j s m_g a_j / q (R r = P r: m fitted)
        self.var, self.co, self.W = paths.triplets(self.f)
        self.bb = np.maximum(np.bincount(disc, w * (self.mb * b) ** 2, nd), 1e-300)

    def Q(self, phi):
        ph = (np.atleast_2d(phi)[:, self.var.clip(0)] * self.co).sum(-1)
        return (self.W[None] * np.exp(1j * ph)).real.sum(1)

    def gain(self, phi):
        """max over 0 <= lambda <= 1 of 2 lambda Q - lambda^2 H, with lambda, Q and H (S)."""
        phi = np.atleast_2d(phi)
        z = self.mb * self.a * self.paths.x(phi)                       # predicted change of each intensity
        nd = len(self.bb)
        H = np.array([((self.w * zz * zz).sum() - (np.bincount(self.disc, self.w * self.mb * self.b * zz, nd) ** 2
                                                   / self.bb).sum() * self.family) / self.q for zz in z])
        Q = self.Q(phi)
        lam = np.clip(Q / np.maximum(H, 1e-300), 0, 1)
        return 2 * lam * Q - lam ** 2 * H, lam, Q, H

    def response(self):
        """Strength of every triplet without the sign of the residuals (for the order of the search)."""
        z = (self.mb * self.a) ** 2 * self.w / self.q
        p = self.paths
        V = np.zeros(len(self.W))
        t = p.t_of
        ok = t >= 0
        np.add.at(V, t[ok], (z[p.pix] * np.abs(p.K) ** 2)[ok])
        return V


def coupling_order(var, co, V, n):
    """Reflections from the most to the least strongly coupled: the weakest one (summed responses of its triplets) is
    dropped with all its triplets, again and again; the order read backwards (Hopkins et al.)."""
    inc = [[] for _ in range(n)]
    for t, (vv, cc) in enumerate(zip(var, co)):
        for k in set(vv[cc != 0]):
            inc[k].append(t)
    alive_t = np.ones(len(V), bool)
    s = np.zeros(n)
    for k in range(n):
        s[k] = V[inc[k]].sum() if inc[k] else 0.0
    alive = np.array([bool(inc[k]) for k in range(n)])
    out = []
    while alive.any():
        k = np.flatnonzero(alive)[np.argmin(s[alive])]
        out.append(k)
        alive[k] = False
        for t in inc[k]:
            if alive_t[t]:
                alive_t[t] = False
                for k2 in set(var[t][co[t] != 0]):
                    s[k2] -= V[t]
    return np.array(out[::-1], int)


def anneal(score, n, starts, sweeps, greedy, rng, centro, order, phi0=None, T0=None):
    """Simulated annealing (heat bath) of S phase sets on Q; reflections outside order keep their random phases.
    Returns phases (S, n)."""
    var, co, W = score.var, score.co, score.W
    S = starts
    phi = random_phases(rng, n, S, centro) if phi0 is None else np.array(phi0, float).reshape(S, n)
    inc_t, inc_c = [[] for _ in range(n)], [[] for _ in range(n)]
    for t, (vv, cc) in enumerate(zip(var, co)):
        for v_, c_ in zip(vv, cc):
            if c_ != 0:
                inc_t[v_].append(t)
                inc_c[v_].append(c_)
    inc_t = [np.array(a, int) for a in inc_t]
    inc_c = [np.array(a, int) for a in inc_c]
    Phi = (phi[:, var.clip(0)] * co).sum(-1)
    stages = [order[:max(1, len(order) // 4)], order[:max(1, len(order) // 2)], order]
    for st, sw in zip(stages, sweeps):
        act = np.zeros(n, bool)
        act[st] = True
        live = (act[var.clip(0)] | (co == 0)).all(1)
        Wl = np.where(live, W, 0)

        def cond(k):
            t, c = inc_t[k], inc_c[k]
            rest = np.exp(1j * (Phi[:, t] - c[None] * phi[:, k:k + 1])) * Wl[t][None]
            rest = np.where(c[None] > 0, rest, np.conj(rest))
            return rest[:, np.abs(c) == 1].sum(1), rest[:, np.abs(c) == 2].sum(1)

        if T0 is None:
            A_ = [np.abs(cond(k)[0]).mean() for k in st if len(inc_t[k])]
            T0 = float(np.median(A_)) if A_ else 1.0
        temps = T0 * np.geomspace(1, 1e-3, sw) if sw else np.array([])
        for T in list(temps) + [0.0] * greedy:
            for k in rng.permutation(st):
                if not len(inc_t[k]):
                    continue
                A1, A2 = cond(k)
                if centro:
                    th = np.array([0.0, np.pi])[None].repeat(S, 0)
                else:
                    off = rng.uniform(0, 2 * np.pi / 8, (S, 1))
                    th = np.c_[phi[:, k], phi[:, k] - .3, phi[:, k] + .3, off + np.arange(8) * np.pi / 4]
                q = (A1[:, None] * np.exp(1j * th) + A2[:, None] * np.exp(2j * th)).real
                if T > 0:
                    pr = np.exp((q - q.max(1, keepdims=True)) / T)
                    cdf = np.cumsum(pr, 1)
                    pick = (cdf < rng.uniform(size=(S, 1)) * cdf[:, -1:]).sum(1)
                else:
                    pick = q.argmax(1)
                new = th[np.arange(S), pick] % (2 * np.pi)
                d = new - phi[:, k]
                if np.any(d):
                    Phi[:, inc_t[k]] += d[:, None] * inc_c[k][None]
                    phi[:, k] = new
    return phi


# ----------------------------------------------------------------------------------------------------- triplet start
def triplet_start(fit, opt: TripletOptions = TripletOptions(), progress=None):
    """Steps 1 - 5 for a Fit (beam model, one domain).  Returns a dict with the starts (best first): u (S, unique),
    gain, lambda, Q, H; and thickness, amplitudes, calibration and the order of the reflections."""
    m = fit.model
    if m.opt.kind != "beams" or len(m.D) > 1 or m.opt.rods:
        raise ValueError("the triplet start needs the beam model with one domain and without rods")
    rng = np.random.default_rng(opt.seed)
    say = progress or (lambda f, t: None)
    t0 = fit.mean_thickness()
    if opt.kinematic:
        t, A, table = kinematic(fit, opt.thicknesses or None)
        if table["edge"]:
            say(0.1, f"kinematic rocking curves: thickness at the edge of the range ({t:.0f} A); the entered "
                     f"{t0:.0f} A is used")
            t = t0
        else:
            say(0.1, f"kinematic rocking curves: thickness {t:.0f} +- {table['error']:.0f} A (single reflections "
                     f"{table['single'][1]:.0f} - {table['single'][2]:.0f} A)")
    else:
        t, A, table = t0, np.abs(m.u()), None
    A = np.where(np.isfinite(A), A, 0.3 * m.env)                                     # unmeasured: expected size
    use = fit.use.copy()
    use[:, 0] = False
    paths = Paths(m, use, t, A, opt.max_paths)
    say(0.2, f"{len(paths.K)} three-beam paths for {paths.n_pix} intensities")
    old_t = m.log_t.data.clone()
    m.log_t.data = torch.tensor(float(np.log(t)), device=m.dev)
    try:
        b, a, r2 = calibrate(m, paths, A, opt.sets, rng, m.opt.centro)
    finally:
        m.log_t.data = old_t
    say(0.4, f"calibrated against the full model: median r^2 {np.median(r2):.2f}")
    sc = Score(fit, paths, b, a, r2, opt.calibrated)
    order = coupling_order(sc.var, sc.co, sc.response(), paths.n_var)
    phi = anneal(sc, paths.n_var, opt.starts, opt.sweeps, opt.greedy, rng, m.opt.centro, order)
    g, lam, Q, H = sc.gain(phi)
    best = np.argsort(-g)
    say(1.0, f"{len(sc.W)} triplets; best improvement {g[best[0]]:.3g} (Q {Q[best[0]]:.3g}, H {H[best[0]]:.3g})")
    u = A[None] * np.exp(1j * phi[best])
    return dict(u=u, gain=g[best], lam=lam[best], Q=Q[best], H=H[best], thickness=t, amplitudes=A, kinematic=table,
                r2=r2, a=a, b=b, order=order, paths=paths, score=sc)


def start_fits(make, result, keep=4, epochs=None, progress=None):
    """Full-model fits from the best triplet starts: make() -> Fit; returns [(misfit, fit)], best first."""
    out = []
    for i, u in enumerate(result["u"][:keep]):
        f = make()
        f.set_u(u)
        f.u_start = u.copy()
        f.model.log_t.data = torch.tensor(float(np.log(result["thickness"])), device=f.model.dev)
        f.run(epochs, progress=(lambda p, t, i=i: progress(p, f"triplet start {i + 1}: {t}")) if progress else None)
        out.append((f.evaluate(), f))
    return sorted(out, key=lambda q: q[0])


# ---------------------------------------------------------------------------------------------------- re-linearisation
class Local:
    """Surrogate around the current solution: I(phi) ~ I0 + a_j (x_j(phi) - x_j(phi0)), a_j regressed on full-model
    intensities for small random changes of all phases (and the opposite changes)."""

    def __init__(self, fit, max_paths=34, sets=6, spread=0.5, rng=None):
        m = fit.model
        rng = rng or np.random.default_rng(0)
        u0 = m.u()
        self.A, self.phi0 = np.abs(u0), np.angle(u0)
        use = fit.use.copy()
        use[:, 0] = False
        self.p = Paths(m, use, fit.mean_thickness(), self.A, max_paths)
        p = self.p
        I0 = m.simulate()
        self.I0 = I0[p.pp, p.gg]
        self.x0 = p.x(self.phi0[None])[0]
        d = rng.normal(0, spread, (sets, p.n_var))
        if m.opt.centro:
            d = np.pi * (rng.uniform(size=(sets, p.n_var)) < spread / 4)
        phis = self.phi0[None] + np.r_[d, -d]
        I = np.array([_simulate(m, self.A * np.exp(1j * q))[p.pp, p.gg] for q in phis]) - self.I0
        X = p.x(phis) - self.x0
        self.a = (I * X).sum(0) / np.maximum((X * X).sum(0), 1e-300)
        self.r2 = (I * X).sum(0) ** 2 / np.maximum((X * X).sum(0) * (I * I).sum(0), 1e-300)
        w = fit.w.cpu().numpy()[p.pp, p.gg]
        y = fit.I_np[p.pp, p.gg]
        if fit.o.scale == "pattern":
            ww, yy, ii = fit.w.cpu().numpy(), fit.I_np, I0
            s = ((ww * yy * ii).sum(1) / np.maximum((ww * ii * ii).sum(1), 1e-300))[p.pp]
        else:
            s = fit.s or float((w * y * self.I0).sum() / max((w * self.I0 ** 2).sum(), 1e-300))
        self.s, self.w = s * np.ones(p.n_pix), w * np.clip(self.r2, 0, 1)
        self.r0 = y - self.s * self.I0
        self.centro = m.opt.centro
        self.chi0 = float((self.w * self.r0 ** 2).sum())

    def gain(self, phi):
        """Decrease of the weighted squares of the surrogate (S)."""
        D = self.s * self.a * (self.p.x(np.atleast_2d(phi)) - self.x0)
        return (2 * self.w * self.r0 * D - self.w * D * D).sum(1)

    def anneal(self, starts, sweeps, rng, T0=None, moves=None):
        """Heat bath on the exact surrogate, from the current phases; returns (phases (S, n), gains)."""
        p, S, n = self.p, starts, self.p.n_var
        phi = np.repeat(self.phi0[None], S, 0)
        Phi = p.phase_sum(phi)
        X = np.repeat(self.x0[None], S, 0).copy()                      # current x of every intensity
        coef = self.s * self.a
        inc = [[] for _ in range(n)]
        flat_v, flat_c = p.var.ravel(), p.co.ravel()
        ent = np.repeat(np.arange(len(p.K)), 3)
        ok = flat_c != 0
        o = np.argsort(flat_v[ok], kind="stable")
        ev, ee, ec = flat_v[ok][o], ent[ok][o], flat_c[ok][o]
        cut = np.searchsorted(ev, np.arange(n + 1))
        for k in range(n):
            inc[k] = (ee[cut[k]:cut[k + 1]], ec[cut[k]:cut[k + 1]])
        ks = [k for k in range(n) if len(inc[k][0])] if moves is None else list(moves)
        if T0 is None:
            T0 = 0.05 * max(abs(self.chi0), 1e-12) / max(len(ks), 1)
        for T in list(T0 * np.geomspace(1, 1e-3, sweeps)) + [0.0] * 3:
            for k in rng.permutation(ks):
                e, c = inc[k]
                if not len(e):
                    continue
                j = p.pix[e]
                old = (p.K[e][None] * np.exp(1j * Phi[:, e])).real                   # (S, E)
                base = Phi[:, e] - c[None] * phi[:, k:k + 1]
                if self.centro:
                    th = np.c_[phi[:, k], phi[:, k] + np.pi]
                else:
                    th = np.c_[phi[:, k], phi[:, k] - .3, phi[:, k] + .3,
                               rng.uniform(0, np.pi / 4, (S, 1)) + np.arange(8) * np.pi / 4]
                uj, jinv = np.unique(j, return_inverse=True)
                gains = np.zeros(th.shape)
                for i in range(th.shape[1]):
                    new = (p.K[e][None] * np.exp(1j * (base + c[None] * th[:, i:i + 1]))).real
                    dX = np.zeros((S, len(uj)))
                    for s_ in range(S):
                        dX[s_] = np.bincount(jinv.ravel(), new[s_] - old[s_], len(uj))
                    Xn = X[:, uj] + dX
                    Dn = coef[uj] * (Xn - self.x0[uj])
                    Do = coef[uj] * (X[:, uj] - self.x0[uj])
                    w, r = self.w[uj], self.r0[uj]
                    gains[:, i] = (2 * w * r * (Dn - Do) - w * (Dn * Dn - Do * Do)).sum(1)
                if T > 0:
                    pr = np.exp((gains - gains.max(1, keepdims=True)) / T)
                    cdf = np.cumsum(pr, 1)
                    pick = (cdf < rng.uniform(size=(S, 1)) * cdf[:, -1:]).sum(1)
                else:
                    pick = gains.argmax(1)
                new_th = th[np.arange(S), pick]
                for s_ in range(S):
                    if new_th[s_] != phi[s_, k]:
                        newv = (p.K[e] * np.exp(1j * (base[s_] + c * new_th[s_]))).real
                        X[s_, uj] += np.bincount(jinv.ravel(), newv - old[s_], len(uj))
                        Phi[s_, e] = base[s_] + c * new_th[s_]
                        phi[s_, k] = new_th[s_] % (2 * np.pi)
        return phi, self.gain(phi)


def more(fit, epochs):
    """`epochs` further epochs with a fresh schedule of the step (warm-up and cosine decay), as after a new start."""
    e, n = fit.epoch, fit.o.epochs
    fit.epoch, fit.o.epochs = 0, epochs
    try:
        fit.run(epochs)
    finally:
        fit.epoch, fit.o.epochs = e + min(fit.epoch, epochs), n


def relinearise(fit, cycles=3, epochs=30, starts=4, sweeps=30, sets=6, spread=0.5, rng=None, progress=None):
    """Option 2: jumps by annealing on the local surrogate, each followed by epochs of the full fit; a jump is kept
    only if the full misfit after these epochs is lower than that of the same number of epochs without it."""
    rng = rng or np.random.default_rng(0)
    say = progress or (lambda f, t: None)
    log = []
    for c in range(cycles):
        L = Local(fit, sets=sets, spread=spread, rng=rng)
        phi, g = L.anneal(starts, sweeps, rng)
        state = {k: v.detach().clone() for k, v in fit.model.state_dict().items()}
        e0, h0 = fit.epoch, list(fit.history)
        more(fit, epochs)
        stay = (fit.evaluate(), {k: v.detach().clone() for k, v in fit.model.state_dict().items()}, list(fit.history))
        best = (stay[0], "stay", stay)
        for i in np.argsort(-g)[:2]:
            if g[i] <= 0:
                continue
            fit.model.load_state_dict(state)
            fit.epoch, fit.history = e0, list(h0)
            fit.set_u(L.A * np.exp(1j * phi[i]))
            fit.forget()
            more(fit, epochs)
            q = (fit.evaluate(), {k: v.detach().clone() for k, v in fit.model.state_dict().items()}, list(fit.history))
            if q[0] < best[0]:
                best = (q[0], f"jump {i}", q)
        fit.model.load_state_dict(best[2][1])
        fit.history, fit.epoch = best[2][2], e0 + epochs
        log.append(dict(cycle=c, surrogate_gain=float(g.max()), chi0=L.chi0, kept=best[1], misfit=best[0],
                        misfit_stay=stay[0], r2=float(np.median(L.r2))))
        say((c + 1) / cycles, f"cycle {c + 1}: {best[1]}, misfit {best[0]:.4f} (without the jump {stay[0]:.4f})")
    return log

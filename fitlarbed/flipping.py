# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Potential flipping: charge flipping (Oszlanyi & Suto, Acta Cryst. A60, 134 (2004); A64, 123 (2008)) for the
electrostatic potential, as a help for the fit to find the global optimum.

The crystal potential, like the electron density, is large only near the atoms and nearly flat in between.  The fitted
structure factors give V(r) on a grid of the unit cell (FFT); with a floating constant c (the unknown mean inner
potential, CF's F(0)) the low part V + c < delta = k sigma(V) changes its sign.  The Fourier coefficients of the
flipped map at the reflections of the model are U_flip.  Charge flipping imposes the measured moduli; a LARBED fit has
no moduli, but it knows how firmly the data fix each structure factor: the diagonal of the Gauss-Newton matrix of the
misfit, D_k = sum_j w_j s^2 |dI_j / dx_k|^2 (estimated with random projections of the residual).  The flipped and the
fitted values are combined like two measurements,

    x_k <- (D_k x_k,fit + tau x_k,flip) / (D_k + tau),        tau = weight * median(D),

which is one Gauss-Newton step on misfit + tau |x - x_flip|^2.  Structure factors that the data fix firmly (mostly the
low orders) keep their fitted values; those the data hardly see -- the high orders and the weak couplings -- take the
values of the flipped potential.  Inside one such step the cycle flip -> combine runs `cycles` times with the fitted
values as anchor: the phase extension of Oszlanyi & Suto (2008, section 9) with the data-fixed reflections as known.
The fit then continues with the data; flipping stops after a fraction of the epochs, so that the data alone decide at the
end.

Compared with the implementation of G. Kornilov (larbed-ann, potential_functions.T_getPotential, option ChargeFlip): there
the real part of the 2D (zero-order) potential below CFlipThresh * max|V| is replaced by -beta times itself, the imaginary
part is kept (or scaled), and the flipped values replace all U_g after every epoch; ConvergeCFlip lowers the threshold to
zero over 90 % of the epochs.  Here: 3D grid (also reflections of higher Laue zones), threshold in units of the standard
deviation of the map (k = 1.0 - 1.2 in the paper), the mean inner potential floating as F(0) in charge flipping, only the
elastic potential flipped (absorption is left to the fit), and the data decide per reflection how much is replaced."""
from __future__ import annotations

import numpy as np
import torch


def grid_shape(hkl):
    hkl = np.asarray(hkl, int)
    return [int(np.clip(4 * np.abs(hkl[:, i]).max() + 2, 8, 96)) if len(hkl) else 8 for i in range(3)]


def to_map(u, hkl, n):
    """V on the grid (real), without the mean."""
    A = np.zeros(n, complex)
    np.add.at(A, tuple((hkl % np.array(n)).T), u)
    np.add.at(A, tuple((-hkl % np.array(n)).T), np.conj(u))
    return np.fft.ifftn(A).real * np.prod(n)


def from_map(V, hkl, n):
    """Fourier coefficients of V at hkl and the mean."""
    F = np.fft.fftn(V) / np.prod(n)
    return F[tuple((hkl % np.array(n)).T)], float(F.flat[0].real)


def flip(V, c, k=1.0, band=False):
    """Charge flipping of V + c: below delta = k sigma(V) the sign is reversed (band: only inside -delta..delta).
    Returns the flipped map without its new mean, the new mean and the flipped fraction."""
    d = k * V.std()
    W = V + c
    low = (np.abs(W) < d) if band else (W < d)
    W = np.where(low, -W, W)
    m = W.mean()
    return W - m, float(m), float(low.mean())


def curvature(fit, samples=6, patterns=60, seed=0):
    """Diagonal of the Gauss-Newton matrix of the misfit per unit of x (relative structure factors): (unique, 2)."""
    m = fit.model
    P = len(fit.I)
    rng = np.random.default_rng(seed)
    p = np.sort(rng.choice(P, min(P, patterns), replace=False))
    D = torch.zeros_like(m.x)
    s = fit.s or 1.0
    chunk = m.opt.chunk
    x_req = m.x.requires_grad
    m.x.requires_grad_(True)
    try:
        for _ in range(samples):
            if m.x.grad is not None:
                m.x.grad = None
            for c in range(0, len(p), chunk):
                q = p[c:c + chunk]
                Im = m.intensities(q)
                e = torch.as_tensor(rng.normal(size=tuple(Im.shape)), dtype=Im.dtype, device=Im.device)
                (s * (fit.w[q].sqrt() * e * Im).sum()).backward()
            D += m.x.grad.detach() ** 2
            m.x.grad = None
    finally:
        m.x.requires_grad_(x_req)
    D = D / samples * (P / len(p)) * 2 / max(fit.n_obs, 1)
    if fit.o.prior > 0:
        D = D + 2 * fit.o.prior / len(m.x)
    return D.cpu().numpy()


class Flipper:
    """State of potential flipping for one fit (grid, floating mean, data curvature)."""

    def __init__(self, fit):
        m = fit.model
        if not hasattr(m, "idx") or getattr(m.opt, "kind", "beams") != "beams":
            raise ValueError("potential flipping needs the beam model (the layer model keeps equivalent reflections "
                             "together and is not supported yet)")
        self.hkl = np.asarray(m.uhkl, int)
        self.n = grid_shape(self.hkl)
        self.c = 0.0                 # floating mean (F(0))
        self.D = None
        self.calls = 0
        self.log = []

    def step(self, fit, k=1.0, weight=1.0, cycles=20, band=False, refresh=5):
        m = fit.model
        if self.D is None or self.calls % max(refresh, 1) == 0:
            self.D = curvature(fit, seed=self.calls)
        self.calls += 1
        env = m.env
        x_fit = m.x.detach().cpu().numpy().astype(float)
        if m.opt.centro:
            x_fit[:, 1] = 0.0
        D = self.D.mean(1)                                      # same weight for real and imaginary part
        tau = weight * float(np.median(D[D > 0])) if (D > 0).any() else 1.0
        a = (D / (D + tau))[:, None]                             # 1: keep the fitted value, 0: take the flipped one
        x = x_fit.copy()
        frac = 0.0
        for _ in range(max(cycles, 1)):
            u = env * (x[:, 0] + 1j * x[:, 1])
            V = to_map(u, self.hkl, self.n)
            W, self.c, frac = flip(V, self.c, k, band)
            uf, _ = from_map(W, self.hkl, self.n)
            xf = np.c_[(uf / env).real, 0.0 * uf.real if m.opt.centro else (uf / env).imag]
            x = a * x_fit + (1 - a) * xf
        u0 = env * (x_fit[:, 0] + 1j * x_fit[:, 1])
        u1 = env * (x[:, 0] + 1j * x[:, 1])
        change = float(np.sqrt((np.abs(u1 - u0) ** 2).sum() / max((np.abs(u0) ** 2).sum(), 1e-30)))
        m.x.data = torch.as_tensor(x, dtype=m.x.dtype, device=m.x.device)
        fit.forget()
        rec = dict(epoch=fit.epoch, flipped=frac, change=change, kept=float(a.mean()))
        self.log.append(rec)
        return rec


def maybe_flip(fit):
    """Called after every epoch by Fit.run: flips every o.flip_every epochs during the first o.flip_until of o.epochs."""
    o = fit.o
    if o.flip_every <= 0 or fit.epoch % o.flip_every or fit.epoch > o.flip_until * o.epochs:
        return None
    if getattr(fit, "flipper", None) is None:
        try:
            fit.flipper = Flipper(fit)
        except ValueError:
            o.flip_every = 0                                    # layer model: not supported, the fit goes on without
            return None
    return fit.flipper.step(fit, o.flip_k, o.flip_weight, o.flip_cycles, o.flip_band)

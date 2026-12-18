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
from .model import LarbedModel, ModelOptions


@dataclass
class FitOptions:
    epochs: int = 400
    lr: float = 0.02                  # step of U_g relative to the expected |U_g| at this |g|
    lr_geometry: float = 0.01         # step of ln(thickness), spread; tilt offset in units of 0.1 mrad * 10
    batch: int = 0                    # patterns per step (0: all; smaller = stochastic, faster per epoch)
    scale: str = "global"             # or "pattern": one intensity scale per pattern
    rel_error: float = 0.05           # error model: sigma^2 + (rel_error I)^2 + (floor I_max)^2
    floor: float = 1e-4
    g_data: float = 0.0               # only reflections with |g| <= g_data are compared (0: all)
    s_data: float = 0.0               # only |s_g| <= s_data (0: all)
    use_000: bool = False             # compare the direct beam, too (not if it is saturated)
    prior: float = 1e-3               # weight of sum |U/U_expected|^2 (Wilson prior)
    start: str = "kinematic"          # structure | kinematic | patterson (kinematic, zero phases) | random
    refine_thickness: bool = True
    refine_offset: bool = True
    refine_tilt_map: bool = False     # 2 x 2 map of the tilts (rotation, scales, shear)
    frame_tilt: float = 0.0           # > 0: tilt of every frame refined, prior sigma in mrad
    seed: int = 0
    robust: float = 0.0               # > 0: Geman-McClure limit in units of sigma


def kinematic_start(model, I, use, rng, centro):
    """|U_g| from the summed intensities (two-beam proportionality), scaled to the expected magnitudes; random phases
    (signs for centrosymmetric crystals); reflections without data: expected magnitude times 0.3."""
    s = np.abs(model.excitation())
    w = use & (s < 0.01)
    k = (np.where(w, I, 0).sum(0) / np.maximum(w.sum(0), 1)) ** .5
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

    def __init__(self, frame, inten, mopt: ModelOptions, fopt: FitOptions, thickness, device=None):
        self.frame, self.o, self.inten = frame, fopt, inten
        self.model = LarbedModel(frame, inten.tilts, mopt, device=device, thickness=thickness)
        m, dev = self.model, self.model.dev
        look = {tuple(h): j for j, h in enumerate(inten.hkl)}
        col = np.array([look.get(tuple(h), -1) for h in m.hkl])
        I = np.where(col >= 0, inten.I[:, col], 0.0)
        sg = np.where(col >= 0, inten.sigma[:, col], 1.0)
        use = np.where(col >= 0, inten.valid[:, col], False) & (m.category() > 0) & np.isfinite(I) & np.isfinite(sg)
        if not fopt.use_000:
            use[:, 0] = False
        g = np.linalg.norm(frame.g(m.hkl), axis=1)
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
        self.I_np, self.epoch, self.s, self.history = I, 0, None, []
        rng = np.random.default_rng(fopt.seed)
        if fopt.start == "structure":
            u0 = frame.crystal.ug(m.uhkl, mopt.energy_eV)
        elif fopt.start in ("kinematic", "patterson"):
            u0 = kinematic_start(m, I, use, rng, mopt.centro)
            if fopt.start == "patterson":
                u0 = np.abs(u0) + 0j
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
        gr = [dict(params=[p for p in (m.x, m.xa) if p.requires_grad], lr=o.lr),
              dict(params=[p for p in (m.log_t, m.log_spread) if p.requires_grad], lr=o.lr_geometry * 0.2),
              dict(params=[p for p in (m.log_w,) if p.requires_grad], lr=o.lr_geometry * 5),
              dict(params=[p for p in (m.kappa, m.offset) if p.requires_grad], lr=o.lr_geometry),
              dict(params=[p for p in (m.dtilt,) if p.requires_grad], lr=o.lr_geometry),
              dict(params=[p for p in (m.tmap,) if p.requires_grad], lr=o.lr_geometry * 0.1)]
        self.opt = torch.optim.Adam([g for g in gr if g["params"]])
        self.lr0 = [g["lr"] for g in self.opt.param_groups]

    def _misfit(self, p, sums):
        """Sum of weighted squares of the patterns p with the current scale."""
        Im, Io, w = self.model.intensities(p), self.I[p], self.w[p]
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
            sums[3] += float((Io * (w > 0)).sum())
        return d2.sum()

    def step_epoch(self, rng):
        o, P = self.o, len(self.I)
        order = rng.permutation(P) if o.batch else self.model.order
        size = o.batch or P
        total, sums = 0.0, [0.0] * 4
        f = 0.5 * (1 + np.cos(np.pi * min(1.0, self.epoch / max(o.epochs, 1)))) * 0.95 + 0.05
        warm = min(1.0, (self.epoch + 1) / 10)
        for g, l in zip(self.opt.param_groups, self.lr0):
            g["lr"] = float(l * f * warm)
        for a in range(0, P, size):
            b = order[a:a + size]
            self.opt.zero_grad()
            for c in range(0, len(b), self.model.opt.chunk):
                q = np.sort(b[c:c + self.model.opt.chunk]) if o.batch else b[c:c + self.model.opt.chunk]
                L = self._misfit(q, sums) / self.n_obs * (P / len(b))
                L.backward()
                total += float(L.detach()) * len(b) / P
            if o.prior > 0:
                (o.prior * (self.model.x ** 2).sum(1).mean()).backward()
            if o.frame_tilt > 0:
                (((self.model.dtilt / o.frame_tilt) ** 2).sum() / self.n_obs).backward()
            self.opt.step()
        if o.scale == "global":
            self.s = sums[0] / max(sums[1], 1e-20)
        self.epoch += 1
        self.history.append([total, sums[2] / max(sums[3], 1e-20), self.mean_thickness(),
                             *self.model.offset.detach().cpu().tolist(), float(self.model.kappa.detach())])
        return total

    def mean_thickness(self):
        with torch.no_grad():
            t, w = self.model.thicknesses()
            return float((t * w).sum())

    def run(self, epochs=None, progress=None, stop=None, every=10, checkpoint=None, seconds=None):
        """Epochs until o.epochs (or `epochs` more); checkpoint: file written every minute and at the end."""
        rng = np.random.default_rng([self.o.seed, self.epoch])
        end = self.o.epochs if epochs is None else self.epoch + epochs
        t0 = tc = time.time()
        while self.epoch < end:
            self.step_epoch(rng)
            if not np.isfinite(self.history[-1][0]):
                raise FloatingPointError("the misfit is not finite: use a smaller step (lr)")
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
                    kappa=float(m.kappa.detach()), scale=float(self.s or 0) * self.norm, n_obs=self.n_obs)

    def save(self, path):
        r = self.result()
        meta = {k: r.pop(k) for k in ("shells", "cc", "thickness", "spread", "kappa", "scale",
                                      "n_obs")}
        meta.update(epoch=self.epoch, model=asdict(self.model.opt), fit=asdict(self.o),
                    crystal=self.frame.crystal.to_dict(), zone=list(map(float, self.frame.zone)),
                    gx=list(map(float, self.frame.gx)), norm=self.norm, s=self.s)
        st = {"p_" + k: v.detach().cpu().numpy() for k, v in self.model.named_parameters()}
        tmp = str(path) + ".part.npz"
        np.savez_compressed(tmp, meta=json.dumps(meta), **r, **st)
        os.replace(tmp, path)
        torch.save(self.opt.state_dict(), str(path) + ".opt")

    def restore(self, path):
        """Continue from a checkpoint written by save (same data and options)."""
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        if z["hkl"].shape != self.model.uhkl.shape or (z["hkl"] != self.model.uhkl).any():
            raise ValueError("the checkpoint belongs to another set of reflections")
        for k, v in self.model.named_parameters():
            v.data = torch.as_tensor(z["p_" + k], dtype=v.dtype, device=v.device).reshape(v.shape)
        self.epoch, self.s, self.history = meta["epoch"], meta["s"], z["history"].tolist()
        if os.path.exists(str(path) + ".opt"):
            self.opt.load_state_dict(torch.load(str(path) + ".opt", map_location=self.model.dev, weights_only=True))
        return self


def thickness_scan(frame, inten, mopt, fopt, values, device=None, n_patterns=60, progress=None):
    """Misfit of the known structure for several thicknesses (start value of the fit): (values, R factors)."""
    rng = np.random.default_rng(0)
    p = np.sort(rng.choice(len(inten.tilts), min(n_patterns, len(inten.tilts)), replace=False))
    from .extract import Intensities
    sub = Intensities(inten.hkl, inten.tilts[p], inten.I[p], inten.sigma[p], inten.valid[p])
    f = Fit(frame, sub, mopt, FitOptions(**{**asdict(fopt), "start": "structure"}), values[0], device)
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

# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Many starts for one fit: independent of each other, or as a particle swarm.

Particle swarm (Kennedy & Eberhart 1995), combined with the gradient steps of the fit: every particle is one start.  It
refines its structure factors for some epochs; then it is displaced towards the best point that it has met itself and
towards the best point that some of the others have met,

    v <- w v + c1 r1 (own best - x) + c2 r2 (best of the informants - x),    x <- x + v,

with random numbers r1, r2 for every structure factor; v starts as the way of the last gradient steps.  Solutions that
differ only in the choice of the origin (or in the hand) are brought together before.  In the last part of the fit the
particles are left alone.

The particles exchange their best points through a Board: in memory, or in a folder, so that the jobs of a cluster
take part at their own pace."""
from __future__ import annotations

import glob
import itertools
import os

import numpy as np
import torch

from .files import load_npz, replace


class Board:
    """Best points of all particles: {number: (misfit, U)}.  folder: shared by several programs."""

    def __init__(self, folder=None):
        self.folder, self.mem = folder, {}
        if folder:
            os.makedirs(folder, exist_ok=True)

    def put(self, k, misfit, u, epoch):
        if not self.folder:
            self.mem[k] = (float(misfit), np.array(u))
            return
        p = os.path.join(self.folder, f"p{k:03d}.npz")
        tmp = f"{p}.{os.getpid()}.tmp"
        with open(tmp, "wb") as f:
            np.savez(f, misfit=misfit, u=u, epoch=epoch)
        replace(tmp, p)

    def all(self):
        if not self.folder:
            return dict(self.mem)
        out = {}
        for p in glob.glob(os.path.join(self.folder, "p*.npz")):
            try:
                z = load_npz(p)
                out[int(os.path.basename(p)[1:4])] = (float(z["misfit"]), z["u"])
            except (OSError, ValueError, KeyError, EOFError):                   # being replaced at this moment
                pass
        return out


def same_origin(u, ref, hkl, centro, groups=None):
    """u with the origin (and the hand) that brings it closest to ref; both describe the same intensities."""
    hkl = np.asarray(hkl)
    if centro:
        best, out = -np.inf, u
        for m in itertools.product((0, 1), repeat=3):                           # origin at another inversion centre
            s = (-1.0) ** (hkl @ np.array(m))
            if groups is not None and not groups(m):
                continue
            c = float((s * u * np.conj(ref)).real.sum())
            if c > best + 1e-12 * abs(best):
                best, out = c, s * u
        return out
    from .fit import align_origin
    c = [align_origin(v, ref, hkl, None) for v in (u, np.conj(u))]
    return max(c, key=lambda q: q[1])[0]


class Particle:
    """Swarm move for one fit; call it after every epoch (hook of Fit.run)."""

    def __init__(self, fit, board, number, every=5, until=0.6, w=0.4, c1=0.5, c2=1.0, informants=3, log=None):
        self.f, self.board, self.k, self.every, self.until = fit, board, number, max(2, every), until
        self.w, self.c1, self.c2, self.informants, self.log = w, c1, c2, informants, log
        self.rng = np.random.default_rng([fit.o.seed, number, 77])
        self.best, self.last, self.moves = None, None, 0
        own = board.all().get(number)                                           # continued after an interruption
        if own:
            self.best = own

    def x(self, u):
        return u / self.f.model.env

    def _align(self, u, ref):
        m = self.f.model
        ok = None
        if hasattr(m, "t_idx") and m.opt.centro:                                # layers: keeps equivalent reflections equal
            idx, H = m.t_idx.cpu().numpy(), m.H

            def ok(v):
                s = (H @ np.array(v)) % 2
                lo, hi = np.full(len(m.uhkl), 9), np.full(len(m.uhkl), -9)
                np.minimum.at(lo, idx, s)
                np.maximum.at(hi, idx, s)
                return (lo == hi).all()
        e = m.env
        return same_origin(u / e, ref / e, m.uhkl, m.opt.centro, ok) * e

    def __call__(self, fit):
        n = self.f.o.epochs
        if fit.epoch % self.every and fit.epoch != n:
            return
        L, u = fit.evaluate(), fit.model.u()
        if self.best is None or L < self.best[0]:
            self.best = (L, u.copy())
            self.board.put(self.k, L, u, fit.epoch)
        if fit.epoch >= self.until * n:
            return
        others = {k: v for k, v in self.board.all().items() if k != self.k and v[1].shape == u.shape}
        if not others:
            self.last = u
            return
        ks = self.rng.permutation(sorted(others))[:self.informants]
        kb = min(ks, key=lambda k: others[k][0])
        lead = others[kb] if others[kb][0] < self.best[0] else self.best
        x, r1, r2 = self.x(u), self.rng.uniform(size=len(u)), self.rng.uniform(size=len(u))
        v = self.w * (x - self.x(self._align(self.last, u))) if self.last is not None else 0.0
        v = v + self.c1 * r1 * (self.x(self._align(self.best[1], u)) - x) + self.c2 * r2 * (
            self.x(self._align(lead[1], u)) - x)
        lim = np.abs(v) > 1.5
        v = np.where(lim, 1.5 * v / np.maximum(np.abs(v), 1e-12), v)
        new = (x + v) * self.f.model.env
        fit.set_u(new)
        fit.forget()                                                             # momentum of the old place
        self.last, self.moves = new, self.moves + 1
        if self.log:
            self.log(f"epoch {fit.epoch}: misfit {L:.3f}, own best {self.best[0]:.3f}, informant {kb}: "
                     f"{others[kb][0]:.3f}; moved by {np.sqrt(np.mean(np.abs(v) ** 2)):.2f}")


def run_many(make, starts, epochs, swarm=False, progress=None, stop=None, block=5, **options):
    """Fits from several starts in this process, taking turns of `block` epochs, so that a swarm is in step and the
    best result so far is always available.

    make(start, seed) -> Fit; starts: [(name, start, seed, member of the swarm?)].  Returns [(name, fit)], the best first,
    judged by the misfit of the same patterns."""
    board, runs = Board(), []
    for i, (name, start, seed, member) in enumerate(starts):
        if progress:
            progress(0.0, f"start {i + 1} of {len(starts)}")
        f = make(start, seed)
        f.o.epochs = epochs
        runs.append((name, f, Particle(f, board, i, every=block, **options) if swarm and member else None))
    total, done = epochs * len(runs), 0
    while done < total and not (stop and stop()):
        for name, f, p in runs:
            n = min(block, epochs - f.epoch)
            if n > 0 and not (stop and stop()):
                f.run(n, hook=p, stop=stop)
                done += n
            if progress:
                progress(min(1.0, done / total), f"{name}, epoch {f.epoch}: misfit {f.history[-1][0]:.3f}, "
                                                 f"R {100 * f.history[-1][1]:.1f} %")
        if all(f.epoch >= epochs for _, f, _p in runs):
            break
    for _, f, _p in runs:
        f.final = f.evaluate()
    return sorted(((n, f) for n, f, _ in runs), key=lambda q: q[1].final)

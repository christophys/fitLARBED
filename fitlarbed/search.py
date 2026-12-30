# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Many starts for one fit: independent of each other, or as a particle swarm.

Particle swarm (Kennedy & Eberhart 1995), combined with the gradient steps of the fit: every particle is one start.  It
refines its structure factors for some epochs; then it is displaced towards the best point that it has met itself and
towards the best point that some of the others have met,

    v <- w v + c1 r1 (own best - x) + c2 r2 (best of the informants - x),    x <- x + v,

with random numbers r1, r2 for every structure factor; v starts as the way since the last displacement.  Variants of the
same solution (other origin, all signs reversed, ...) are brought together before.  In the last part of the fit the
particles refine the best solutions and all their variants, each on its own.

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


class Variants:
    """Structure factors that give the same or almost the same intensities as U.

    exact: another origin (beam model).  near: the sign of all U reversed, the inverted structure, and, in the layer
    model, the origin in the other inversion centres.  A thin specimen hardly tells them apart, so a fit can end in any
    of them; only the misfit after some more epochs decides."""

    def __init__(self, model):
        self.hkl, self.centro, self.e = np.asarray(model.uhkl), model.opt.centro, model.env
        S = [np.ones(len(self.hkl))]
        layers = hasattr(model, "t_idx")
        if self.centro or layers:
            for m in itertools.product((0, 1), repeat=3):
                h = (model.H if layers else self.hkl) @ np.array(m) % 2
                if layers:                                                       # equivalent reflections have to stay equal
                    i = model.t_idx.cpu().numpy()
                    v = np.zeros(len(self.hkl), int)
                    v[i] = h
                    if (v[i] != h).any():
                        continue
                    h = v
                s = (-1.0) ** h
                if not any(np.array_equal(s, q) or (layers and np.array_equal(s, -q)) for q in S):
                    S.append(s)
        self.origins = S
        self.layers = layers

    def near(self, u):
        """The variants that have to be tried, u itself first."""
        if self.centro:
            return [g * s * u for s in (self.origins if self.layers else self.origins[:1]) for g in (1, -1)]
        S = self.origins if self.layers else self.origins[:1]
        return [s * v for s in S for v in (u, np.conj(u), -u, -np.conj(u))]

    def align(self, u, ref):
        """The variant of u (origin and all) that is closest to ref."""
        e = self.e
        if self.centro:
            c = [g * s * u for s in self.origins for g in (1, -1)]
            return max(c, key=lambda v: float((v * np.conj(ref) / e ** 2).real.sum()))
        if self.layers:
            return max(self.near(u), key=lambda v: float((v * np.conj(ref) / e ** 2).real.sum()))
        from .fit import align_origin
        c = [align_origin(v / e, ref / e, self.hkl, None) for v in self.near(u)]
        return max(c, key=lambda q: q[1])[0] * e


class Particle:
    """Swarm move for one fit; call it after every epoch (hook of Fit.run)."""

    def __init__(self, fit, board, number, every=5, until=0.6, w=0.4, c1=0.5, c2=1.0, informants=3, log=None,
                 restart=0.95, free=20, restarts=3):
        """restart: a particle whose structure factors correlate by more than this with the best point of a better
        particle (after the best origin and variant) has collapsed into its solution and starts again with random
        phases (its magnitudes kept); it then moves on its own for `free` epochs, at most `restarts` times
        (restart = 0: never)."""
        self.f, self.board, self.k, self.every, self.until = fit, board, number, max(2, every), until
        self.restart, self.free, self.max_restarts, self.restarts, self.free_until = restart, free, restarts, 0, -1
        self.w, self.c1, self.c2, self.informants, self.log = w, c1, c2, informants, log
        self.rng = np.random.default_rng([fit.o.seed, number, 77])
        self.var = Variants(fit.model)
        self.best, self.last, self.moves = board.all().get(number), None, 0       # best: continued after an interruption
        self.settled = fit.epoch >= until * fit.o.epochs

    def x(self, u):
        return u / self.f.model.env

    def __call__(self, fit):
        n = fit.o.epochs
        if self.settled or (fit.epoch % self.every and fit.epoch < self.until * n):
            return
        L, u = fit.evaluate(), fit.model.u()
        if self.best is None or L < self.best[0]:
            self.best = (L, u.copy())
            self.board.put(self.k, L, u, fit.epoch)
        seen = {k: v for k, v in self.board.all().items() if v[1].shape == u.shape}
        if fit.epoch >= self.until * n:
            self.settle(fit, seen)
            return
        others = [k for k in sorted(seen) if k != self.k]
        if fit.epoch < self.free_until:                                          # after a restart: on its own
            self.last = u
            return
        if (self.restart > 0 and self.restarts < self.max_restarts and fit.epoch + self.free < self.until * n):
            for k in others:
                if seen[k][0] <= L and self.similarity(seen[k][1], u) > self.restart:
                    self.start_again(fit, u, k, seen[k][0], L)
                    return
        if not others:
            self.last = u
            return
        ks = self.rng.permutation(others)[:self.informants]
        kb = min(ks, key=lambda k: seen[k][0])
        lead = seen[kb] if seen[kb][0] < self.best[0] else self.best
        x, r1, r2 = self.x(u), self.rng.uniform(size=len(u)), self.rng.uniform(size=len(u))
        to = lambda p: self.x(self.var.align(p, u)) - x
        v = self.c1 * r1 * to(self.best[1]) + self.c2 * r2 * to(lead[1])
        if self.last is not None:
            v = v - self.w * to(self.last)
        v = np.where(np.abs(v) > 1.5, 1.5 * v / np.maximum(np.abs(v), 1e-12), v)
        new = (x + v) * fit.model.env
        fit.set_u(new)
        fit.forget()                                                             # momentum of the old place
        self.last, self.moves = new, self.moves + 1
        if self.log:
            self.log(f"epoch {fit.epoch}: misfit {L:.3f}, own best {self.best[0]:.3f}, informant {kb}: "
                     f"{seen[kb][0]:.3f}; moved by {np.sqrt(np.mean(np.abs(v) ** 2)):.2f}")

    def similarity(self, p, u):
        a, b = self.x(self.var.align(p, u)), self.x(u)
        return float((a * np.conj(b)).real.sum() / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-30))

    def start_again(self, fit, u, k, Lk, L):
        n = len(u)
        ph = self.rng.integers(0, 2, n) * np.pi if fit.model.opt.centro else self.rng.uniform(0, 2 * np.pi, n)
        fit.set_u(np.abs(u) * np.exp(1j * ph))
        fit.forget()
        self.best, self.last = None, None
        self.free_until, self.restarts = fit.epoch + self.free, self.restarts + 1
        if self.log:
            self.log(f"epoch {fit.epoch}: misfit {L:.3f} in the solution of particle {k} ({Lk:.3f}): starts again "
                     f"with random phases ({self.restarts} of {self.max_restarts})")

    def settle(self, fit, seen):
        """End of the swarm: the particles share the best solutions and their variants among themselves and refine them."""
        self.settled = True
        m = len(self.var.near(self.best[1]))
        order = sorted(seen, key=lambda k: seen[k][0])
        lead, j = order[min(self.k // m, len(order) - 1)], self.k % m
        fit.set_u(self.var.near(seen[lead][1])[j])
        fit.forget()
        if self.log:
            self.log(f"epoch {fit.epoch}: refines variant {j + 1} of {m} of the solution of particle {lead} "
                     f"(misfit {seen[lead][0]:.3f})")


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

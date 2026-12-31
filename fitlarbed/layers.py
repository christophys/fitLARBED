# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Films of layered crystals (Bi2Se3 and relatives), calculated layer by layer, so that every stacking is possible.

The wave consists of the beams (h k) of the two-dimensional lattice.  Each layer is cut into thin slices; a slice
multiplies the wave by exp(i pi lambda V dz), V_hk(z) = sum_l U_hkl exp(2 pi i g_n z), and between the slices every beam
propagates with its exact k_z.  The next layer may sit at any of the lateral positions of the lattice and may be rotated
by 180 degrees about the normal (twin).  The specimen is an incoherent sum of stacks with fitted shares of the area.

The unknowns are the same U_hkl as in the beam model (model.py), one value for each set of equivalent reflections."""
from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from . import crystal as cr
from .files import load_npz, replace
from .fit import Fit, FitOptions
from .model import LarbedModel, ModelOptions, envelope, excitation, same_spot

C64 = torch.complex64


# -------------------------------------------------------------------------------------------------- the layer
class Layer:
    """Geometry of one layer: thickness d, number n of lateral positions, shift between neighbours (fractional), centre."""

    def __init__(self, crystal):
        c = crystal
        if abs(c.cell[2, :2]).max() > 1e-3 * np.linalg.norm(c.cell[2]) or abs(c.cell[:2, 2]).max() > 1e-6:
            raise ValueError("the layer model needs layers parallel to a and b, and c perpendicular to them")
        t = [x for x in cr.translations(c) if x[2] > 1e-3]
        t = min(t, key=lambda x: x[2]) if t else np.array([0, 0, 1.0])
        self.n = int(round(1 / t[2]))
        self.shift = np.r_[t[:2], 0]
        self.d = c.cell[2, 2] / self.n
        z = np.sort(np.unique((c.frac[:, 2] * self.n % 1).round(6)))             # heights in one layer
        gap = np.diff(np.r_[z, z[0] + 1])
        i = int(gap.argmax())
        mid = (z[i] + gap[i] / 2 + .5) % 1                                        # opposite of the largest gap
        # of the n equivalent layers of the cell: the one with its inversion centre on the axis through the origin
        S = np.array(c.symbols)
        self.centre, self.hollow = mid / self.n, False
        for j in range(self.n):
            z0 = (mid + j) / self.n
            p = c.frac.copy()
            p[:, 2] = (p[:, 2] - z0 + .5) % 1 - .5
            p = p[np.abs(p[:, 2]) < .5 / self.n]
            s = S[np.abs((c.frac[:, 2] - z0 + .5) % 1 - .5) < .5 / self.n]
            q = p * [1, 1, 1]
            ok = all(any(s[a] == s[b] and np.abs((q[a] + q[b] + .5) % 1 - .5).max() < 2e-3 for b in range(len(q)))
                     for a in range(len(q)))
            if ok and len(p):
                self.centre, self.hollow = z0, self.n > 2
                break
        # with n = 3: the two hollow sites of the layer below (never atom on atom); else every other position
        self.steps = tuple(range(1, self.n)) if self.n > 1 else (0,)

    def perfect(self, n, sign=1):
        """Stack of n layers of the crystal (sign -1: the twin)."""
        return tuple((sign, sign * j % self.n) for j in range(n))


def stack_name(s):
    """+A+B+C: orientation and lateral position of every layer."""
    return "".join("+-"[a < 0] + "ABCDEFGH"[p] for a, p in s)


def stack_parse(t):
    return tuple((1 if a == "+" else -1, "ABCDEFGH".index(b)) for a, b in zip(t[::2], t[1::2]))


def operations(crystal, tol=2e-3):
    """Integer matrices W (h' = h W has the same U as h): rotations of the structure about the origin."""
    c, out = crystal, []
    G = c.cell @ c.cell.T
    r = np.stack(np.meshgrid(*[[-1, 0, 1]] * 9, indexing="ij"), -1).reshape(-1, 3, 3)
    r = r[np.abs(np.round(np.linalg.det(r))) == 1]
    r = r[np.abs(np.einsum("nji,jk,nkl->nil", r, G, r) - G).max((1, 2)) < 1e-3 * np.trace(G)]          # x' = R x (columns)
    T = [np.zeros(3)] + list(cr.translations(c))
    S = np.array(c.symbols)
    for R in r:
        x = c.frac @ R.T
        if any(all(((S == S[i]) & (np.abs((c.frac - x[i] - t + .5) % 1 - .5).max(1) < tol)).any() for i in range(len(S)))
               for t in T[:1]):
            out.append(R)
    return out


def equivalent(hkl, ops):
    """Groups of equal structure factors: (index of the group, conjugate?, representatives)."""
    look, rep, idx, con = {}, [], np.empty(len(hkl), int), np.zeros(len(hkl), bool)
    H = np.stack([hkl @ R for R in ops], 1)                                       # (n, ops, 3)
    for i, e in enumerate(H.tolist()):
        e = [tuple(x) for x in e]
        m = [tuple(-v for v in x) for x in e]
        a, b = max(e), max(m)
        k = max(a, b)
        if k not in look:
            look[k] = len(rep)
            rep.append(k)
        idx[i], con[i] = look[k], a < b
    return idx, con, np.array(rep)


# -------------------------------------------------------------------------------------------------- the model
class LayerModel(torch.nn.Module):
    """Intensities of the rods (h k) for beam tilts (mrad), for a list of stacks with shares of the area."""

    def __init__(self, frame, tilts, opt: ModelOptions, stacks=None, device=None):
        super().__init__()
        self.frame, self.opt = frame, opt
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.layer, self.tilts = Layer(frame.crystal), np.atleast_2d(np.asarray(tilts, float))
        n, self.K = frame.normal, 1 / cr.wavelength(opt.energy_eV)
        if abs(abs(frame.g([[0, 0, 1]])[0] @ n) / np.linalg.norm(frame.g([[0, 0, 1]])[0]) - 1) > 1e-3:
            raise ValueError("the layer model needs a film whose surface is the plane (001)")
        self.up = float(np.sign(frame.g([[0, 0, 1]])[0] @ n))                     # c points along the beam or against it
        A = frame.g([[1, 0, 0], [0, 1, 0]])
        A = A - (A @ n)[:, None] * n
        m = [int(np.ceil(opt.gmax * np.linalg.norm(frame.crystal.cell[i]))) + 1 for i in (0, 1)]
        hk = np.array([(a, b) for a in range(-m[0], m[0] + 1) for b in range(-m[1], m[1] + 1)])
        q = np.linalg.norm(hk @ A, axis=1)
        hk = hk[q <= opt.gmax]
        self.hk = hk[np.argsort(np.linalg.norm(hk @ A, axis=1), kind="stable")]
        self.hkl = np.c_[self.hk, np.zeros(len(self.hk), int)]                    # one row per rod
        d = self.hk[:, None] - self.hk[None]
        self.dhk, inv = np.unique(d.reshape(-1, 2), axis=0, return_inverse=True)
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)
        ii = lambda a: torch.as_tensor(np.asarray(a), device=self.dev)
        self.t_inv = ii(inv.reshape(len(self.hk), -1))
        lmax = int(np.ceil(opt.gmax_u * frame.crystal.cell[2, 2]))
        H = np.array([(a, b, l) for a, b in self.dhk for l in range(-lmax, lmax + 1)])
        H = H[np.linalg.norm(frame.g(H), axis=1) <= opt.gmax_u]
        H = H[cr.lattice_allowed(frame.crystal, H) & H.any(1)]
        ops = operations(frame.crystal) if opt.symmetry else [np.eye(3, dtype=int)]
        if not opt.centro:                                     # complex U: rotations only; an inversion would tie U_g to U_-g
            ops = [R for R in ops if np.linalg.det(R) > 0]
        idx, con, self.uhkl = equivalent(H, ops)
        own = np.array([any((h @ R == -h).all() for R in ops) for h in self.uhkl])          # U_g = U_-g = U_g*: real
        self.H, self.t_idx, self.t_con, self.mult = H, ii(idx), ii(con), np.bincount(idx)
        look = {tuple(x): i for i, x in enumerate(self.dhk.tolist())}
        self.t_col = ii([look[(a, b)] for a, b, _ in H.tolist()])
        self.t_neg = ii([look[(-a, -b)] for a, b in self.dhk.tolist()])
        ns = opt.slices
        self.dz = self.layer.d / ns
        z = ((np.arange(ns) + .5) / ns - .5) / self.layer.n                       # fractional, from the centre of the layer
        l = H[:, 2:3]
        Z = np.exp(2j * np.pi * l * (self.layer.centre + self.up * z)) * np.sinc(l / self.layer.n / ns)
        self.Z = torch.as_tensor(Z, dtype=C64, device=self.dev)
        sh = np.exp(-2j * np.pi * np.outer(np.arange(self.layer.n), self.hk @ self.layer.shift[:2]))
        self.S = torch.as_tensor(sh, dtype=C64, device=self.dev)                  # (positions, beams)
        self.gp, self.gp2 = ii(self.hk @ A), ii(((self.hk @ A) ** 2).sum(1))
        self.nv = ii(n)
        self.cos = float(np.mean(cr.directions(self.tilts) @ n))
        self.t_tilts = f(self.tilts)
        self.env = np.maximum(envelope(frame.crystal, self.uhkl, opt.energy_eV), 1e-9)
        self.t_env = f(self.env)
        self.x = torch.nn.Parameter(torch.zeros(len(self.uhkl), 2, device=self.dev))
        self.xa = torch.nn.Parameter(torch.zeros_like(self.x), requires_grad=opt.absorption == "free")
        self.t_free = f(np.c_[np.ones(len(own)), np.zeros(len(own)) if opt.centro else ~own])  # real and imaginary parts
        self.kappa = torch.nn.Parameter(f(0.0), requires_grad=opt.absorption == "proportional")
        self.log_s = torch.nn.Parameter(torch.zeros(1, device=self.dev))
        self.D, self.t_nodes = [np.eye(3)], None
        self._fields()
        self.bend_shift = 0.0
        self.set_stacks(stacks or self.perfect_stacks())

    _fields, _bend = LarbedModel._fields, LarbedModel._bend

    def perfect_stacks(self, most=12):
        return [self.layer.perfect(k, s) for s in (1, -1) for k in range(2, most + 1)]

    def set_stacks(self, stacks, shares=None):
        """The film: stacks are tuples of (orientation, position), from the side where the beam enters."""
        self.stacks = list(stacks)
        N = np.array([len(s) for s in stacks], float)
        w = np.exp(-.5 * ((N - 7) / 2.5) ** 2) if shares is None else np.asarray(shares)
        self.t_N = torch.as_tensor(N, dtype=torch.float32, device=self.dev)
        lw = torch.as_tensor(np.log(np.maximum(w / w.sum(), 1e-6)), dtype=torch.float32, device=self.dev)
        self.log_w = torch.nn.Parameter(lw)
        self.tree = sorted({s[:k] for s in stacks for k in range(1, len(s) + 1)}, key=len)
        self.ends = {}
        for i, s in enumerate(stacks):
            self.ends.setdefault(s, []).append(i)

    def potentials(self):
        """(V, V') of the unique reflections: elastic and absorptive potential.  The mean absorption V'_0 is left out: for a
        film it only changes the shares of thin and thick stacks."""
        x, a = self.x * self.t_free, self.xa * self.t_free
        v = torch.complex(x[:, 0], x[:, 1]) * self.t_env
        if self.opt.absorption == "proportional":
            return v, self.kappa * v
        return v, torch.complex(a[:, 0], a[:, 1]) * self.t_env if self.opt.absorption == "free" else None

    def u(self):
        with torch.no_grad():
            return self.potentials()[0].cpu().numpy()

    def slices(self, v, sign=1):
        """Transmission matrices of the slices of one layer (slices, beams, beams); v: result of potentials()."""
        def matrix(p):
            u = p[self.t_idx]
            u = torch.where(self.t_con, u.conj(), u)
            V = torch.zeros(len(self.dhk), self.opt.slices, dtype=C64, device=self.dev).index_add(0, self.t_col, u[:, None]
                                                                                                 * self.Z)
            return (V[self.t_neg] if sign < 0 else V)[self.t_inv].permute(2, 0, 1)
        f = np.pi / self.K / self.cos * self.dz
        a = 1j * f * matrix(v[0])
        return torch.linalg.matrix_exp(a if v[1] is None else a - f * matrix(v[1]))

    def propagator(self, t):
        """Free propagation over one slice for beam tilts t (mrad), in double precision."""
        t = torch.tan(t.double() * 1e-3)
        k = torch.cat([t, torch.ones_like(t[:, :1])], 1)
        k = k / k.norm(dim=1, keepdim=True) * self.K
        p = k @ self.nv
        s = -p[:, None] + torch.sqrt(p[:, None] ** 2 - 2 * k @ self.gp.T - self.gp2)
        return torch.exp(2j * np.pi * s * self.dz).to(C64)

    def add(self, psi, T, P, pos):
        """One more layer at the lateral position pos."""
        psi = psi * self.S[pos].conj()
        for j in range(len(T)):
            psi = (psi @ T[j].T) * P
        return psi * self.S[pos]

    def nodes(self, i, n=5):
        """Beam directions inside the beam for the patterns i: tilts (patterns, nodes, 2) and weights."""
        t = self.t_tilts[i]
        if "tilt" in self.opt.field:
            t = t + self.f_B[i] @ self.field_tilt
        if not len(self.opt.bend):
            return t[:, None], torch.ones(1, device=self.dev)
        x = np.linspace(-1.9, 1.9, n)
        w = np.exp(-x ** 2 / 2)
        x = torch.as_tensor(x + self.bend_shift, dtype=torch.float32, device=self.dev)
        return t[:, None] + x[None, :, None] * self._bend(i)[:, None], torch.as_tensor(w / w.sum(), dtype=torch.float32,
                                                                                      device=self.dev)

    def shares(self, i):
        """Shares of the stacks for the patterns i, (patterns, stacks)."""
        lw = self.log_w[None].expand(len(i), -1)
        if "thickness" in self.opt.field:
            lw = lw + (self.f_B[i] @ self.field_thick) * (self.t_N - 7)
        return torch.softmax(lw, 1)

    def intensities(self, i):
        """Intensities (patterns, rods), incident beam = 1."""
        i = torch.as_tensor(np.asarray(i), device=self.dev) if not torch.is_tensor(i) else i
        v = self.potentials()
        T = {s: self.slices(v, s) for s in {a for s in self.tree for a, _ in s[-1:]}}
        t, w = self.nodes(i)
        P = self.propagator(t.reshape(-1, 2))
        start = torch.zeros(len(P), len(self.hk), dtype=C64, device=self.dev)
        start[:, 0] = 1
        out, wave = [None] * len(self.stacks), {}
        for s in self.tree:
            psi = self.add(wave[s[:-1]] if len(s) > 1 else start, T[s[-1][0]], P, s[-1][1])
            wave[s] = psi
            if s in self.ends:
                I = torch.einsum("pxb,x->pb", (psi.real ** 2 + psi.imag ** 2).reshape(len(i), len(w), -1), w)
                for j in self.ends[s]:
                    out[j] = I
        return torch.einsum("spb,ps->pb", torch.stack(out), self.shares(i))

    def local(self, patterns=None):
        i = torch.arange(len(self.tilts), device=self.dev) if patterns is None else torch.as_tensor(patterns)
        up = torch.tensor([float(s[0][0] > 0) for s in self.stacks], device=self.dev)
        with torch.no_grad():
            w = self.shares(i)
            b = self._bend(i) if len(self.opt.bend) else torch.zeros(len(i), 2, device=self.dev)
            m = w @ up
            return dict(tilt=(self.f_B[i] @ self.field_tilt).cpu().numpy(),
                        thickness=(w @ self.t_N * self.layer.d).cpu().numpy(),
                        twins=torch.stack([m, 1 - m], 1).cpu().numpy(), bend=b.cpu().numpy())


# -------------------------------------------------------------------------------------------------- choice of the stacks
def all_stacks(layer, kind, most):
    """Every stack of 2 ... most layers: "faults": the orientation is the same in the whole stack, each layer sits in any
    of the other lateral positions; "any": each layer may be rotated, too."""
    out, last = [], [((1, 0),), ((-1, 0),)]
    for _ in range(most - 1):
        last = [s + ((a, (s[-1][1] + d) % layer.n),) for s in last for a in ((1, -1) if kind == "any" else (s[0][0],))
                for d in layer.steps]
        out += last
    return out


def choose_stacks(fit, kind="faults", most=10, count=12, patterns=230, progress=None, stop=None):
    """The stacks that explain the data, by matching pursuit: all stackings are calculated with the present structure
    factors and maps; three at a time are added where they reduce the misfit most, their shares are fitted (>= 0).
    Returns [(stack, share)]."""
    from scipy.optimize import nnls
    m = fit.model
    cand = all_stacks(m.layer, kind, most)
    n = len(m.tilts)
    sel = np.arange(0, n, max(1, n // patterns))
    i = torch.as_tensor(sel, device=m.dev)
    use = fit.use[sel]
    rods = np.flatnonzero(use.any(0))
    tr = torch.as_tensor(rods, device=m.dev)
    Y = fit.I_np[sel][:, rods]
    W = np.sqrt(fit.w.cpu().numpy()[sel][:, rods])
    nb, by = len(rods), {}
    for s in cand:
        by.setdefault(s[:-1], []).append(s)
    O = np.empty((len(cand), *Y.shape), np.float16)
    at, done = {s: k for k, s in enumerate(cand)}, [0]
    with torch.no_grad():
        v = m.potentials()
        T = {s: m.slices(v, s) for s in (1, -1)}
        t, w = m.nodes(i)
        P = m.propagator(t.reshape(-1, 2))

        def grow(s, psi):
            if stop and stop():
                raise InterruptedError
            for c in by.get(s, ()):
                q = m.add(psi, T[c[-1][0]], P, c[-1][1])
                I = torch.einsum("pxb,x->pb", (q.abs() ** 2).reshape(len(i), len(w), -1)[..., tr], w)
                O[at[c]] = I.cpu().numpy()
                done[0] += 1
                if progress and done[0] % 100 == 0:
                    progress(done[0] / len(cand), f"stackings: {done[0]} of {len(cand)}")
                grow(c, q)
        for a in (1, -1):
            e = torch.zeros(len(P), len(m.hk), dtype=C64, device=m.dev)
            e[:, 0] = 1
            grow(((a, 0),), m.add(e, T[a], P, 0))
    Bg = np.tile(np.eye(nb), (len(sel), 1))                                       # constant background of every rod
    act, rob = [], np.ones_like(Y)
    for k in range(count):
        for _ in range(3):
            w_ = (W * np.sqrt(rob)).ravel()
            X = np.c_[O[act].reshape(len(act), Y.size).T.astype(float), Bg] if act else Bg
            c, _r = nnls(X * w_[:, None], Y.ravel() * w_, maxiter=20 * X.shape[1])
            M = (X @ c).reshape(Y.shape)
            rob = 1 / (1 + ((M - Y) * W) ** 2 / 64) ** 2
        share = c[:len(act)]
        if k == count - 1:
            break
        act = [a for a, x in zip(act, share) if x > 0]
        ww = (W ** 2 * rob).astype(np.float32)
        R, gain = ((Y - M) * ww).astype(np.float32), []
        for a in range(0, len(cand), 1000):
            g = O[a:a + 1000].astype(np.float32)
            g -= (np.einsum("stb,tb->sb", g, ww) / np.maximum(ww.sum(0), 1e-9))[:, None]
            num = np.einsum("stb,tb->s", g, R)
            gain.append(np.where(num > 0, num ** 2 / np.maximum(np.einsum("stb,tb->s", g * g, ww), 1e-12), 0))
        act += [a for a in np.argsort(-np.concatenate(gain))[:3] if a not in act]
    tot = share.sum()
    return sorted([(cand[a], float(x / tot)) for a, x in zip(act, share) if x > .004 * tot], key=lambda q: -q[1])


# -------------------------------------------------------------------------------------------------- the fit
class LayerFit(Fit):
    """Fit of a :class:`LayerModel`; used like :class:`fit.Fit`.

    Before the structure factors are touched, the film is determined with those of the known structure: maps of the
    uneven specimen, then the stacking, then maps and shares again.  film: file that keeps this result, so that many
    starts (also of different jobs) share it."""

    def __init__(self, frame, inten, mopt, fopt: FitOptions, thickness=70.0, device=None, film=None, progress=None,
                 stop=None, stacks=None):
        self.frame, self.o, self.inten = frame, fopt, inten
        self.model = m = LayerModel(frame, inten.tilts, mopt, device=device)
        dev = m.dev
        col = same_spot(frame, inten.hkl, m.hkl, True)
        self.col = col
        I, sg = np.where(col >= 0, inten.I[:, col], 0.0), np.where(col >= 0, inten.sigma[:, col], 1.0)
        use = np.where(col >= 0, inten.valid[:, col], False) & np.isfinite(I) & np.isfinite(sg)
        if not fopt.use_000:
            use[:, 0] = False
        g = np.linalg.norm(m.gp.cpu().numpy(), axis=1)
        if fopt.g_data:
            use &= g <= fopt.g_data
        if not use.any():
            raise ValueError("no measured reflection can be compared with the model")
        self.norm = float(np.quantile(I[use], 0.9999))
        I, sg = np.where(use, I, 0) / self.norm, np.where(use, sg, 1) / self.norm
        w = use / (np.minimum(sg, 1e3) ** 2 + (fopt.rel_error * I) ** 2 + fopt.floor ** 2)
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
        self.I, self.w, self.use, self.n_obs, self.I_np = f(I), f(w), use, int(use.sum()), I
        self.kin, self.s = None, 1.0
        self.wp, self.kin_raw = self.w, None
        if fopt.loss != "squares":
            raise ValueError("the layer model fits weighted squares only (loss 'squares')")
        self.log_bg = torch.nn.Parameter(torch.full((len(m.hkl),), -4.0, device=dev), requires_grad=fopt.background)
        self.ref = frame.crystal.ug(m.uhkl, mopt.energy_eV)
        self.thickness0, self.epoch, self.history, self.notes = thickness, 0, [], []
        self.film(film, progress, stop, stacks)
        self.start(fopt.start, fopt.seed)
        self._optimizer()

    # ---------------------------------------------------------------- the film
    FILM = ("log_w", "log_s", "field_tilt", "field_thick", "bend", "field_bend")

    def film(self, path=None, progress=None, stop=None, stacks=None):
        m, o = self.model, self.model.opt
        if path and os.path.exists(path):
            z = load_npz(path)
            m.set_stacks([stack_parse(str(t)) for t in z["stacks"]])
            for k in self.FILM:
                getattr(m, k).data = torch.as_tensor(z[k], device=m.dev)
            self.log_bg.data = torch.as_tensor(z["log_bg"], device=m.dev)
            self.notes = [str(n) for n in z["notes"]]
            return
        t0 = time.time()
        say = lambda f, t: progress and progress(f, t)
        self.set_u(self.ref)
        m.set_stacks(stacks or m.perfect_stacks(), None)
        if stacks is None:
            w = np.exp(-.5 * ((m.t_N.cpu().numpy() * m.layer.d - self.thickness0) / (.35 * self.thickness0)) ** 2) + 1e-4
            m.log_w.data = torch.as_tensor(np.log(w / w.sum()), dtype=torch.float32, device=m.dev)
        self.first_scale()
        r0 = self._settle(24, lambda f, t: say(.35 * f, "film, maps: " + t), stop)
        self.notes.append("perfect stacks of both orientations: R %.1f %%" % (100 * r0))
        if o.stacking != "perfect" and stacks is None:
            most = o.max_layers or (7 if o.stacking == "any" else 10)
            ch = choose_stacks(self, o.stacking, most, progress=lambda f, t: say(.35 + .4 * f, t), stop=stop)
            have = {s for s, _ in ch}
            p = [s for s in m.perfect_stacks() if s not in have]
            m.set_stacks([s for s, _ in ch] + p, np.r_[[x for _, x in ch], np.full(len(p), .05 / len(p))])
            r1 = self._settle(24, lambda f, t: say(.75 + .25 * f, "film, shares: " + t), stop)
            self.notes.append("with stacking faults: R %.1f %%" % (100 * r1))
        self.trim()
        self.notes.append("%d stacks, mean thickness %.0f A, %.0f s" % (len(m.stacks), self.mean_thickness(),
                                                                         time.time() - t0))
        if path:
            tmp = "%s.%d.part.npz" % (path, os.getpid())
            np.savez(tmp, stacks=np.array([stack_name(s) for s in m.stacks]), log_bg=self.log_bg.detach().cpu().numpy(),
                     notes=np.array(self.notes), **{k: getattr(m, k).detach().cpu().numpy() for k in self.FILM})
            replace(tmp, path)

    def trim(self, least=.012):
        """Leave out stacks with next to no share."""
        m = self.model
        w = torch.softmax(m.log_w, 0).detach().cpu().numpy()
        k = np.flatnonzero(w >= min(least, w.max()))
        m.set_stacks([m.stacks[i] for i in k], w[k])

    def _groups(self, fast):
        """Parameter groups of the film; fast: while it is being determined."""
        m, k = self.model, (5.0 if fast else 1.0) * self.o.lr_geometry / .01
        fld = m.opt.field
        G = [(m.log_w, .04 * (3 if fast else 1)), (m.log_s, .02), (self.log_bg, .03 * (3 if fast else 1) if
                                                                  self.o.background else 0),
             (m.field_tilt, .1 * k if "tilt" in fld else 0), (m.field_thick, .01 * k if "thickness" in fld else 0),
             (m.field_bend, .1 * k if "bend" in fld else 0), (m.bend, .1 * k if len(m.opt.bend) else 0)]
        for p, lr in G:
            p.requires_grad_(lr > 0)
        return [dict(params=[p], lr=lr) for p, lr in G if lr > 0]

    def first_scale(self):
        """Scale of the model by least squares on some patterns."""
        i = np.arange(0, len(self.I), max(1, len(self.I) // 60))
        with torch.no_grad():
            M, w, I = self.model.intensities(i), self.w[i], self.I[i]
            self.model.log_s.data[:] = torch.log(((w * M * I).sum() / (w * M * M).sum()).clamp_min(1e-9))

    def _settle(self, epochs, progress, stop):
        """Maps and shares with fixed structure factors."""
        m, rng = self.model, np.random.default_rng(1)
        m.x.requires_grad_(False)
        opt = torch.optim.Adam(self._groups(True))
        l0 = [g["lr"] for g in opt.param_groups]
        sub = np.arange(0, len(self.I), max(1, len(self.I) // 550))
        epochs = max(epochs, int(np.ceil(6 * epochs / max(1, round(len(sub) / (self.o.batch or 92))))))        # enough steps
        for e in range(epochs):
            if stop and stop():
                raise InterruptedError
            for g, l in zip(opt.param_groups, l0):
                g["lr"] = l * min(1, (e + 1) / 3, .05 + 2 * (epochs - e) / epochs)
            tot = self._pass(opt, rng, sub)
            progress((e + 1) / epochs, "R %.1f %%" % (100 * tot[1]))
        m.x.requires_grad_(True)
        return tot[1]

    # ---------------------------------------------------------------- start values
    def start(self, kind, seed=0):
        m = self.model
        if kind == "triplet_first":                     # the three-beam start needs the beam model
            kind = "patterson" if seed == 1 else "kinematic"
        if kind == "near_zero":
            kind = "patterson"
        rng = np.random.default_rng(seed)
        e = m.env
        sign = rng.choice([-1, 1], len(e)) if m.opt.centro else np.exp(2j * np.pi * rng.uniform(size=len(e)))
        if kind == "structure":
            u = self.ref
        elif kind == "disturbed":
            u = self.ref * rng.uniform(.6, 1.4, len(e))
        elif kind == "patterson":
            u = .3 * e + 0j
        elif kind in ("kinematic", "random"):
            u = .5 * e * sign
            if kind == "kinematic":
                u = np.where(np.isfinite(self.magnitudes()), np.nan_to_num(self.magnitudes()), .5 * e) * sign
        elif kind == "triplet":
            raise ValueError("the start from three-beam interference needs the beam model (not the layer model)")
        else:
            raise ValueError(f"unknown start {kind}")
        self.set_u(u)
        self.u_start = np.asarray(u, complex).copy()

    def magnitudes(self):
        """|U| from the largest intensity of each rod close to the reflection (NaN: out of reach of the scan)."""
        if getattr(self, "_mag", None) is None:
            m = self.model
            s, look = np.abs(excitation(self.frame, m.H, self.inten.tilts, m.K)), {tuple(h): i for i, h in enumerate(
                m.hk.tolist())}
            idx, acc = m.t_idx.cpu().numpy(), [[] for _ in m.uhkl]
            bg = np.array([np.quantile(self.I_np[q, r], .05) if (q := self.use[:, r]).any() else 0.0 for r in range(len(m.hk))])
            raw = np.where(self.col >= 0, self.inten.I[:, self.col], np.nan) / self.norm             # clipped maxima, too: they
            fine = np.isfinite(raw) & (self.use | (raw > .3))                                        # are lower limits
            for j, (a, b, _) in enumerate(m.H.tolist()):
                r = look.get((a, b))
                if r:
                    k = (s[:, j] < .006) & fine[:, r]
                    if k.sum() >= 3:
                        acc[idx[j]].append(max(float(np.mean(raw[k, r])) - bg[r], 0))
            v = np.array([np.sqrt(np.mean(a)) if a else np.nan for a in acc])
            ok = np.isfinite(v)
            self._mag = v * np.sqrt((m.env[ok] ** 2).sum() / max((v[ok] ** 2).sum(), 1e-12))
        return self._mag

    def reached(self, limit=.006):
        """Structure factors whose reflections come to the Ewald sphere in the scan."""
        s = np.abs(excitation(self.frame, self.model.uhkl, self.inten.tilts, self.model.K)).min(0)
        g = np.linalg.norm(self.frame.g(self.model.uhkl), axis=1)
        return (s < limit) & (g <= self.model.opt.gmax)

    # ---------------------------------------------------------------- optimisation
    def _optimizer(self):
        m, o = self.model, self.o
        m.x.requires_grad_(True)
        m.kappa.requires_grad_(m.opt.absorption == "proportional")
        m.xa.requires_grad_(m.opt.absorption == "free")
        gr = [dict(params=[m.x], lr=1.5 * o.lr)] + self._groups(False)
        if m.opt.absorption == "proportional":
            gr.append(dict(params=[m.kappa], lr=o.lr_geometry))
        elif m.opt.absorption == "free":
            gr.append(dict(params=[m.xa], lr=.3 * o.lr))
        self.opt = torch.optim.Adam(gr)
        self.lr0 = [g["lr"] for g in self.opt.param_groups]

    def _loss(self, p, sums=None):
        M = self.model.intensities(p) * torch.exp(self.model.log_s)
        if self.o.background:
            M = M + torch.exp(self.log_bg)[None]
        I, w = self.I[p], self.w[p]
        d2 = w * (M - I) ** 2
        lim = (self.o.robust or 8.0) ** 2
        d2 = d2 / (1 + d2 / lim)
        if sums is not None:
            with torch.no_grad():
                sums[0] += float(((M - I).abs() * (w > 0)).sum())
                sums[1] += float((I * (w > 0)).sum())
        return d2.sum() / (w > 0).sum().clamp_min(1)

    def _pass(self, opt, rng, patterns):
        sums, tot, size = [0.0, 0.0], [], self.o.batch or 92
        for b in np.array_split(rng.permutation(patterns), max(1, round(len(patterns) / size))):
            opt.zero_grad()
            self.model.bend_shift = float(rng.uniform(-.3, .3)) if len(self.model.opt.bend) else 0.0
            L = self._loss(np.sort(b), sums)
            (L + self._penalty()).backward()
            opt.step()
            tot.append(float(L.detach()))
        self.model.bend_shift = 0.0
        return float(np.mean(tot)), sums[0] / max(sums[1], 1e-20)

    def _penalty(self):
        m, r = self.model, 0.0
        for f, unit in ((m.field_tilt, 5.0), (m.field_thick, .3), (m.field_bend, 5.0)):
            if f.requires_grad:
                r = r + ((m.f_D @ f / unit) ** 2).sum() / len(m.f_B.T) + 1e-3 * ((f / unit) ** 2).mean()
        r = .01 * self.o.field_smooth * r + 2 * self.o.prior * ((m.x ** 2).sum(1).mean() + 25 * (m.xa ** 2).sum(1).mean())
        if getattr(self.o, "l1", 0) > 0:
            r = r + self.o.l1 * self.sparsity(m.potentials()[0])
        return r

    def step_epoch(self, rng):
        o, n = self.o, max(1, self.o.epochs)
        f = min(1.0, (self.epoch + 1) / 2) if self.epoch < .6 * n else .05 + .95 * max(0, n - self.epoch) / (.4 * n)
        far = o.start in ("random", "kinematic", "patterson") and self.epoch < .25 * n       # the film waits
        for j, (g, l) in enumerate(zip(self.opt.param_groups, self.lr0)):
            g["lr"] = l * f * (0.0 if far and j > 0 else 1.0)
        every = max(1, round(len(self.I) / 550))                                  # a different part of a large scan each time
        p = np.arange(self.epoch % every, len(self.I), every)
        L, R = self._pass(self.opt, rng, p)
        self.epoch += 1
        self.history.append([L, R, self.mean_thickness(), 0.0, 0.0, float(self.model.kappa.detach())])
        return L

    def evaluate(self, patterns=None):
        """Misfit of the same patterns every time (comparison of starts)."""
        p = np.arange(0, len(self.I), max(1, len(self.I) // 180)) if patterns is None else np.asarray(patterns)
        with torch.no_grad():
            n = [(float(self._loss(q)), int((self.w[q] > 0).sum())) for q in np.array_split(p, max(1, len(p) // 92))]
        return sum(a * b for a, b in n) / max(1, sum(b for _, b in n))

    def mean_thickness(self):
        with torch.no_grad():
            m = self.model
            return float((m.shares(torch.arange(len(m.tilts), device=m.dev)) @ m.t_N).mean() * m.layer.d)

    # ---------------------------------------------------------------- results
    def on_data(self):
        m, out = self.model, np.full(self.inten.I.shape, np.nan)
        with torch.no_grad():
            M = torch.cat([m.intensities(q) for q in np.array_split(np.arange(len(self.I)), max(1, len(self.I) // 92))])
            M = M * torch.exp(m.log_s) + (torch.exp(self.log_bg)[None] if self.o.background else 0)
        j = np.flatnonzero(self.col >= 0)
        out[:, self.col[j]] = M.cpu().numpy()[:, j] * self.norm
        return out

    def result(self):
        m = self.model
        u, idx, con = m.u(), m.t_idx.cpu().numpy(), m.t_con.cpu().numpy()
        H = m.H
        k = np.flatnonzero((H[:, 0] > 0) | ((H[:, 0] == 0) & ((H[:, 1] > 0) | ((H[:, 1] == 0) & (H[:, 2] > 0)))))
        full = lambda v: np.where(con[k], np.conj(v[idx[k]]), v[idx[k]])
        rch = self.reached()
        a, b, w = u[rch], self.ref[rch], m.mult[rch]
        cc = float((w * (a * b.conj()).real).sum() / np.sqrt((w * abs(a) ** 2).sum() * (w * abs(b) ** 2).sum() + 1e-30))
        g, rows = np.linalg.norm(self.frame.g(m.uhkl), axis=1), []
        for lo, hi in zip((0, .5, .9, 1.3), (.5, .9, 1.3, 1.8)):
            q = rch & (g > lo) & (g <= hi)
            if q.any():
                c = float((m.mult * (u * self.ref.conj()).real)[rch].sum() / max((m.mult * abs(u) ** 2)[rch].sum(), 1e-30))
                rows.append(dict(lo=lo, hi=hi, n=int(q.sum()), R=float((m.mult * abs(c * u - self.ref))[q].sum() /
                                                                       (m.mult * abs(self.ref))[q].sum()),
                                 cc=float((m.mult * (u * self.ref.conj()).real)[q].sum() / np.sqrt(
                                     (m.mult * abs(u) ** 2)[q].sum() * (m.mult * abs(self.ref) ** 2)[q].sum() + 1e-30))))
        with torch.no_grad():
            kap = float(m.kappa) if m.opt.absorption == "proportional" else 0.0
            va = m.potentials()[1]
            va = 0 * u if va is None else va.cpu().numpy()
            w_ = torch.softmax(m.log_w, 0).cpu().numpy()
        return dict(u=full(u), u_aligned=full(u), u_absorptive=full(va), u_start=full(self.u_start),
                    u_model=full(self.ref), hkl=H[k], reached=rch[idx[k]], unique=idx[k], shells=rows, cc=cc,
                    history=np.array(self.history), thickness=self.mean_thickness(), stacks=np.array([stack_name(s) for s in
                                                                                                 m.stacks]),
                    stack_shares=w_, spread=0.0, convergence=0.0, kappa=kap, scale=float(torch.exp(m.log_s.detach())) *
                    self.norm, n_obs=self.n_obs, bend=m.bend.detach().cpu().numpy(),
                    background=np.exp(self.log_bg.detach().cpu().numpy()) * self.norm if self.o.background else 0.0,
                    **{"local_" + k_: v for k_, v in m.local().items()})

    def _same(self, z):
        return z["p_x"].shape == tuple(self.model.x.shape)

    def restore(self, path):
        z = load_npz(path)
        if "stacks" not in z or not self._same(z):
            raise ValueError("the checkpoint belongs to another model")
        self.model.set_stacks([stack_parse(str(t)) for t in z["stacks"]])
        self._optimizer()
        meta = json.loads(str(z["meta"]))
        for k, v in self.model.named_parameters():
            v.data = torch.as_tensor(z["p_" + k], dtype=v.dtype, device=v.device).reshape(v.shape)
        self.log_bg.data = torch.as_tensor(z["p_log_bg"], dtype=self.log_bg.dtype, device=self.log_bg.device)
        self.epoch, self.history = meta["epoch"], z["history"].tolist()
        if os.path.exists(str(path) + ".opt"):
            self.opt.load_state_dict(torch.load(str(path) + ".opt", map_location=self.model.dev, weights_only=True))
        return self

# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Dynamical diffraction model of LARBED data with strong and weak beams, differentiable, for CPU and GPU (torch).

Strong beams s are coupled exactly, d psi / dz = i pi / K_n A psi, A_gh = U_(g-h), A_gg = K^2 - |K + g|^2 = 2 K s_g.
Weak beams w are eliminated to first order (Bethe potentials; for the scattering matrix: Wang & De Graef,
Ultramicroscopy 160, 35 (2016)):

    A'_gg' = A_gg' - sum_w U_(g-w) U_(w-g') / (A_ww - a_gg'),
        a_gg' = 0                      method "bethe"      (their eq. 7)
        a_gg' = A_g'g'                 method "wang"       (their eq. 20; not Hermitian)
        a_gg' = (A_gg + A_g'g') / 2    method "symmetric"  (Hermitian mean of eq. 20, default)

The amplitudes of the weak beams follow from the strong ones (their eqs. 17, 18 to first order, including the
boundary term psi_w(0) = 0, which gives the kinematic limit):

    psi_w(t) = - sum_g U_(w-g) / (A_ww - A_gg) psi_g(t) + exp(i pi t A_ww / K_n) U_w / (A_ww - A_00)

so measured weak reflections enter the fit as well, and with them structure factors of higher order.
"""
from __future__ import annotations

import ctypes
import warnings
from dataclasses import dataclass

import numpy as np
import torch

from . import _clib
from . import crystal as cr

TAYLOR, THETA = 12, 2.5


class _Evolve(torch.autograd.Function):
    """psi(t_j) = exp(i c t_j A) e_0 for increasing t_j: Taylor steps applied to the vector, exact adjoint.

    A (B, n, n) complex, c (B,) real, t (T,) or (T, B) real -> psi (T, B, n).  Cost O(n^2) per step instead of the
    O(n^3) of a matrix exponential; the gradient with respect to A is one matrix product."""

    @staticmethod
    def forward(ctx, A, c, t):
        B, n, _ = A.shape
        t = t if t.dim() == 2 else t[:, None].expand(-1, B)
        norm = (A.abs().sum(2).amax(1) * c)
        psi = torch.zeros(B, n, 1, dtype=A.dtype, device=A.device)
        psi[:, 0] = 1
        out, W, H, prev = [], [], [], torch.zeros_like(t[0])
        for tj in t:
            dt = tj - prev
            s = max(1, int(torch.ceil((norm * dt.abs()).max() / THETA)))
            h = dt / s
            X = (1j * c * h)[:, None, None]
            for _ in range(s):
                w, ws, y = psi, [psi], psi
                for k in range(1, TAYLOR + 1):
                    w = torch.bmm(A, w) * (X / k)
                    y = y + w
                    if k < TAYLOR:
                        ws.append(w)
                W.append(torch.cat(ws, 2))                 # w_0 ... w_(K-1)
                psi = y
            H.append((s, h))
            out.append(psi[..., 0])
            prev = tj
        ctx.W, ctx.H, ctx.shape2 = W, H, None
        ctx.save_for_backward(A, c, t)
        psi = torch.stack(out)
        ctx.psi = psi
        return psi

    @staticmethod
    def backward(ctx, gY):
        A, c, t = ctx.saved_tensors
        AH = A.conj().transpose(1, 2)
        GA = torch.zeros_like(A)
        lam = torch.zeros(A.shape[0], A.shape[1], 1, dtype=A.dtype, device=A.device)
        i = len(ctx.W)
        fac = 1.0 / torch.arange(1, TAYLOR + 1, device=A.device, dtype=c.dtype)
        for j in range(len(ctx.H) - 1, -1, -1):
            lam = lam + gY[j][..., None]
            s, h = ctx.H[j]
            Xc = (-1j * c * h)[:, None, None]
            for _ in range(s):
                i -= 1
                cs, q = [], lam
                for k in range(TAYLOR, 0, -1):             # cotangents of w_k
                    cs.append(q * fac[k - 1])
                    q = lam + torch.bmm(AH, q) * (Xc / k)
                GA = torch.baddbmm(GA, torch.cat(cs[::-1], 2) * Xc, ctx.W[i].conj().transpose(1, 2))
                lam = q
        d = torch.stack([torch.bmm(A, p[..., None])[..., 0] for p in ctx.psi])       # A psi(t_j)
        e = (gY.conj() * 1j * d).real.sum(2)
        gt = e * c
        ctx.W = None
        return GA, (e * t).sum(0), gt


class _EvolveCPU(torch.autograd.Function):
    """The same in C (complex64 on the CPU): every pattern with its own number of beams and steps."""

    @staticmethod
    def forward(ctx, A, c, t):
        A, c, t = A.resolve_conj().contiguous(), c.contiguous(), t.contiguous()
        B, n, _ = A.shape
        psi = torch.empty((len(t), B, n), dtype=torch.complex64)
        _c().evolve(_ptr(A), B, n, _ptr(c), _ptr(t), len(t), _ptr(psi))
        ctx.save_for_backward(A, c, t)
        return psi

    @staticmethod
    def backward(ctx, gY):
        A, c, t = ctx.saved_tensors
        B, n, _ = A.shape
        gY = gY.resolve_conj().contiguous()
        GA, d = torch.empty_like(A), torch.empty_like(gY)
        _c().evolve_adjoint(_ptr(A), B, n, _ptr(c), _ptr(t), len(t), _ptr(gY), _ptr(GA), _ptr(d))
        e = (gY.conj() * 1j * d).real.sum(2)
        return GA, (e * t).sum(0), e * c


def _ptr(x):
    return ctypes.c_void_p(x.data_ptr())


def _c():
    return _clib.optional("_evolve", "-fopenmp") or _clib.optional("_evolve")


def evolve(A, c, t):
    t = t if t.dim() == 2 else t[:, None].expand(-1, A.shape[0])
    if A.device.type == "cpu" and A.dtype == torch.complex64 and _c() is not None:
        return _EvolveCPU.apply(A, c.to(torch.float32), t.to(torch.float32))
    return _Evolve.apply(A, c, t)


@dataclass
class ModelOptions:
    kind: str = "beams"              # "layers": layered film, propagated layer by layer with any stacking (layers.py)
    energy_eV: float = 200e3
    gmax: float = 1.0                # strong and weak beams up to this |g| (1/Angstrom)
    s_strong: float = 0.02           # |s_g| of strong beams (1/Angstrom), selection "excitation"
    s_weak: float = 0.06             # |s_g| of weak beams; 0: no weak beams
    selection: str = "excitation"    # "coupling": criterion of Wang & De Graef, eq. 21, with c_strong, c_weak; "data":
                                     # by the measured intensity of the reflection in (or next to) this pattern
    i_strong: float = 0.05           # selection "data": strong from this share of the largest diffracted intensity,
    i_weak: float = 0.005            # weak from this one; with laue=True only within |s_g| <= s_weak
    c_strong: float = 40.0
    c_weak: float = 120.0
    method: str = "symmetric"        # bethe | wang | symmetric
    absorption: str = "proportional"  # none | proportional (V' = kappa V) | free (as larbed-ann)
    centro: bool = False             # real U_g (centre of inversion at the origin)
    thickness_points: int = 1        # > 1: incoherent mean over a Gaussian thickness distribution
    thickness_nodes: tuple = ()      # fixed thicknesses (Angstrom) whose shares are fitted (thickness histogram)
    chunk: int = 128                 # patterns per batch
    laue: bool = False               # reflections of all Laue zones (3D), not only of the zone [uvw]
    rods: bool = False               # reflections with the same transverse vector are one diffracted beam
    twins: tuple = ()                # further domains side by side: 3 x 3 matrices T, reflection h of the main domain
                                     # coincides with h T of the twin; their shares of the area are fitted
    bend: tuple = ()                 # film bent about one axis inside the beam: start value (x, y) in mrad of the rms
                                     # spread of its orientation, as a vector along the spread; () = flat
    bend_nodes: int = 7
    field: tuple = ()                # quantities that vary smoothly with the beam tilt, because the beam moves over the
                                     # specimen while it is tilted: "tilt" (of the crystal), "thickness", "twins", "bend"
    field_step: float = 30.0         # distance of the control points of these maps (mrad)
    field_range: float = 0.0         # they cover |tilt| <= field_range (mrad); 0: from the data
    stacking: str = "faults"         # kind "layers": perfect | faults (within each twin) | any (rotated layers, too)
    max_layers: int = 0              # thickest stack tried (0: 10, with "any" 7); perfect stacks up to 12
    slices: int = 6                  # slices per layer
    gmax_u: float = 1.6              # structure factors up to this |g| are fitted
    symmetry: bool = True            # equivalent structure factors are equal (point group of the crystal)
    convergence: float = 0.0         # semi-angle of the illumination cone in mrad (start value if it is refined)


def twin_rotations(frame, twins):
    """Rotations D (identity first) of the lattices of the twins: g_twin(h T) = D g(h T) = g(h)."""
    B, out = frame.axes @ frame.crystal.rec, [np.eye(3)]           # columns of B: a*, b*, c* in the frame
    for T in twins:
        D = B @ np.linalg.inv(B @ np.asarray(T, float).T)
        if np.abs(D @ D.T - np.eye(3)).max() > 1e-3:
            raise ValueError("twin matrix is not a symmetry of the lattice metric")
        out.append(D)
    return out


def excitation(frame, hkl, tilts, K, D=np.eye(3)):
    """Excitation errors s_g (1/Angstrom), (tilts, reflections)."""
    g, k = frame.g(hkl), K * cr.directions(tilts) @ D
    return (-(2 * k @ g.T) - (g ** 2).sum(1)) / (2 * K)


def envelope(crystal, hkl, energy_eV):
    """Expected |U_g| of randomly placed atoms (Wilson statistics): needs the composition only."""
    s = np.linalg.norm(crystal.g(hkl), axis=1)
    v = sum(cr.fe(e, s) ** 2 * np.exp(-4 * np.pi ** 2 * u * s ** 2) for e, u in zip(crystal.symbols, crystal.uiso))
    return np.sqrt(v) * cr.gamma(energy_eV) / (np.pi * crystal.volume)


def measured_strength(inten, tilts=None):
    """Measured intensities relative to the largest diffracted one, for the choice of the beams: median over each
    pattern and its four neighbours in tilt; gaps are filled from there, clipped intensities count as 1."""
    from scipy.spatial import cKDTree
    I, t = np.where(inten.valid & np.isfinite(inten.I), inten.I, np.nan), inten.tilts
    diff = inten.hkl.any(1)
    top = np.nanquantile(I[:, diff], .9999)
    clip = ~inten.valid & (np.nan_to_num(inten.I) > .3 * top)
    q = t if tilts is None else np.atleast_2d(tilts)
    _, n = cKDTree(t).query(q, k=min(5, len(t)))
    n = n.reshape(len(q), -1)
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r = np.nanmedian(I[n], 1) / top
    return np.where(np.isnan(r) & clip[n].any(1), 1.0, np.clip(r, 0, None))


def beam_limits(frame, hkl, o):
    """Largest |s_g| (1/Angstrom) of strong and of weak beams for every reflection; None for the selection "data"."""
    n = len(hkl)
    if o.selection == "coupling":                              # |s| / (lambda |U|) <= c, with the largest coupling of
        e = envelope(frame.crystal, (hkl[:, None] - hkl[None]).reshape(-1, 3), o.energy_eV).reshape(n, n)
        np.fill_diagonal(e, 0)                                 # the reflection to any other one
        m = np.maximum(e.max(1), 1e-12) * cr.wavelength(o.energy_eV)
        return o.c_strong * m, o.c_weak * m
    if o.selection == "excitation":
        return np.full(n, o.s_strong), np.full(n, o.s_weak)
    return None


def select_beams(frame, hkl, s, o, strength=None):
    """Strong and weak beams, two boolean arrays (patterns, reflections), from the excitation errors s.

    strength (selection "data"): measured relative intensities of these reflections, NaN where nothing was measured;
    there the limits of |s_g| decide."""
    s = np.abs(s)
    if o.selection == "data":
        if strength is None:
            raise ValueError("the selection by measured intensity needs the intensities (tab 2)")
        known = np.isfinite(strength)
        r = np.where(known, strength, 0)
        near = s <= o.s_weak if o.laue else np.ones(s.shape, bool)
        strong = np.where(known, (r >= o.i_strong) & near, s <= o.s_strong)
        weak = np.where(known, (r >= o.i_weak) & near, s <= o.s_weak)
    else:
        a, b = beam_limits(frame, hkl, o)
        strong, weak = s <= a, s <= b
    strong[:, ~hkl.any(1)] = True
    return strong, weak & ~strong


def same_spot(frame, hkl, ref, rods):
    """Index in hkl (measured reflections) of the spot in which the reflections ref appear; -1: not measured."""
    from scipy.spatial import cKDTree
    n = frame.normal
    tr = (lambda g: g - (g @ n)[:, None] * n) if rods else (lambda g: g)
    d, j = cKDTree(tr(frame.g(hkl))).query(tr(frame.g(ref)))
    return np.where(d < 2e-3, j, -1)


class LarbedModel(torch.nn.Module):
    """Intensities of the reflections hkl for beam tilts (mrad, in the frame), as a function of U_g, thickness etc.

    hkl: all reflections that may be strong or weak (000 first).  Use :func:`crystal.reflections`."""

    def __init__(self, frame, tilts, opt: ModelOptions, hkl=None, device=None, u0=None, thickness=400.0, data=None):
        super().__init__()
        self.frame, self.opt = frame, opt
        self.dev = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.D = twin_rotations(frame, opt.twins)
        if hkl is None and opt.laue:
            reach = max(opt.s_strong, opt.s_weak) if opt.selection != "coupling" else 0.03
            hkl = cr.reflections_3d(frame, opt.gmax, tilts, reach, opt.energy_eV, self.D)
        self.hkl = cr.reflections(frame, opt.gmax) if hkl is None else np.asarray(hkl)
        assert (self.hkl[0] == 0).all(), "000 must be the first reflection"
        self._domains()
        self.K = 1 / cr.wavelength(opt.energy_eV)
        self.tilts = np.atleast_2d(np.asarray(tilts, float))
        self._partners()
        self._select(data)
        self._unique()
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)
        self.g = f(frame.g(self.hkl))
        self.t_tilts = f(self.tilts)
        u0 = np.zeros(len(self.uhkl), complex) if u0 is None else np.asarray(u0)
        self.x = torch.nn.Parameter(f(np.c_[(u0 / self.env).real, (u0 / self.env).imag]))
        self.xa = torch.nn.Parameter(torch.zeros_like(self.x), requires_grad=opt.absorption == "free")
        self.kappa = torch.nn.Parameter(f(0.0), requires_grad=opt.absorption == "proportional")
        self.log_t = torch.nn.Parameter(f(np.log(thickness)))
        self.log_spread = torch.nn.Parameter(f(np.log(0.05)), requires_grad=opt.thickness_points > 1)
        nodes = tuple(opt.thickness_nodes)
        self.t_nodes = f(sorted(nodes)) if nodes else None
        w0 = -0.5 * ((np.log(sorted(nodes)) - np.log(thickness)) / 0.5) ** 2 if nodes else np.zeros(1)
        self.log_w = torch.nn.Parameter(f(w0), requires_grad=bool(nodes))
        self.offset = torch.nn.Parameter(f([0.0, 0.0]))     # mrad
        self.dtilt = torch.nn.Parameter(f(np.zeros((len(self.tilts), 2))), requires_grad=False)  # mrad, per frame
        self.tmap = torch.nn.Parameter(f(np.zeros((2, 2))))  # correction of the tilt map: tau = (1 + tmap) t + offset
        self.register_buffer("t_mid", self.t_tilts.mean(0))  # (about the centre of the scan)
        self.log_conv = torch.nn.Parameter(f(np.log(max(opt.convergence, 1e-3))), requires_grad=False)
        self.normal = f(getattr(frame, "normal", (0, 0, 1.0)))
        self._fields()
        self.per_thickness = False                            # True: intensities of every thickness node
        self._rods()

    def _fields(self):
        """Maps over the beam tilt: bicubic B-splines on a square grid of control points.  B: (patterns, points)."""
        o = self.opt
        unknown = set(o.field) - {"tilt", "thickness", "twins", "bend"}
        if unknown:
            raise ValueError(f"unknown field {unknown}")
        r, h = o.field_range or float(np.abs(self.tilts).max()), o.field_step
        n = int(np.ceil(r / h)) + 1
        c = np.arange(-n, n + 1) * h

        def spline(x):
            x = np.abs(x)
            return np.where(x < 1, 2 / 3 - x ** 2 + x ** 3 / 2, np.where(x < 2, (2 - x) ** 3 / 6, 0))
        bx, by = (spline((self.tilts[:, i, None] - c) / h) for i in (0, 1))
        B = (bx[:, :, None] * by[:, None, :]).reshape(len(self.tilts), -1)
        y, x = np.meshgrid(c, c)
        keep = np.hypot(x, y).ravel() <= r + 2 * h
        self.field_points = np.c_[x.ravel(), y.ravel()][keep]
        m = int(keep.sum())
        look = {tuple(v): i for i, v in enumerate(np.round(self.field_points / h).astype(int).tolist())}
        D = []                                                     # second differences, for the smoothness penalty
        for (a, b), i in look.items():
            for d in ((1, 0), (0, 1), (1, 1), (1, -1)):
                j, k = look.get((a + d[0], b + d[1])), look.get((a - d[0], b - d[1]))
                if j is not None and k is not None:
                    v = np.zeros(m)
                    v[[i, j, k]] = -2, 1, 1
                    D.append(v)
        f = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=self.dev)
        self.f_B, self.f_D = f(B[:, keep]), f(np.array(D))
        z = lambda k, name: torch.nn.Parameter(torch.zeros(m, k, device=self.dev), requires_grad=name in o.field)
        self.field_tilt = z(2, "tilt")                              # mrad
        self.field_thick = z(2 if self.t_nodes is not None else 1, "thickness")
        self.field_twin = z(len(self.D), "twins")
        self.field_bend = z(2, "bend")                              # mrad
        self.bend = torch.nn.Parameter(f(o.bend if len(o.bend) else (0.0, 0.0)), requires_grad=len(o.bend) == 2)
        self.bend_shift = 0.0                                       # moves the nodes during a fit (fraction of a step)
        if self.t_nodes is not None:
            t = self.t_nodes
            q = (t - t.mean()) / t.std()
            self.t_shape = torch.stack([q, q ** 2 - (q ** 2).mean()])

    def local(self, patterns=None):
        """What the fields say for each pattern: dict(tilt: deviation from the mean orientation in mrad (n, 2),
        thickness: mean in Angstrom, twins: shares (n, domains))."""
        p = torch.arange(len(self.tilts), device=self.dev) if patterns is None else torch.as_tensor(patterns)
        with torch.no_grad():
            t, w, sc = self._thick(p)
            return dict(tilt=(self.f_B[p] @ self.field_tilt).cpu().numpy(),
                        thickness=((t[:, None] * sc[None] * w).sum(0)).cpu().numpy(),
                        twins=self._shares(p).cpu().numpy(), bend=self._bend(p).cpu().numpy())

    def _bend(self, p):
        b = self.bend[None].expand(len(p), -1)
        return b + self.f_B[p] @ self.field_bend if "bend" in self.opt.field else b

    def _thick(self, p):
        """Thicknesses (T), shares for every pattern (T, B), factor of the thickness for every pattern (B)."""
        t, w = self.thicknesses()
        one = torch.ones(len(p), device=self.dev)
        if "thickness" not in self.opt.field:
            return t, w[:, None].expand(-1, len(p)), one
        f = self.f_B[p] @ self.field_thick
        if self.t_nodes is None:
            return t, w[:, None].expand(-1, len(p)), torch.exp(f[:, 0])
        # histogram shifted and narrowed by a factor exp(a q + b q^2)
        return t, torch.softmax(self.log_w[:, None] + self.t_shape.T @ f.T, 0), one

    def _shares(self, p):
        x = self.twin_logit[None].expand(len(p), -1)
        return torch.softmax(x + self.f_B[p] @ self.field_twin if "twins" in self.opt.field else x, 1)

    def _domains(self):
        """Complete the reflections so that every one has its partner in the twins; shares of the domains."""
        for T in self.opt.twins:
            T = np.asarray(T, float)
            hs = np.unique(np.r_[self.hkl, np.round(self.hkl @ T).astype(int),
                                 np.round(self.hkl @ np.linalg.inv(T)).astype(int)], axis=0)
            if not self.opt.rods:
                hs = hs[cr.lattice_allowed(self.frame.crystal, hs)]
                self.hkl = hs[np.lexsort((hs[:, 2], hs[:, 1], hs[:, 0], np.linalg.norm(self.frame.g(hs), axis=1)
                                          .round(6)))]
        n = len(self.D)
        self.twin_logit = torch.nn.Parameter(torch.zeros(n, device=self.dev), requires_grad=n > 1)
        self.t_D = torch.as_tensor(np.array(self.D), dtype=torch.float32, device=self.dev)

    def _partners(self):
        """Index (reflection or rod member) of the twin that coincides with every reflection of the main domain."""
        self.perm = [np.arange(len(self.hkl))]
        n = self.frame.normal
        tr = lambda g: g - (g @ n)[:, None] * n if self.opt.rods else g
        from scipy.spatial import cKDTree
        tree = cKDTree(tr(self.frame.g(self.hkl)))
        for D in self.D[1:]:
            d, j = tree.query(tr(self.frame.g(self.hkl) @ D))          # D^T g
            self.perm.append(np.where(d < 1e-3, j, -1))
        self.t_perm = torch.as_tensor(np.array(self.perm), device=self.dev)

    def shares(self):
        """Shares of the domains in the area."""
        return torch.softmax(self.twin_logit, 0)

    def _rods(self):
        """beams: rows of one measured spot each.  Reflections whose g differ only along the surface normal leave the
        film as one plane wave: their amplitudes are added with the phases exp(2 pi i g_n t)."""
        n = self.frame.normal if hasattr(self.frame, "normal") else np.array([0, 0, 1.0])
        g = self.frame.g(self.hkl)
        self.gn = torch.as_tensor(g @ n, dtype=torch.float32, device=self.dev)
        self.rod = np.arange(len(self.hkl))
        if self.opt.rods:
            q = np.round((g - (g @ n)[:, None] * n) / 1e-4).astype(int)
            _, self.rod = np.unique(np.round(q / 5).astype(int), axis=0, return_inverse=True)
            self.rod = self.rod.ravel()
        self.t_rod = torch.as_tensor(self.rod, device=self.dev)

    # ------------------------------------------------------------------ beam selection
    def envelope(self, hkl):
        return envelope(self.frame.crystal, hkl, self.opt.energy_eV)

    def excitation(self, dom=0):
        """A_gg / (2 K) = s_g for all tilts, shape (patterns, reflections)."""
        return excitation(self.frame, self.hkl, self.tilts, self.K, self.D[dom])

    def _select(self, data=None):
        o, r = self.opt, None
        if o.selection == "data" and data is not None:             # data: Intensities of the same scan
            j = same_spot(self.frame, data.hkl, self.hkl, o.rods)
            r = np.where(j >= 0, measured_strength(data, self.tilts)[:, j], np.nan)
            R = []
            for p in self.perm:                                    # reflection p[i] of the twin appears in spot i
                q = np.full(r.shape, np.nan)
                q[:, p[p >= 0]] = r[:, p >= 0]
                R.append(q)
            r = np.concatenate(R)
        strong, weak = select_beams(self.frame, self.hkl, np.concatenate([self.excitation(d) for d in range(len(
            self.D))]), o, r)
        ls = [np.flatnonzero(a) for a in strong]
        lw = [np.flatnonzero(a) for a in weak]
        pad = lambda L, m: np.array([np.r_[a, np.full(m - len(a), -1)] for a in L], int).reshape(len(L), m)
        self.strong = pad(ls, max(map(len, ls)))
        self.weak = pad(lw, max(map(len, lw)))
        self.order = np.argsort([len(a) for a in ls[:len(self.tilts)]], kind="stable")

    def _unique(self):
        """Structure factors occurring in the matrices: one representative of every pair (h, -h)."""
        m = len(self.hkl)
        pair = np.zeros((m, m), bool)
        for a, b in zip(self.strong, self.weak):
            a, b = a[a >= 0], b[b >= 0]
            pair[np.ix_(a, a)] = True
            pair[np.ix_(b, a)] = True
            pair[np.ix_(a, b)] = True
        d = self.hkl[:, None] - self.hkl[None]
        sign = np.where(d[..., 0] != 0, np.sign(d[..., 0]), np.where(d[..., 1] != 0, np.sign(d[..., 1]),
                                                                    np.sign(d[..., 2])))
        rep = d * np.where(sign == 0, 1, sign)[..., None]
        used = np.unique(rep[pair], axis=0)
        used = used[(used != 0).any(1)]
        used = used[np.argsort(np.linalg.norm(self.frame.g(used), axis=1), kind="stable")]
        look = {tuple(h): i + 1 for i, h in enumerate(used)}
        self.uhkl = used
        idx = np.array([look.get(tuple(r), 0) for r in rep.reshape(-1, 3)]).reshape(m, m)
        self.idx = torch.as_tensor(idx, device=self.dev)                        # 0: unused or U_0
        self.conj = torch.as_tensor(sign < 0, device=self.dev)
        self.env = self.envelope(used)
        self.t_env = torch.as_tensor(self.env, dtype=torch.float32, device=self.dev)

    # ------------------------------------------------------------------ parameters
    def potentials(self):
        """(V, V') of the unique reflections: elastic and absorptive potential, both Hermitian."""
        x = self.x * torch.tensor([1.0, 0.0 if self.opt.centro else 1.0], device=self.dev)
        v = torch.complex(x[:, 0], x[:, 1]) * self.t_env
        if self.opt.absorption == "proportional":
            return v, v * self.kappa
        if self.opt.absorption == "free":
            return v, torch.complex(self.xa[:, 0], self.xa[:, 1]) * self.t_env
        return v, torch.zeros_like(v)

    def u(self):
        """Fitted structure factors (elastic potential) as numpy array, in the order of self.uhkl."""
        with torch.no_grad():
            return self.potentials()[0].cpu().numpy()

    def thicknesses(self):
        """(thicknesses, shares of the projected area)."""
        if self.t_nodes is not None:
            return self.t_nodes, torch.softmax(self.log_w, 0)
        t = torch.exp(self.log_t)
        if self.opt.thickness_points <= 1:
            return t[None], torch.ones(1, device=self.dev)
        x, w = np.polynomial.hermite_e.hermegauss(self.opt.thickness_points)
        x, w = (torch.as_tensor(a, dtype=torch.float32, device=self.dev) for a in (x, w / w.sum()))
        return (t * (1 + torch.exp(self.log_spread) * x)).clamp_min(1.0), w

    def directions(self, p, shift=None, dom=0):
        t = self.t_tilts[p]
        t = t + (t - self.t_mid) @ self.tmap.T + self.offset + self.dtilt[p]
        if "tilt" in self.opt.field:
            t = t + self.f_B[p] @ self.field_tilt
        if shift is not None:
            t = t + shift
        k = torch.cat([torch.tan(t * 1e-3), torch.ones(len(t), 1, device=self.dev)], 1)
        return k / k.norm(dim=1, keepdim=True) @ self.t_D[dom]         # D^T k

    # ------------------------------------------------------------------ forward model
    def intensities(self, patterns):
        """Intensities (len(patterns), len(hkl)); reflections that are neither strong nor weak are zero.  With
        opt.rods every reflection of a rod gets the intensity of the whole spot."""
        if len(self.D) == 1:
            return self._cone(patterns, 0)
        w = self._shares(torch.as_tensor(np.asarray(patterns), device=self.dev))
        out = 0
        for d in range(len(self.D)):
            I = self._cone(patterns, d)
            I = torch.cat([I, torch.zeros_like(I[..., :1])], -1)[..., self.t_perm[d]]
            out = out + (w[:, d, None] * I if not self.per_thickness else I[None] * torch.eye(len(self.D), device=self.dev)
                         [d][:, None, None, None])
        return out.reshape(-1, *out.shape[2:]) if self.per_thickness else out

    def _cone(self, patterns, dom):
        if not len(self.opt.bend):
            return self._cone1(patterns, dom, 0.0)
        n = self.opt.bend_nodes                                  # incoherent sum over the orientations in the beam
        h = 4.4 / (n - 1)
        x = (np.arange(n) - (n - 1) / 2 + self.bend_shift) * h
        w = np.exp(-x ** 2 / 2)
        w /= w.sum()
        b = self._bend(torch.as_tensor(np.asarray(patterns), device=self.dev))
        return sum(float(c) * self._cone1(patterns, dom, float(a) * b) for a, c in zip(x, w))

    def _cone1(self, patterns, dom, shift):
        if self.opt.convergence <= 0:
            return self._parallel(patterns, shift, dom)
        # illumination cone: four directions with the variance of a disc of this radius (exact to third order)
        r = torch.exp(self.log_conv) / np.sqrt(2)
        e = torch.tensor([[1., 0.], [0., 1.], [-1., 0.], [0., -1.]], device=self.dev)
        return sum(self._parallel(patterns, r * d + shift, dom) for d in e) / 4

    def _parallel(self, patterns, shift=None, dom=0):
        o, dev = self.opt, self.dev
        p = np.asarray(patterns)
        q = p + dom * len(self.tilts)
        S = self.strong[q]
        S = torch.as_tensor(S[:, (S >= 0).any(0)], device=dev)
        W = self.weak[q]
        W = torch.as_tensor(W[:, (W >= 0).any(0)] if W.shape[1] else W, device=dev)
        k = self.directions(torch.as_tensor(p, device=dev), shift, dom)
        a = -(2 * self.K * k @ self.g.T) - (self.g ** 2).sum(1)                 # A_gg of all reflections
        v, va = self.potentials()
        z = torch.zeros(1, dtype=v.dtype, device=dev)
        v, va = torch.cat([z, v]), torch.cat([z, va])

        def U(i, j):
            """U_(i-j) = V + i V', zero where an index is padding."""
            ii, jj = i.clamp_min(0)[:, :, None], j.clamp_min(0)[:, None, :]
            n, c = self.idx[ii, jj], self.conj[ii, jj]
            q, r = v[n], va[n]
            m = torch.where(c, q.conj(), q) + 1j * torch.where(c, r.conj(), r)
            return m * ((i >= 0)[:, :, None] & (j >= 0)[:, None, :])

        aS = torch.gather(a, 1, S.clamp_min(0)) * (S >= 0)
        A = U(S, S) + torch.diag_embed(aS).to(v.dtype)
        kappa0 = None
        if W.shape[1]:
            aW = torch.gather(a, 1, W.clamp_min(0))
            aW = torch.where(W >= 0, aW, torch.full_like(aW, 1e6))
            Us, Uw = U(S, W), U(W, S)
            if o.method == "bethe":
                A = A - torch.bmm(Us / aW[:, None, :], Uw)
            else:
                wang = Uw / self._gap(aW[:, :, None] - aS[:, None, :])
                B1 = torch.bmm(Us, wang)                                          # denominator A_ww - A_g'g'
                if o.method == "wang":
                    A = A - B1
                else:                                                           # mean of eq. 20 and its adjoint form
                    B2 = torch.bmm(Us / self._gap(aW[:, None, :] - aS[:, :, None]), Uw)
                    A = A - 0.5 * (B1 + B2)
        kn = self.K * (k @ (self.normal @ self.t_D[dom]))
        t, wt, sc = self._thick(torch.as_tensor(p, device=dev))
        psi = evolve(A, np.pi * sc / kn, t)                                    # (T, B, n)
        t = t[:, None] * sc[None]                                              # (T, B)
        if o.rods:
            return self._rod_sum(psi, S, W, A, aS, aW if W.shape[1] else None, Uw if W.shape[1] else None, t, wt, kn)
        I = torch.zeros(len(p), len(self.hkl) + 1, dtype=torch.float32, device=dev)
        if self.per_thickness:
            J = torch.zeros(len(t), len(p), len(self.hkl) + 1, device=dev)
            J = J.scatter_add(2, torch.where(S >= 0, S, len(self.hkl))[None].expand(len(t), -1, -1), psi.abs() ** 2)
            if W.shape[1]:
                J = J.scatter_add(2, torch.where(W >= 0, W, len(self.hkl))[None].expand(len(t), -1, -1),
                                  self._weak(psi, Uw, aW, aS, t, kn).abs() ** 2)
            return J[:, :, :-1]
        Is = ((psi.real ** 2 + psi.imag ** 2) * wt[:, :, None]).sum(0)
        I = I.scatter_add(1, torch.where(S >= 0, S, len(self.hkl)), Is)
        if W.shape[1]:
            pw = self._weak(psi, Uw, aW, aS, t, kn)
            Iw = ((pw.real ** 2 + pw.imag ** 2) * wt[:, :, None]).sum(0)
            I = I.scatter_add(1, torch.where(W >= 0, W, len(self.hkl)), Iw)
        return I[:, :-1]

    def _weak(self, psi, Uw, aW, aS, t, kn):
        """Amplitudes of the weak beams at the exit surface, (thicknesses, patterns, weak beams)."""
        M = -Uw / self._gap(aW[:, :, None] - aS[:, None, :])
        ph = torch.exp(1j * np.pi * t[:, :, None] * (aW / kn[:, None])[None])
        return torch.einsum("bws,tbs->tbw", M, psi) - ph * M[:, :, 0][None]

    def _rod_sum(self, psi, S, W, A, aS, aW, Uw, t, wt, kn):
        T, B, n = len(t), len(S), int(self.rod.max()) + 1
        sums = torch.zeros(T, B, n + 1, dtype=psi.dtype, device=self.dev)

        def add(sums, amp, J):
            ph = torch.exp(2j * np.pi * t[:, :, None] * self.gn[J.clamp_min(0)][None])
            idx = torch.where(J >= 0, self.t_rod[J.clamp_min(0)], n)
            return sums.scatter_add(2, idx[None].expand(T, -1, -1), amp * ph)
        sums = add(sums, psi, S)
        if W.shape[1]:
            sums = add(sums, self._weak(psi, Uw, aW, aS, t, kn), W)
        I = sums.real ** 2 + sums.imag ** 2
        if self.per_thickness:
            return I[:, :, self.t_rod]
        return (I * wt[:, :, None]).sum(0)[:, self.t_rod]

    def _gap(self, d):
        """Energy denominators, kept away from zero (a weak beam is far from the Ewald sphere, a strong one may not
        be exactly on it)."""
        e = 2 * self.K * max(0.25 * self.opt.s_strong, 1e-3)
        return torch.where(d.abs() < e, torch.where(d < 0, -e, e) * torch.ones_like(d), d)

    def simulate(self, patterns=None):
        p = np.arange(len(self.tilts)) if patterns is None else np.asarray(patterns)
        with torch.no_grad():
            return np.concatenate([self.intensities(p[i:i + self.opt.chunk]).cpu().numpy()
                                   for i in range(0, len(p), self.opt.chunk)])

    def simulate_nodes(self, patterns=None):
        """Intensities of every thickness node: (nodes, patterns, reflections)."""
        p = np.arange(len(self.tilts)) if patterns is None else np.asarray(patterns)
        self.per_thickness = True
        try:
            with torch.no_grad():
                return np.concatenate([self.intensities(p[i:i + self.opt.chunk]).cpu().numpy()
                                       for i in range(0, len(p), self.opt.chunk)], 1)
        finally:
            self.per_thickness = False

    def category(self):
        """(patterns, reflections): 2 strong, 1 weak, 0 neglected (with twins: the most in any domain)."""
        P, out = len(self.tilts), None
        for d in range(len(self.D)):
            c = np.zeros((P, len(self.hkl) + 1), np.int8)
            q = slice(d * P, (d + 1) * P)
            np.put_along_axis(c, self.weak[q], 1, 1)
            np.put_along_axis(c, self.strong[q], 2, 1)
            c[:, -1] = 0
            c = c[:, self.perm[d]]                                 # -1: the last column, zero
            out = c if out is None else np.maximum(out, c)
        return out

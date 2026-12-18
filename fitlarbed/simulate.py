# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""LARBED data by frozen-phonon multislice (abTEM) with the crystal really tilted.

For every beam tilt the lattice is rotated and cut to a slab with surfaces perpendicular to the zone axis; the atoms
are displaced at random (<u^2> of the crystal times temperature / reference temperature) and their three-dimensional
potentials are integrated slice by slice (C routine _potential.c, equals abTEM's projection="finite" to 0.2 % in the
diffraction pattern, about five times faster).  abTEM propagates a Gaussian probe, which is so wide that the
diffraction spots are sharp and so narrow that it vanishes at the supercell edge.

    python -m fitlarbed.simulate --out sim --temps 0 300 1800 --configs 3 --box 50 --sigma 7
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass

import numpy as np

from . import crystal as cr


@dataclass
class SimOptions:
    energy_eV: float = 200e3
    thickness: float = 385.0          # Angstrom
    box: float = 50.0                 # supercell edge, Angstrom
    n: int = 512                      # pixels per edge
    sigma: float = 7.0                # probe amplitude exp(-r^2 / 2 sigma^2), Angstrom
    slice: float = 2.0                # Angstrom
    n_pad: int = 1024                 # zero-padded size for the diffraction pattern
    k_max: float = 0.85               # stored part of the pattern, 1/Angstrom
    t_ref: float = 273.0              # temperature at which crystal.uiso holds

    @property
    def dk(self):
        return 1 / (self.n_pad * self.box / self.n)

    @property
    def spot_sigma(self):
        """rms radius per axis of the (intensity of the) undiffracted spot, 1/Angstrom."""
        return 1 / (2 * np.sqrt(2) * np.pi * self.sigma)


def disc_tilts(radius, step_mrad, rotation_deg=0.0):
    """Integer grid in a disc (grid indices, tilts in mrad)."""
    ij = np.array([(x, y) for x in range(-radius, radius + 1) for y in range(-radius, radius + 1)
                   if x * x + y * y <= radius * radius])
    a = np.deg2rad(rotation_deg)
    return ij, ij * step_mrad @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])


def _lib():
    src = os.path.join(os.path.dirname(__file__), "_potential.c")
    with open(src, "rb") as f:
        tag = hashlib.sha1(f.read()).hexdigest()[:12]
    d = os.path.join(os.environ.get("XDG_CACHE_HOME", os.path.expanduser("~/.cache")), "fitlarbed")
    try:
        os.makedirs(d, mode=0o700, exist_ok=True)
    except OSError:
        d = tempfile.mkdtemp(prefix="fitlarbed_")
    so = os.path.join(d, f"potential_{tag}.so")
    if not os.path.exists(so):
        tmp = so + f".{os.getpid()}"
        subprocess.run([os.environ.get("CC", "cc"), "-O3", "-march=native", "-ffast-math", "-shared", "-fPIC", src,
                        "-o", tmp, "-lm"], check=True)
        os.replace(tmp, so)
    return ctypes.CDLL(so)


class Simulator:
    RC, NR, NZ, RMIN = 4.0, 801, 201, 0.05

    def __init__(self, frame, opt: SimOptions):
        self.frame, self.opt, self.lib = frame, opt, _lib()
        c = frame.crystal
        self.elements = list(dict.fromkeys(c.symbols))
        self._tables()
        # lattice points in the frame, large enough for all tilts up to 120 mrad
        R = opt.box / np.sqrt(2) + opt.thickness / 2 * 0.125 + 5
        half = np.array([R, R, opt.thickness / 2])
        ax = c.cell @ frame.axes.T                              # cell vectors in the frame
        inv = np.linalg.inv(ax)
        ext = np.abs(inv).T @ half + 1.5
        m = [np.arange(-int(np.ceil(e)), int(np.ceil(e)) + 1) for e in ext]
        I = np.stack(np.meshgrid(*m, indexing="ij"), -1).reshape(-1, 3)
        r = (c.frac[None] + I[:, None]).reshape(-1, 3) @ ax
        k = np.tile(np.arange(len(c.symbols)), len(I))
        ok = (np.hypot(r[:, 0], r[:, 1]) < R) & (np.abs(r[:, 2]) < opt.thickness / 2 - 1e-6)
        self.r, self.k = r[ok], k[ok]

    def _tables(self):
        from abtem.parametrizations import LobatoParametrization
        p, RC, NR, NZ = LobatoParametrization(), self.RC, self.NR, self.NZ
        self.dr, self.dz = RC / (NR - 1), RC / (NZ - 1)
        sub = 8
        h = self.dz / sub
        zm = (np.arange((NZ - 1) * sub) + .5) * h
        r = np.arange(NR) * self.dr
        r[r < self.RMIN] = self.RMIN                            # as abTEM: potential cut off near the nucleus
        out = []
        for s in self.elements:
            f = p.potential(s)
            v0 = np.asarray(f(np.array([RC])))[0]
            rr = np.sqrt(r[:, None] ** 2 + zm[None] ** 2)
            v = np.where(rr < RC, np.asarray(f(rr)) - v0, 0.0) * h
            out.append(np.c_[np.zeros(NR), np.cumsum(v.reshape(NR, NZ - 1, sub).sum(2), 1)].T)
        self.tab = np.ascontiguousarray(np.array(out), np.float32)

    def rotation(self, tilt):
        k = cr.directions(tilt)[0]
        v, c = np.cross(k, [0, 0, 1.]), k[2]
        K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        return np.eye(3) + K + K @ K / (1 + c), c

    def potential(self, tilt, scale, rng):
        o, cry = self.opt, self.frame.crystal
        R, c = self.rotation(tilt)
        r = self.r @ R.T
        m = (np.abs(r[:, 0]) < o.box / 2) & (np.abs(r[:, 1]) < o.box / 2)
        r, k = r[m], self.k[m]
        if scale > 0:
            r = r + rng.standard_normal(r.shape) * np.sqrt(cry.uiso[k] * scale)[:, None]
        ns = int(np.ceil((o.thickness / c + 10) / o.slice))
        r = np.ascontiguousarray(r + [o.box / 2, o.box / 2, ns * o.slice / 2])
        el = np.array([self.elements.index(s) for s in cry.symbols], np.int32)[k]
        V = np.zeros((ns, o.n, o.n), np.float32)
        d, p = ctypes.c_double, lambda a, t: a.ctypes.data_as(ctypes.POINTER(t))
        self.lib.build(len(r), p(r, d), p(np.ascontiguousarray(el), ctypes.c_int), p(self.tab, ctypes.c_float),
                       self.NZ, self.NR, d(self.dz), d(self.dr), o.n, d(o.box / o.n), ns, d(o.slice), d(self.RC),
                       p(V, ctypes.c_float))
        return V

    def probe(self):
        o = self.opt
        x = (np.arange(o.n) - o.n / 2) * o.box / o.n
        g = np.exp(-(x[:, None] ** 2 + x[None] ** 2) / (2 * o.sigma ** 2))
        return (g / np.sqrt((g ** 2).sum())).astype(np.complex64)

    def exit_wave(self, tilt, scale=0.0, rng=None):
        import abtem
        o = self.opt
        V = self.potential(tilt, scale, rng or np.random.default_rng(0))
        w = abtem.Waves(self.probe(), energy=o.energy_eV, extent=o.box)
        w = w.multislice(abtem.PotentialArray(V, slice_thickness=o.slice, extent=(o.box, o.box)))
        return np.asarray((w.compute(progress_bar=False) if w.is_lazy else w).array)

    def far_field(self, w):
        """Central part (|k| <= k_max) of the far-field amplitude; |.|^2 sums to the probability."""
        o = self.opt
        p = np.zeros((o.n_pad, o.n_pad), np.complex64)
        s = (o.n_pad - o.n) // 2
        p[s:s + o.n, s:s + o.n] = w
        f = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(p)))
        c, m = o.n_pad // 2, int(o.k_max / o.dk)
        return (f[c - m:c + m + 1, c - m:c + m + 1] / o.n_pad).astype(np.complex64)

    def spot_positions(self, hkl, tilt):
        """Bragg-spot positions (1/Angstrom) in the pattern: crystal truncation rods along the slab normal."""
        R, _ = self.rotation(tilt)
        K = 1 / cr.wavelength(self.opt.energy_eV)
        q = self.frame.g(hkl) + K * cr.directions(tilt)[0]
        b = q[:, 2]
        s = -b + np.sqrt(b ** 2 + K ** 2 - (q ** 2).sum(1))
        return ((self.frame.g(hkl) + s[:, None] * [0, 0, 1.]) @ R.T)[:, :2], s


_S = {}


def _job(a):
    out, T, c, tilts, cryst, zone, gx, opt = a
    fn = os.path.join(out, f"T{T:g}_c{c}.npy")
    if os.path.exists(fn):
        return fn
    if "s" not in _S:
        import abtem
        abtem.config.set({"precision": "float32", "fft": "fftw", "diagnostics.progress_bar": False,
                          "local_diagnostics.progress_bar": False})
        _S["s"] = Simulator(cr.Frame(cr.Crystal.from_dict(cryst), zone, gx), SimOptions(**opt))
    s, rng, t0 = _S["s"], np.random.default_rng([int(T), c]), time.time()
    W, edge = [], []
    for t in tilts:
        w = s.exit_wave(t, T / s.opt.t_ref, rng)
        edge.append(max(abs(w[0]).max(), abs(w[:, 0]).max()) / abs(w).max())
        W.append(s.far_field(w))
    with open(fn + ".part", "wb") as f:
        np.save(f, np.array(W))
    os.replace(fn + ".part", fn)
    print(f"{fn}: {time.time() - t0:.0f} s, exit amplitude at the edge (max over tilts) {max(edge):.3f}", flush=True)
    return fn


def run(out, frame, tilts, temps, configs, opt, processes=None):
    """All temperatures and phonon configurations; finished files are skipped, so a restarted run continues."""
    import multiprocessing as mp
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "sim.json"), "w") as f:
        json.dump(dict(crystal=frame.crystal.to_dict(), zone=list(frame.zone), gx=list(frame.gx), options=asdict(opt),
                       tilts=np.asarray(tilts).tolist(), temps=list(temps), configs=configs), f)
    base = (np.asarray(tilts), frame.crystal.to_dict(), tuple(frame.zone), tuple(frame.gx), asdict(opt))
    jobs = [(out, T, c) + base for c in range(configs) for T in temps if T > 0 or c == 0]
    n = processes or os.cpu_count()
    if n == 1:
        return [_job(j) for j in jobs]
    with mp.get_context("spawn").Pool(n) as p:
        return list(p.imap_unordered(_job, jobs, chunksize=1))


def intensities(out, T, configs=None, r_in=0.050, r_gap=0.008, r_out=0.112, gmax=0.80, elastic=False):
    """Integrated, background-subtracted intensities of a simulated scan (as for experimental patterns: pixel = dk).

    elastic=True: |<psi>|^2, the coherent intensity without diffuse scattering (needs >= 2 configurations)."""
    from . import extract as ex
    with open(os.path.join(out, "sim.json")) as f:
        m = json.load(f)
    opt = SimOptions(**m["options"])
    frame = cr.Frame(cr.Crystal.from_dict(m["crystal"]), tuple(m["zone"]), tuple(m["gx"]))
    s = Simulator.__new__(Simulator)
    s.frame, s.opt = frame, opt
    W = [np.load(os.path.join(out, f"T{T:g}_c{c}.npy"), mmap_mode="r") for c in range(configs or m["configs"])
         if os.path.exists(os.path.join(out, f"T{T:g}_c{c}.npy"))]
    nc, half = len(W), W[0].shape[1] // 2
    hkl = cr.reflections(frame, gmax)
    h = 14
    q = np.arange(-h, h + 1) * opt.dk
    prof = np.exp(-(q[:, None] ** 2 + q[None] ** 2) / (2 * opt.spot_sigma ** 2))
    prof /= prof.sum()
    eo = ex.ExtractOptions(r_in=r_in / opt.dk, r_gap=r_gap / opt.dk, r_out=r_out / opt.dk, gain=0.0, saturation=1e9)
    res = {k: [] for k in ("I", "sigma", "bg", "raw", "valid")}
    for i, t in enumerate(m["tilts"]):
        a = [w[i] for w in W]
        P = np.mean([abs(x) ** 2 for x in a], 0)
        if elastic:
            P = (nc * abs(np.mean(a, 0)) ** 2 - P) / (nc - 1) if nc > 1 else P
        pos = s.spot_positions(hkl, t)[0] / opt.dk + half
        r = ex.integrate(P, pos, eo, None, 3, prof)
        for k in res:
            res[k].append(r[k])
    return ex.Intensities(hkl, np.array(m["tilts"]), *(np.array(res[k]) for k in ("I", "sigma", "valid", "bg", "raw")),
                          dict(energy_eV=opt.energy_eV, thickness=opt.thickness, T=T, configs=nc)), frame


def unfold_twofold(inten):
    """The other half of the tilts for crystals with a 2-fold axis along the beam: I_-g(-t) = I_g(t)."""
    from .extract import Intensities
    look = {tuple(h): j for j, h in enumerate(inten.hkl)}
    neg = np.array([look[tuple(-h)] for h in inten.hkl])
    m = np.hypot(*inten.tilts.T) > 1e-6
    f = lambda a: None if a is None else np.concatenate([a, a[m][:, neg]])
    return Intensities(inten.hkl, np.concatenate([inten.tilts, -inten.tilts[m]]), f(inten.I), f(inten.sigma),
                       f(inten.valid), f(inten.bg), f(inten.raw), dict(inten.meta))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m fitlarbed.simulate", description="beta-Ga2O3 [010] example")
    ap.add_argument("--out", default="sim")
    ap.add_argument("--temps", type=float, nargs="+", default=[0, 300])
    ap.add_argument("--configs", type=int, default=3)
    ap.add_argument("--box", type=float, default=50)
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--sigma", type=float, default=7)
    ap.add_argument("--radius", type=int, default=9)
    ap.add_argument("--step", type=float, default=200 / 19)
    ap.add_argument("--half", action="store_true", help="only half of the tilts (2-fold axis along the beam)")
    ap.add_argument("--processes", type=int)
    a = ap.parse_args(argv)
    ij, t = disc_tilts(a.radius, a.step, -117.22)
    if a.half:
        t = t[[tuple(q) >= (0, 0) for q in ij]]
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    run(a.out, cr.Frame(cr.ga2o3(), (0, 1, 0), (1, 0, 0)), t, a.temps, a.configs,
        SimOptions(box=a.box, n=a.n, sigma=a.sigma), a.processes)


if __name__ == "__main__":
    main()

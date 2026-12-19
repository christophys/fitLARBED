# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Crystal structures, orientation frames and structure factors U_g.

Conventions
    lengths in Angstrom, reciprocal vectors g in 1/Angstrom without the factor 2 pi, U_g in 1/Angstrom^2:
    U_g = gamma / (pi V) * sum_j f_j(|g|) exp(-B_j g^2 / 4) exp(-2 pi i g r_j)
    so that the matrix of the scattering problem is A_gh = U_(g-h), A_gg = K^2 - |K + g|^2.
    f: electron scattering factors of Lobato & Van Dyck, Acta Cryst. A70, 636 (2014).
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field

import numpy as np

_TAB = None


def wavelength(energy_eV):
    """Relativistic electron wavelength in Angstrom."""
    v = energy_eV * 1e-3
    return 12.3984244 / np.sqrt(v * (2 * 510.99906 + v))


def gamma(energy_eV):
    return 1 + energy_eV * 1e-3 / 510.99906


def fe(symbol, g):
    """Electron scattering factor (first Born approximation, rest mass) in Angstrom."""
    global _TAB
    if _TAB is None:
        with open(os.path.join(os.path.dirname(__file__), "data", "lobato.json")) as f:
            _TAB = json.load(f)
    a, b = np.array(_TAB[symbol])
    g2 = np.asarray(g, float)[..., None] ** 2
    return (a * (2 + b * g2) / (1 + b * g2) ** 2).sum(-1)


@dataclass
class Crystal:
    """cell: rows a, b, c in Angstrom; frac: fractional positions; uiso: <u^2> per axis in Angstrom^2."""
    cell: np.ndarray
    symbols: list
    frac: np.ndarray
    uiso: np.ndarray
    name: str = ""

    def __post_init__(self):
        self.cell = np.asarray(self.cell, float)
        self.frac = np.asarray(self.frac, float)
        self.uiso = np.broadcast_to(np.asarray(self.uiso, float), (len(self.symbols),)).copy()
        self.rec = np.linalg.inv(self.cell)                  # columns a*, b*, c*
        self.volume = abs(np.linalg.det(self.cell))

    def scaled(self, factor):
        """Same structure with <u^2> multiplied by factor (temperature)."""
        return Crystal(self.cell, self.symbols, self.frac, self.uiso * factor, self.name)

    def g(self, hkl):
        return np.asarray(hkl, float) @ self.rec.T

    def ug(self, hkl, energy_eV):
        """Structure factors U_g (complex, 1/Angstrom^2) for an array of hkl."""
        hkl = np.atleast_2d(hkl)
        s = np.linalg.norm(self.g(hkl), axis=1)
        out = np.zeros(len(hkl), complex)
        for el in dict.fromkeys(self.symbols):
            f = fe(el, s)
            for j in [i for i, q in enumerate(self.symbols) if q == el]:
                out += f * np.exp(-2 * np.pi ** 2 * self.uiso[j] * s ** 2 - 2j * np.pi * hkl @ self.frac[j])
        return out * gamma(energy_eV) / (np.pi * self.volume)

    def to_dict(self):
        return dict(cell=self.cell.tolist(), symbols=list(self.symbols), frac=self.frac.tolist(),
                    uiso=self.uiso.tolist(), name=self.name)

    @classmethod
    def from_dict(cls, d):
        return cls(d["cell"], d["symbols"], d["frac"], d["uiso"], d.get("name", ""))

    @classmethod
    def from_file(cls, path, uiso=0.005):
        """CIF (or any other format of ASE); uiso: value used for all atoms."""
        import ase.io
        a = ase.io.read(path)
        return cls(a.cell.array, a.get_chemical_symbols(), a.get_scaled_positions(), uiso,
                   os.path.splitext(os.path.basename(path))[0])


def mgo(a=4.2117, u_mg=0.0040, u_o=0.0044):
    """Rock-salt MgO; default <u^2>: about room temperature (B about 0.32 / 0.35 A^2)."""
    f = np.array([[0, 0, 0], [0, .5, .5], [.5, 0, .5], [.5, .5, 0]])
    return Crystal(np.eye(3) * a, ["Mg"] * 4 + ["O"] * 4, np.r_[f, f + .5] % 1, [u_mg] * 4 + [u_o] * 4, "MgO")


def ga2o3():
    """beta-Ga2O3 (C2/m); <u^2> at 273 K: equivalent isotropic values of Ahman et al., Acta Cryst. C52, 1336 (1996)."""
    cell = [[12.2805, 0, 0], [0, 3.04757, 0], [-1.38413, 0, 5.65035]]
    half = [("Ga", .658838, 0, .314730, .0040), ("Ga", .909526, 0, .205214, .0038), ("O", .835495, 0, .890846, .0060),
            ("O", .503531, 0, .743336, .0042), ("O", .173371, 0, .563230, .0056)]
    sym, frac, u = [], [], []
    for s, x, y, z, v in half:
        for p in ((x, y, z), (1 - x, y, 1 - z), (x + .5, .5, z), (1.5 - x, .5, 1 - z)):
            sym.append(s)
            frac.append(np.mod(p, 1))
            u.append(v)
    return Crystal(cell, sym, frac, u, "beta-Ga2O3")


def bi2se3(a=4.143, c=28.636, z_bi=0.4008, z_se=0.2117, u_bi=0.008, u_se=0.010):
    """Bi2Se3 (R-3m, hexagonal axes).  The origin is an inversion centre in the middle of the van der Waals gap, so
    that a film of complete quintuple layers (c / 3 each) starts at z = 0."""
    sym, frac, u = [], [], []
    for x, y, z in ((0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)):
        for e, q, v in (("Bi", z_bi, u_bi), ("Bi", -z_bi, u_bi), ("Se", 0, u_se), ("Se", z_se, u_se),
                        ("Se", -z_se, u_se)):
            sym.append(e)
            frac.append((x, y, (z + q + 0.5) % 1))
            u.append(v)
    h = np.sqrt(3) / 2 * a
    return Crystal([[a, 0, 0], [-a / 2, h, 0], [0, 0, c]], sym, frac, u, "Bi2Se3")


def knbo(a=27.5, c=3.94, u=0.008):
    """K2Nb14O36 (K2O . 7 Nb2O5, P4/mbm): only cell and composition are known here.  The atoms (4 formula units) are at
    random positions: the structure factors of this object are meaningless except for their mean magnitude."""
    r = np.random.default_rng(0)
    sym = ["K"] * 8 + ["Nb"] * 56 + ["O"] * 144
    return Crystal(np.diag([a, a, c]), sym, r.random((len(sym), 3)), u, "K2Nb14O36 (composition only)")


PRESETS = {"MgO": mgo, "beta-Ga2O3": ga2o3, "Bi2Se3": bi2se3, "K2Nb14O36": knbo}


@dataclass
class Frame:
    """Orthonormal crystal frame (rows ex, ey, ez in crystal Cartesian axes); ez: zone axis (direct lattice [uvw]),
    ex: projection of the reciprocal vector gx (hkl) perpendicular to ez.  Beam tilts are given in this frame:
    direction = ez + tan(tx) ex + tan(ty) ey.

    matrix: general orientation instead (rows ex, ey, ez), e.g. from :func:`lattice3d.orient`; zone and gx are then
    only labels.  surface: hkl of the surface planes of the film (default: surface perpendicular to ez)."""
    crystal: Crystal
    zone: tuple
    gx: tuple
    matrix: object = None
    surface: tuple = ()
    axes: np.ndarray = field(init=False)
    normal: np.ndarray = field(init=False)

    def __post_init__(self):
        self._set_axes()
        self.normal = np.array([0, 0, 1.0])
        if len(self.surface):
            n = self.crystal.g(self.surface) @ self.axes.T
            self.normal = n / np.linalg.norm(n) * (np.sign(n[2]) or 1)

    def _set_axes(self):
        if self.matrix is not None:
            self.axes = np.asarray(self.matrix, float)
            return
        z = np.asarray(self.zone, float) @ self.crystal.cell
        z /= np.linalg.norm(z)
        x = self.crystal.g(self.gx)
        x = x - x @ z * z
        if np.linalg.norm(x) < 1e-6:
            raise ValueError("gx must not be parallel to the zone axis")
        x /= np.linalg.norm(x)
        self.axes = np.array([x, np.cross(z, x), z])

    def to_dict(self):
        return dict(zone=list(map(float, self.zone)), gx=list(map(float, self.gx)), surface=list(self.surface),
                    matrix=None if self.matrix is None else np.asarray(self.matrix).tolist())

    @classmethod
    def from_dict(cls, crystal, d):
        return cls(crystal, tuple(d["zone"]), tuple(d["gx"]), d.get("matrix"), tuple(d.get("surface") or ()))

    def g(self, hkl):
        """g vectors in the frame (x, y in the plane, z along the zone axis)."""
        return self.crystal.g(hkl) @ self.axes.T


def directions(tilts_mrad):
    """Unit vectors (frame coordinates) of beam tilts in mrad, shape (n, 3)."""
    t = np.tan(np.atleast_2d(tilts_mrad) * 1e-3)
    k = np.c_[t, np.ones(len(t))]
    return k / np.linalg.norm(k, axis=1, keepdims=True)


def reflections(frame, gmax, laue=0.5):
    """hkl (allowed by the lattice centring and the structure's lattice, |g| <= gmax) with |g_z| <= laue * spacing of
    the Laue zones -- by default only the zero-order Laue zone.  000 comes first, then increasing |g|."""
    c = frame.crystal
    n = [int(np.ceil(gmax * np.linalg.norm(c.cell[i]))) for i in range(3)]
    h = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
    g = frame.g(h)
    zone = np.asarray(frame.zone, float)
    order = np.abs(h @ zone)
    keep = (np.linalg.norm(g, axis=1) <= gmax) & (order <= laue)
    h = h[keep]
    h = h[lattice_allowed(c, h)]
    s = np.linalg.norm(frame.g(h), axis=1)
    return h[np.lexsort((h[:, 2], h[:, 1], h[:, 0], s.round(6)))]


def reflections_3d(frame, gmax, tilts, s_max, energy_eV, rotations=(np.eye(3),)):
    """hkl with |g| <= gmax of all Laue zones that come closer than s_max (1/Angstrom) to the Ewald sphere for one of
    the tilts (mrad).  000 comes first, then increasing |g|.  rotations: of the beam directions (twin domains)."""
    c, K = frame.crystal, 1 / wavelength(energy_eV)
    n = [int(np.ceil(gmax * np.linalg.norm(c.cell[i]))) for i in range(3)]
    h = np.stack(np.meshgrid(*[np.arange(-m, m + 1) for m in n], indexing="ij"), -1).reshape(-1, 3)
    h = h[np.linalg.norm(frame.g(h), axis=1) <= gmax]
    h = h[lattice_allowed(c, h)]
    g, k = frame.g(h), K * np.concatenate([directions(tilts) @ np.asarray(D) for D in rotations])
    s = np.full(len(h), np.inf)
    for i in range(0, len(k), 64):
        a = np.abs(-(2 * k[i:i + 64] @ g.T) - (g ** 2).sum(1)) / (2 * K)
        s = np.minimum(s, a.min(0))
    h = h[(s <= s_max) | ~h.any(1)]
    r = np.linalg.norm(frame.g(h), axis=1)
    return h[np.lexsort((h[:, 2], h[:, 1], h[:, 0], r.round(6)))]


def lattice_allowed(c, hkl, tol=1e-3):
    """Reflections that are not systematically absent because of pure translations (lattice centring): every
    translation t that maps the structure onto itself requires integer h.t."""
    ok = np.ones(len(hkl), bool)
    for t in translations(c, tol):
        ok &= np.abs(((hkl @ t) + .5) % 1 - .5) < 1e-6
    return ok


def inversion_at_origin(c, tol=1e-3):
    """True if the structure maps onto itself by x -> -x, so that all U_g are real."""
    s = np.array(c.symbols)
    return all(((s == s[i]) & (np.abs((c.frac + x + .5) % 1 - .5).max(1) < tol)).any() for i, x in enumerate(c.frac))


def translations(c, tol=1e-3):
    """Non-lattice translations (fractional) that map the structure onto itself."""
    out = []
    i0 = [i for i, s in enumerate(c.symbols) if s == c.symbols[0]]
    for j in i0[1:]:
        t = (c.frac[j] - c.frac[i0[0]]) % 1
        good = True
        for i, s in enumerate(c.symbols):
            p = c.frac[i] + t
            d = [np.abs((p - c.frac[k] + .5) % 1 - .5).max() for k, q in enumerate(c.symbols) if q == s]
            if min(d) > tol:
                good = False
                break
        if good:
            out.append(np.round(t * 24) / 24)
    return out

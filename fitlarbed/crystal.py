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


PRESETS = {"MgO": mgo, "beta-Ga2O3": ga2o3}


@dataclass
class Frame:
    """Orthonormal crystal frame (rows ex, ey, ez in crystal Cartesian axes); ez: zone axis (direct lattice [uvw]),
    ex: projection of the reciprocal vector gx (hkl) perpendicular to ez.  Beam tilts are given in this frame:
    direction = ez + tan(tx) ex + tan(ty) ey."""
    crystal: Crystal
    zone: tuple
    gx: tuple
    axes: np.ndarray = field(init=False)

    def __post_init__(self):
        z = np.asarray(self.zone, float) @ self.crystal.cell
        z /= np.linalg.norm(z)
        x = self.crystal.g(self.gx)
        x = x - x @ z * z
        if np.linalg.norm(x) < 1e-6:
            raise ValueError("gx must not be parallel to the zone axis")
        x /= np.linalg.norm(x)
        self.axes = np.array([x, np.cross(z, x), z])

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


def lattice_allowed(c, hkl, tol=1e-3):
    """Reflections that are not systematically absent because of pure translations (lattice centring): every
    translation t that maps the structure onto itself requires integer h.t."""
    ok = np.ones(len(hkl), bool)
    for t in translations(c, tol):
        ok &= np.abs(((hkl @ t) + .5) % 1 - .5) < 1e-6
    return ok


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

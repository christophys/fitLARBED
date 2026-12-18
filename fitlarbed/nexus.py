# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""NeXus / NXem files of LARBED scans in the layout of the files that EMingest (pynxtools-em) makes from .dm3 stacks,
so that NOMAD, H5Web and :class:`fitlarbed.io.LarbedData` read both in the same way.

    entry1/measurement/event1/sum     default view: sum of all patterns (logarithmic)
    entry1/measurement/event1/data1   the patterns, with tilt_x, tilt_y (mrad)
    entry1/note1                      tag group QED/Frames: tilts of every pattern, as written by the QED plug-in
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np

from . import crystal as cr


def write_larbed(path, frames, tilts, scale, energy_eV, title, sample, simulation=False, description="", centre=None,
                 notes=None, start_time="", user=None, instrument=None, frame_info=None, tables=None, program=None):
    """frames: array or iterable of patterns (rows, columns); tilts (n, 2) in mrad; scale: 1/Angstrom per pixel;
    sample: dict(name, formula, atoms, ...); notes: {file name: (description, dict or text)}; tables: {name: (dict of
    equally long arrays, {name: unit}, description)}; frame_info: {name: array (n,)} stored with the patterns."""
    import h5py
    n = len(tilts)
    it = iter(frames)
    f0 = np.asarray(next(it))
    ny, nx = f0.shape
    cy, cx = centre if centre is not None else (ny // 2, nx // 2)
    S = lambda g, k, v, **a: _put(g, k, v, a)
    with h5py.File(path, "w") as h:
        h.attrs.update(NX_class="NXroot", default="entry1", creator="fitlarbed", file_name=str(path).split("/")[-1],
                       file_time=dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"))
        e = _grp(h, "entry1", "NXentry", default="measurement")
        S(e, "definition", "NXem")
        S(e, "title", title)
        S(e, "experiment_description", description)
        if start_time:
            S(e, "start_time", start_time)
        for i, (a, v) in enumerate((program or {"fitlarbed": ""}).items(), 1):
            p = _grp(_grp(e, "profiling", "NXcs_profiling"), f"program{i}", "NXprogram")
            S(p, "program", a, **({"version": v} if v else {}))
        s = _grp(e, "sample", "NXsample")
        for k, v in sample.items():
            S(s, k, v)
        S(s, "is_simulation", bool(simulation))
        if user:
            g = _grp(e, "user1", "NXuser")
            for k, v in user.items():
                S(g, k, v)
        m = _grp(e, "measurement", "NXem_measurement", default="event1")
        ins = _grp(m, "instrument", "NXem_instrument")
        for k, v in (instrument or {}).items():
            S(ins, k, v)
        ev = _grp(m, "event1", "NXem_event_data", default="sum")
        src = _grp(_grp(_grp(ev, "instrument", "NXem_instrument"), "ebeam_column", "NXebeam_column"),
                   "electron_source", "NXsource")
        S(src, "voltage", float(energy_eV), units="volt")
        ay, ax = ((np.arange(ny) - cy) * scale * 10).astype(np.float32), ((np.arange(nx) - cx) * scale * 10).astype("f4")

        d = _grp(ev, "data1", "NXdata", signal="data", axes=["axis_i", "axis_j", "axis_k"])
        d.attrs.update(axis_i_indices=np.uint32(0), axis_j_indices=np.uint32(1), axis_k_indices=np.uint32(2))
        S(d, "title", title)
        S(d, "axis_i", np.arange(n, dtype=np.float32), long_name="number of the pattern")
        S(d, "axis_j", ay, units="1 / nanometer", long_name="k, rows (1/nm)")
        S(d, "axis_k", ax, units="1 / nanometer", long_name="k, columns (1/nm)")
        S(d, "tilt_x", np.asarray(tilts, "f8")[:, 0], units="milliradian")
        S(d, "tilt_y", np.asarray(tilts, "f8")[:, 1], units="milliradian")
        for k, v in (frame_info or {}).items():
            S(d, k, np.asarray(v))
        data = d.create_dataset("data", (n, ny, nx), f0.dtype, chunks=(1, ny, nx), compression="gzip",
                                compression_opts=4, shuffle=True)
        total, i = np.zeros((ny, nx)), 0
        while f0 is not None:
            data[i] = f0
            total += f0
            i += 1
            f0 = next(it, None)
        if i != n:
            raise ValueError(f"{i} patterns for {n} tilts")
        _sum(ev, total, ay, ax, n, title)
        q = dict(highVoltage_kV=energy_eV / 1e3, tiltAmplitude_mrad=float(np.hypot(*np.asarray(tilts).T).max()),
                 Frames={"%04d" % j: dict(tiltX_mrad=float(t[0]), tiltY_mrad=float(t[1]), tiltX=float(t[0]),
                                          tiltY=float(t[1])) for j, t in enumerate(tilts)})
        N = {"tilts.json": ("beam tilt of every pattern in the layout of the tag group of the QED plug-in "
                            "(written by fitlarbed, no vendor metadata)", {"root": {"QED": q}})}
        N.update(notes or {})
        for j, (name, (text, v)) in enumerate(N.items(), 1):
            g = _grp(e, f"note{j}", "NXnote")
            S(g, "file_name", name)
            S(g, "description", text)
            S(g, "type", "text/plain" if isinstance(v, str) else "application/json")
            S(g, "data", v if isinstance(v, str) else json.dumps(v))
        for name, (cols, units, text) in (tables or {}).items():
            g = _grp(ev, name, "NXcollection")
            S(g, "description", text)
            for k, v in cols.items():
                g.create_dataset(k, data=np.asarray(v), compression="gzip", **({}))
                if k in (units or {}):
                    g[k].attrs["units"] = units[k]
    return path


def _sum(ev, total, ay, ax, n, title):
    s = _grp(ev, "sum", "NXdata", signal="data", axes=["axis_j", "axis_k"])
    s.attrs["SILX_style"] = json.dumps({"signal_scale_type": "log"})                  # read by H5Web and silx
    _put(s, "title", f"{title}: sum of all {n} patterns", {})
    s.create_dataset("data", data=total.astype(np.float64), compression="gzip")
    s["data"].attrs["long_name"] = "sum over all beam tilts"
    _put(s, "axis_j", ay, dict(units="1 / nanometer", long_name="k, rows (1/nm)"))
    _put(s, "axis_k", ax, dict(units="1 / nanometer", long_name="k, columns (1/nm)"))


def add_sum(path):
    """Add the sum of all patterns as default view to an existing NXem file with an image stack (changes the file)."""
    import h5py
    with h5py.File(path, "r+") as h:
        ev = h["entry1/measurement/event1"]
        d = ev["data1"]
        total = np.zeros(d["data"].shape[1:])
        for i in range(0, len(d["data"]), 8):
            total += d["data"][i:i + 8].sum(0, dtype=np.float64)
        if "sum" in ev:
            del ev["sum"]
        t = d["title"][()] if "title" in d else b"LARBED"
        _sum(ev, total, d["axis_j"][()], d["axis_k"][()], len(d["data"]), t.decode() if isinstance(t, bytes) else t)
        ev.attrs["default"] = "sum"
    return path


def _grp(parent, name, cls, **attrs):
    g = parent.require_group(name)
    g.attrs["NX_class"] = cls
    for k, v in attrs.items():
        g.attrs[k] = v
    return g


def _put(g, k, v, attrs):
    g[k] = v
    for a, b in attrs.items():
        g[k].attrs[a] = b


# ------------------------------------------------------------------------------------------------ simulated scans
def from_simulation(folder, T, path, counts=5e5, **kw):
    """Simulated scan of :mod:`fitlarbed.simulate` -> NXem file.  Missing half of the tilts: from the two-fold axis."""
    import os

    from . import simulate as sm
    with open(os.path.join(folder, "sim.json")) as f:
        m = json.load(f)
    o = sm.SimOptions(**m["options"])
    W = [np.load(os.path.join(folder, f"T{T:g}_c{c}.npy"), mmap_mode="r") for c in range(m["configs"])
         if os.path.exists(os.path.join(folder, f"T{T:g}_c{c}.npy"))]
    t = np.array(m["tilts"])
    P = lambda i: np.mean([np.abs(w[i]) ** 2 for w in W], 0).T * counts              # (k_y, k_x)
    mirror = np.flatnonzero(np.hypot(*t.T) > 1e-6)
    T2 = np.r_[t, -t[mirror]]
    src = np.r_[np.arange(len(t)), mirror]
    sym = np.r_[np.zeros(len(t), bool), np.ones(len(mirror), bool)]
    order = np.lexsort((np.round(T2[:, 0], 3), np.round(T2[:, 1], 3)))
    frames = ((P(src[i])[::-1, ::-1] if sym[i] else P(src[i])).astype(np.float32) for i in order)
    c = cr.Crystal.from_dict(m["crystal"]).scaled(T / o.t_ref)
    text = (f"Simulated LARBED scan: frozen-phonon multislice (abTEM), beam along [{' '.join(map(str, m['zone']))}], "
            f"{o.energy_eV / 1e3:g} kV, thickness {o.thickness / 10:g} nm, supercell {o.box / 10:g} nm wide, {o.n} x "
            f"{o.n} pixels, slices {o.slice:g} A, {len(W)} phonon configuration(s) per tilt. Independent (Einstein) "
            f"atomic displacements with <u^2> scaled linearly from {o.t_ref:g} K to {T:g} K"
            + ("; above the melting point this is only a way to choose the vibration amplitude" if T > 2100 else "")
            + f". Gaussian illumination, {1e3 * cr.wavelength(o.energy_eV) * o.spot_sigma:.2f} mrad rms per axis. "
            f"Intensities: expected counts for {counts:g} electrons per pattern, without counting noise. "
            f"{len(mirror)} of the {len(T2)} patterns (by_symmetry = 1) follow from the simulated ones by the two-fold "
            "axis along the beam.")
    return write_larbed(path, frames, T2[order], o.dk, o.energy_eV, f"{c.name} LARBED simulation {T:g} K",
                        dict(name=c.name, description=text, temperature=float(T), thickness=o.thickness / 10,
                             **kw.pop("sample", {})), True, text,
                        notes={"structure.json": ("crystal with <u^2> (A^2) at the simulated temperature", c.to_dict()),
                               "simulation.json": ("options of the simulation", dict(m["options"], T=T, zone=m["zone"],
                                                                                   gx=m["gx"], configs=len(W)))},
                        frame_info=dict(by_symmetry=sym[order].astype(np.uint8)), **kw)

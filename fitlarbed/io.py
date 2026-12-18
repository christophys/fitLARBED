# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""LARBED data sets: series of diffraction patterns with one beam tilt each.

Input: NeXus / NXem files (one or several; a scan is often split into files of 150 frames), as made by EMingest /
pynxtools-em from the .dm3 stacks of the QED plug-in.  The beam tilts (mrad) and the running number of every frame come
from the vendor metadata (tag group QED/Frames/NNNN); files are sorted by these numbers, so their names do not matter.
Frames are read on demand, also lazily from NOMAD (h5py on :class:`fitlarbed.nomad.RemoteFile`).
"""
from __future__ import annotations

import json
import os

import numpy as np


def _qed_tags(h):
    """QED tag group (dict) of an NXem file, or None."""
    import h5py
    found = []

    def visit(name, o):
        if isinstance(o, h5py.Dataset) and o.shape == () and o.dtype.kind in "SO" and name.endswith("/data"):
            v = o[()]
            v = v if isinstance(v, bytes) else str(v).encode()
            if b'"QED"' in v and v[:1] == b"{":
                found.append(v)
    h.visititems(visit)
    for v in found:
        stack = [json.loads(v)]
        while stack:
            d = stack.pop()
            if isinstance(d, dict):
                if isinstance(d.get("QED"), dict):
                    return d["QED"]
                stack.extend(d.values())
    return None


def _stack(h):
    """Largest 3D data set and the scale of its last axis (1/Angstrom per pixel), if stored."""
    import h5py
    best = [None]

    def visit(_n, o):
        if isinstance(o, h5py.Dataset) and o.ndim == 3 and (best[0] is None or o.size > best[0].size):
            best[0] = o
    h.visititems(visit)
    d = best[0]
    if d is None:
        raise ValueError("no image stack (3D data set) in the file")
    scale = None
    for o in d.parent.values():
        if isinstance(o, h5py.Dataset) and o.ndim == 1 and o.shape[0] == d.shape[2] and d.shape[2] > 2:
            u = o.attrs.get("units", "")
            u = u.decode() if isinstance(u, bytes) else str(u)
            if "nanometer" in u.lower() or "nm" in u.lower():
                scale = abs(float(o[1] - o[0])) / 10
    return d, scale


class Series:
    """One file: frames, numbers and tilts."""

    def __init__(self, src, name=None):
        import h5py
        self.name = name or getattr(src, "name", None) or os.path.basename(str(src))
        self.h = h5py.File(src, "r")
        self.data, self.scale = _stack(self.h)
        q = _qed_tags(self.h) or {}
        fr = q.get("Frames") or {}
        keys = sorted((k for k in fr if str(k).strip().isdigit()), key=int)
        n = self.data.shape[0]
        self.tilts = self.numbers = None
        if len(keys) == n:
            self.numbers = np.array([int(k) for k in keys])
            f = [fr[k] for k in keys]
            mrad = all("tiltX_mrad" in d for d in f)
            self.tilts = np.array([[d.get("tiltX_mrad" if mrad else "tiltX", np.nan),
                                    d.get("tiltY_mrad" if mrad else "tiltY", np.nan)] for d in f], float)
            self.nominal = np.array([[d.get("tiltX", np.nan), d.get("tiltY", np.nan)] for d in f], float)
        g = self.data.parent
        if self.tilts is None and "tilt_x" in g and "tilt_y" in g and len(g["tilt_x"]) == n:
            self.tilts = self.nominal = np.stack([g["tilt_x"][()], g["tilt_y"][()]], 1).astype(float)
        self.energy_eV = None
        for p in ("entry1/measurement/event1/instrument/ebeam_column/electron_source/voltage",):
            if p in self.h:
                self.energy_eV = float(self.h[p][()])


class LarbedData:
    """A LARBED scan from one or several files.  len(d) frames; d[i]: pattern as float32; d.tilts: mrad, (n, 2)."""

    def __init__(self, sources, names=None, tilts=None):
        sources = [sources] if isinstance(sources, (str, os.PathLike)) or hasattr(sources, "read") else list(sources)
        s = [Series(x, None if names is None else names[i]) for i, x in enumerate(sources)]
        if all(x.numbers is not None for x in s):
            s.sort(key=lambda x: x.numbers[0])
        self.series = s
        shapes = {x.data.shape[1:] for x in s}
        if len(shapes) != 1:
            raise ValueError(f"the files have different frame sizes: {sorted(shapes)}")
        self.shape = shapes.pop()
        self.index = [(a, i) for a, x in enumerate(s) for i in range(x.data.shape[0])]
        self.scale = next((x.scale for x in s if x.scale), None)
        self.energy_eV = next((x.energy_eV for x in s if x.energy_eV), None) or 200e3
        if tilts is not None:
            self.tilts = np.asarray(tilts, float)
        elif all(x.tilts is not None for x in s):
            self.tilts = np.concatenate([x.tilts for x in s])
        else:
            self.tilts = None
        if self.tilts is not None and len(self.tilts) != len(self.index):
            raise ValueError(f"{len(self.tilts)} tilts for {len(self.index)} frames")
        self.numbers = np.concatenate([x.numbers for x in s]) if all(x.numbers is not None for x in s) \
            else np.arange(len(self.index))
        if len(np.unique(self.numbers)) != len(self.numbers):
            raise ValueError("frame numbers occur twice: do the files belong to different scans?")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        a, j = self.index[i]
        return self.series[a].data[j].astype(np.float32)

    def blocks(self, size=10):
        """(indices, frames) in chunks along the files -- the fast way to read everything."""
        n = 0
        for x in self.series:
            m = x.data.shape[0]
            for i in range(0, m, size):
                b = x.data[i:i + size].astype(np.float32)
                yield np.arange(n + i, n + i + len(b)), b
            n += m

    def summary(self):
        t = self.tilts
        s = f"{len(self)} patterns of {self.shape[0]} x {self.shape[1]} pixels from {len(self.series)} file(s)"
        if t is not None:
            s += f"; beam tilts up to {np.hypot(*(t - t.mean(0)).T).max():.1f} mrad, step {tilt_step(t):.2f} mrad"
        missing = np.setdiff1d(np.arange(self.numbers.min(), self.numbers.max() + 1), self.numbers)
        if len(missing):
            s += f"; {len(missing)} frame(s) missing (number {missing[0]} ...)"
        return s


def tilt_step(t):
    from scipy.spatial import cKDTree
    return float(np.median(cKDTree(t).query(t, k=2)[0][:, 1]))

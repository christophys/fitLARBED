# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""The complete way from raw patterns to intensities, used by the dashboard and by the cluster jobs alike."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from . import crystal as cr
from . import extract as ex


@dataclass
class ExtractSettings:
    g1: tuple = (2, 0, 0)            # basis reflections of the pattern
    g2: tuple = (0, 2, 0)
    gmax: float = 3.6                # reflections up to this |g| (1/Angstrom), as far as they are on the detector
    beam: tuple = ()                 # approximate direct beam (row, column); empty: automatic
    basis: tuple = ()                # ((dr, dc), (dr, dc)) of g1, g2 in pixels; empty: automatic
    scale: float = 0.0               # 1/Angstrom per pixel; 0: from the file
    r_in: float = 0.0                # aperture radius in pixels; 0: radius that contains `enclosed` of a spot
    enclosed: float = 0.96
    ring_gap: float = 2.0
    ring_width: float = 8.0
    use_profile: bool = True         # correct for the spot tails with the mean spot shape
    facets: tuple = ()               # hkl of face normals of small crystals: their streaks are no background
    tails: tuple = ()                # one-sided streaks (dr, dc), e.g. shutter smear
    bad_lines: bool = True
    distortion: bool = True
    saturation: float = 0.0          # counts; spots with a brighter pixel are left out; 0: automatic
    lag: object = "auto"             # frames by which the images lag behind the recorded tilts
    calibrate: bool = True           # map of the tilts from the Bragg lines


@dataclass
class ExtractState:
    centres: np.ndarray = None
    mean: np.ndarray = None
    mx: np.ndarray = None
    basis: np.ndarray = None
    hkl: np.ndarray = None
    offsets: np.ndarray = None
    profile: np.ndarray = None
    radius: np.ndarray = None
    enclosed: np.ndarray = None
    mask: np.ndarray = None
    options: ex.ExtractOptions = None
    notes: list = field(default_factory=list)


def _part(progress, a, b):
    return (lambda f, t="": progress(a + (b - a) * f, t)) if progress else None


def _nearest(basis):
    """Distance of neighbouring spots in pixels."""
    b1, b2 = basis
    return min(np.hypot(*(i * b1 + j * b2)) for i in range(-2, 3) for j in range(-2, 3) if i or j)


def prepare(data, frame, s: ExtractSettings, progress=None, state=None, hkl=None):
    """Direct beam, aligned images, lattice, spot shape -> everything needed for the integration."""
    st = state or ExtractState()
    if st.centres is None:
        st.centres = ex.track_beam(data, s.beam or None, progress=_part(progress, 0, .3))
        st.mean, st.mx = ex.aligned_images(data, st.centres, _part(progress, .3, .7))
    c = st.centres.mean(0)
    ratio, angle, g1 = ex.basis_info(frame, s.g1, s.g2)
    scale = s.scale or data.scale
    if s.basis:
        st.basis = np.array(s.basis, float)
    else:
        # spacing of the spots in pixels: shortest vector of the pattern's lattice
        e = frame.g([s.g1, s.g2])[:, :2]
        d = _nearest(e) / scale if scale else 60.0
        k = float(np.clip(d / 45, 0.3, 1))
        p = ex.peaks(st.mx, sigma=max(1.0, 2.5 * k), min_distance=max(3, int(12 * k)), snr=6 * k)
        st.basis, rms, n = ex.find_lattice(p, c, ratio, angle, g1 / scale if scale else None)
        st.notes.append(f"lattice: {n} of {len(p)} spots indexed, rms {rms:.1f} px")
    hkl = cr.reflections(frame, s.gmax) if hkl is None else np.asarray(hkl)      # 000 first
    hm = ex.in_plane(hkl, s.g1, s.g2)
    off = hm @ st.basis
    if s.distortion:
        off, b, a, n = ex.refine_offsets(st.mx, c, off, hm, radius=float(np.clip(0.3 * _nearest(st.basis), 3, 12)))
        if np.isfinite(a):
            st.notes.append(f"lens distortion fitted to {n} spots: rms {b:.1f} -> {a:.1f} px")
    near = _nearest(st.basis)
    margin = int(np.clip(0.4 * near, 4, 12))
    ok = ((c + off > margin) & (c + off < np.array(data.shape) - margin)).all(1)
    ok[0] = True
    st.hkl, st.offsets = hkl[ok], off[ok]
    half = int(np.clip(0.45 * near, 5, 20))
    try:
        P, st.radius, st.enclosed = ex.spot_profile(data, st.centres, st.offsets, half=half,
                                                    progress=_part(progress, .7, 1))
        st.profile = P / P.sum()
    except ValueError as e:
        st.notes.append(str(e))
    r = s.r_in or (float(np.interp(s.enclosed, st.enclosed, st.radius)) if st.enclosed is not None else 6.0)
    st.mask = ex.bad_pixels(st.mean, c) if s.bad_lines else None
    gd = [np.array(ex.in_plane([f], s.g1, s.g2)[0] @ st.basis).tolist() for f in s.facets]
    if r + s.ring_gap + s.ring_width > near - 0.5 * r:            # dense patterns: smaller aperture and ring
        r = min(r, 0.36 * near)
    st.options = ex.ExtractOptions(r_in=r, r_gap=s.ring_gap, r_out=r + s.ring_gap + s.ring_width, streaks=gd,
                                   tails=[list(map(float, t)) for t in s.tails])
    sat = s.saturation
    if not sat:
        level = ex.saturation_level(data, st.centres)
        if level:
            sat = 0.8 * level
            st.notes.append(f"the camera clips at about {level:.0f} counts: spots above {sat:.0f} are left out")
    st.options.saturation = sat or 6.0e4
    st.notes.append(f"{len(st.hkl) - 1} reflections on the detector, aperture radius {r:.1f} px")
    return st


def finish(inten, frame, s: ExtractSettings, notes=None):
    """Time lag and tilt calibration."""
    notes = [] if notes is None else notes
    if not s.calibrate:
        return inten, None
    auto = s.lag == "auto"
    if not auto and float(s.lag):
        inten = ex.Intensities(inten.hkl, ex.lag_tilts(inten.tilts, float(s.lag)), inten.I, inten.sigma, inten.valid,
                               inten.bg, inten.raw, dict(inten.meta, lag=float(s.lag)))
    cal = ex.calibrate_tilts(inten, frame, inten.meta["energy_eV"], fit_lag=auto and ex._serpentine(inten.tilts))
    if cal["lag"]:
        inten = ex.Intensities(inten.hkl, ex.lag_tilts(inten.tilts, cal["lag"]), inten.I, inten.sigma, inten.valid,
                               inten.bg, inten.raw, dict(inten.meta, lag=cal["lag"]))
        notes.append(f"images lag {cal['lag']:.2f} frames behind the recorded tilts (corrected)")
    notes.append("tilt map from %d reflections: deviation %.2f mrad, scale %.3f / %.3f%s" % (
        cal["used"], cal["rms"], *cal["sing"], ", mirrored" if cal["flip"] else ""))
    return ex.apply_calibration(inten, cal, frame), cal


def run(data, frame, s: ExtractSettings, progress=None, stop=None, state=None, hkl=None):
    """Raw data -> (Intensities in the crystal frame, ExtractState)."""
    st = prepare(data, frame, s, _part(progress, 0, .3), state, hkl)
    r = ex.extract(data, st.centres, st.offsets, st.hkl, st.options, st.mask, st.profile if s.use_profile else None,
                   _part(progress, .3, 1), stop)
    r.meta.update(settings=asdict(s), basis=st.basis.tolist())
    r, _ = finish(r, frame, s, st.notes)
    r.meta["notes"] = list(st.notes)
    return r, st


def projected_potential(u, hkl, frame, energy_eV, n=160, cells=1.0, g1=None, g2=None):
    """Mean inner-potential-free projected potential (V) in the plane perpendicular to the zone axis.
    Returns (x, y in Angstrom, map)."""
    g = frame.g(hkl)[:, :2]
    c = frame.crystal
    ext = cells * max(np.linalg.norm(c.cell @ frame.axes[:2].T, axis=1))
    x = np.linspace(0, ext, n)
    e1, e2 = np.exp(2j * np.pi * np.outer(x, g[:, 0])), np.exp(2j * np.pi * np.outer(x, g[:, 1]))
    v = 2 * ((e1 * u) @ e2.T).real                          # u holds one of each pair (g, -g)
    return x, x, v * 150.4121 / cr.gamma(energy_eV)         # h^2 / (2 m0 e) = 150.41 V A^2

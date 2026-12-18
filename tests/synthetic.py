"""A small synthetic LARBED scan of MgO [001] written like the NXem files of EMingest (serpentine, split, lagging)."""
import json

import h5py
import numpy as np
import torch

from fitlarbed import crystal as cr
from fitlarbed.model import LarbedModel, ModelOptions

SCALE = 0.02                        # 1/Angstrom per pixel


def frame():
    return cr.Frame(cr.mgo(), (0, 0, 1), (2, 0, 0))


def scan(radius=8, step=1.6):
    t, rows = [], range(-radius, radius + 1)
    for n, y in enumerate(rows):
        x = [v for v in range(-radius, radius + 1) if v * v + y * y <= radius * radius]
        t += [(v * step, y * step) for v in (x if n % 2 == 0 else x[::-1])]
    return np.array(t, float)


def true_map(t):
    a = np.deg2rad(35)
    return 0.95 * t @ np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]) + [-5.0, 4.0]


def model(tilts, thickness=250.0, **k):
    F = frame()
    o = dict(gmax=1.45, selection="coupling", c_strong=10, c_weak=60, absorption="none", centro=True)
    m = LarbedModel(F, tilts, ModelOptions(**{**o, **k}), device="cpu", thickness=thickness)
    u = F.crystal.ug(m.uhkl, 200e3)
    m.x.data = torch.tensor(np.c_[u.real / m.env, u.imag / m.env], dtype=torch.float32)
    return m


def write(folder, lag=1, files=2, counts=2e5, background=8.0, seed=0):
    rng = np.random.default_rng(seed)
    t = scan()
    seen = np.r_[t[:1].repeat(lag, 0), t[:len(t) - lag]] if lag else t        # image i shows tilt i - lag
    m = model(true_map(seen))
    I = m.simulate()
    I[:, 0] += 1.5                                    # the beam also passes beside the particle
    g = frame().g(m.hkl)[:, :2] / SCALE
    c, s = np.cos(.4), np.sin(.4)
    off = g @ np.array([[c, s], [-s, c]]) * [1, 1.03]
    n = 160
    yy, xx = np.mgrid[:n, :n]
    names, num = [], np.arange(len(t))
    P = np.zeros((len(t), n, n), np.float32)
    r = np.hypot(yy - 80, xx - 80)
    for i in range(len(t)):
        d = 80 + rng.normal(0, .4, 2)
        f = background * np.exp(-r / 60)
        for j, o in enumerate(off):
            if I[i, j] * counts > .5 and (abs(o) < 75).all():
                f = f + counts * I[i, j] * np.exp(-((yy - d[0] - o[0]) ** 2 + (xx - d[1] - o[1]) ** 2) / 4.5) / (4.5 * np.pi)
        P[i] = rng.poisson(np.clip(f, 0, None))
    for k, idx in enumerate(np.array_split(num, files)):
        p = folder / f"scan_{files - k}.nxs"                                   # names deliberately in wrong order
        fr = {f"{q:04d}": dict(tiltX=float(t[q, 0]), tiltY=float(t[q, 1]), tiltX_mrad=float(t[q, 0]),
                               tiltY_mrad=float(t[q, 1])) for q in idx}
        with h5py.File(p, "w") as h:
            e = h.create_group("entry1/measurement/event1/data1")
            e.create_dataset("data", data=np.clip(P[idx], 0, 65535).astype(np.uint16), chunks=(2, 80, 160), compression=1)
            a = e.create_dataset("axis_k", data=np.arange(n) * SCALE * 10)
            a.attrs["units"] = "1 / nanometer"
            h["entry1/note1/data"] = np.bytes_(json.dumps({"ImageList": {"TagGroup0": {"ImageTags": {"QED": {"Frames": fr}}}}}))
            h["entry1/measurement/event1/instrument/ebeam_column/electron_source/voltage"] = 200000.0
        names.append(p)
    return names, t

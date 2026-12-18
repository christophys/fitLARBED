"""Error of the beam selection: beta-Ga2O3 [010], 200 kV, 385 Angstrom, no vibrations, against 353 coupled beams.

Tilts: the 253 of the simulated scan, up to 95 mrad.
    python docs/beam_selection.py <folder of fitlarbed.simulate>"""
import sys

import numpy as np

from fitlarbed import crystal as cr
from fitlarbed import simulate as sm
from fitlarbed.model import LarbedModel, ModelOptions

F = cr.Frame(cr.ga2o3().scaled(0), (0, 1, 0), (1, 0, 0))
tilts = np.asarray(sm.unfold_twofold(sm.intensities(sys.argv[1], 1800)[0]).tilts)
t0 = np.linalg.norm(tilts, axis=1)


def run(**k):
    o = ModelOptions(absorption="none", chunk=16, **k)
    m = LarbedModel(F, tilts, o)
    m = LarbedModel(F, tilts, o, u0=F.crystal.ug(m.uhkl, 2e5), thickness=385.0)
    return m, m.simulate(), m.category()


ref, R, _ = run(gmax=1.8, s_strong=9, s_weak=0)
index = {tuple(h): i for i, h in enumerate(ref.hkl)}
for k in (dict(gmax=.8, s_strong=.02, s_weak=0), dict(gmax=1.0, s_strong=.03, s_weak=0),
          dict(gmax=1.6, selection="coupling", c_strong=10, c_weak=60),
          dict(gmax=1.8, selection="coupling", c_strong=10, c_weak=50),
          dict(gmax=1.8, selection="coupling", c_strong=40, c_weak=100)):
    m, I, c = run(**k)
    r, g = R[:, [index[tuple(h)] for h in m.hkl]], np.linalg.norm(F.g(m.hkl), axis=1)
    print(k, "strong %.0f weak %.0f (mean)" % ((c == 2).sum(1).mean(), (c == 1).sum(1).mean()))
    for name, p in (("all tilts", t0 >= 0), ("< 15 mrad", t0 < 15), (">= 15 mrad", t0 >= 15)):
        e = []
        for lo, hi in ((.01, .3), (.3, .7), (.7, 1.0)):
            w = (c > 0) & (g > lo) & (g <= hi) & p[:, None]
            e.append("%.0f" % (100 * np.abs(I - r)[w].sum() / r[w].sum()))
        print("   ", name, p.sum(), " / ".join(e), "%")

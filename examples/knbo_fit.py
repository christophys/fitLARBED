"""K2Nb14O36 (K2O . 7 Nb2O5; NOMAD project _K5C0N-2T3qGu66J5qonkQ of the HU Berlin, 1009 tilts, 200 kV).

    python examples/knbo_fit.py "data/*.nxs" [--start patterson | kinematic] [--seed 0] [--convergence 0.3]

Only the cell and the composition are used.  Checks that need no structure model: every 8th tilt is withheld, and |U| of
reflections that are equivalent in the Laue class 4/mmm (not imposed) are compared."""
import argparse

import numpy as np
from common3d import intensities, part, withheld_r

from fitlarbed import crystal as cr
from fitlarbed import lattice3d as l3
from fitlarbed.fit import Fit, FitOptions
from fitlarbed.model import ModelOptions
from fitlarbed.pipeline3d import Settings3D

ap = argparse.ArgumentParser()
ap.add_argument("files"), ap.add_argument("--start", default="patterson"), ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=120), ap.add_argument("--thickness", type=float, default=1350.0)
ap.add_argument("--kinematic-weight", type=float, default=0.0), ap.add_argument("--convergence", type=float, default=0.3)
a = ap.parse_args()
X = cr.knbo()
q, F = intensities(a.files, X, Settings3D(gmax=.9), "knbo_intensities.npz")
m = ModelOptions(energy_eV=q.meta["energy_eV"], gmax=.75, s_strong=.004, s_weak=.015, laue=True, absorption="none",
                 convergence=a.convergence, chunk=32)
o = FitOptions(start=a.start, seed=a.seed, epochs=a.epochs, scale="pattern", rel_error=.15, floor=2e-3, batch=64, lr=.03,
               lr_geometry=.03, refine_tilt_map=True, frame_tilt=.3, robust=6.0, s_data=.01,
               kinematic_weight=a.kinematic_weight, refine_convergence=a.convergence > 0)
hold = np.arange(len(q.tilts)) % 8 == 3
f = Fit(F, part(q, np.flatnonzero(~hold)), m, o, a.thickness)
f.run(progress=lambda p, t: print(t, flush=True))
f.save(f"knbo_{a.start}_{a.seed}_c{a.convergence:g}_k{a.kinematic_weight:g}.npz")
h = np.flatnonzero(hold)
print("R %.1f %%; withheld tilts %.1f %% (start values %.1f %%); thickness %.0f A; convergence %.2f mrad" % (
    100 * f.history[-1][1], 100 * withheld_r(f, q, h), 100 * withheld_r(f, q, h, f.u_start), f.mean_thickness(),
    f.result()["convergence"]))
K = 1 / cr.wavelength(m.energy_eV)
G = F.g(q.hkl)
s = (-(2 * K * cr.directions(q.tilts) @ G.T) - (G ** 2).sum(1)) / (2 * K)
seen = {tuple(v) for v in q.hkl[(np.abs(s) < .002).sum(0) > 3].tolist()}
H, g = f.model.uhkl, np.linalg.norm(F.g(f.model.uhkl), axis=1)
ok = np.array([tuple(v) in seen or tuple(-v) in seen for v in H]) & (g < .75)
ops = [lambda v: (v[1], v[0], v[2]), lambda v: (-v[1], v[0], v[2]), lambda v: (v[0], -v[1], v[2]),
       lambda v: (v[0], v[1], -v[2]), lambda v: (v[1], v[0], -v[2]), lambda v: (v[1], -v[0], v[2]),
       lambda v: (-v[0], v[1], v[2])]
for name, u in (("start", f.u_start), ("fit", f.model.u())):
    v = np.abs(np.r_[u[ok], u[ok]])
    R, n = l3.symmetry_agreement(np.r_[H[ok], -H[ok]], v, ops)
    rnd = np.mean([np.abs(v - np.random.default_rng(i).permutation(v)).sum() / (2 * v.sum()) for i in range(20)])
    print("%s: |U| of 4/mmm equivalents differ by R = %.0f %% (%d pairs, random pairs %.0f %%)" % (
        name, 100 * R, n // 2, 100 * rnd))

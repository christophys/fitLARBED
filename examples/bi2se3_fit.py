"""Bi2Se3 film (NOMAD project xIocFzVpS36t0x4NHSDZtg of the HU Berlin, 1373 tilts, 120 kV).

    python examples/bi2se3_fit.py "data/*.nxs" [--start structure | disturbed | patterson | kinematic] [--seed 0]

All reflections of a spot (a rod along c*) are added coherently; twin domains (180 degrees about c) share the structure
factors; the thickness is a histogram over whole quintuple layers; every 5th tilt is withheld from the fit."""
import argparse

import numpy as np
from common3d import intensities, part, withheld_r

from fitlarbed import crystal as cr
from fitlarbed.fit import Fit, FitOptions
from fitlarbed.model import ModelOptions
from fitlarbed.pipeline3d import Settings3D

ap = argparse.ArgumentParser()
ap.add_argument("files"), ap.add_argument("--start", default="structure"), ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=60), ap.add_argument("--no-twin", action="store_true")
ap.add_argument("--kinematic-weight", type=float, default=0.0), ap.add_argument("--convergence", type=float, default=0.0)
a = ap.parse_args()
X = cr.bi2se3()
q, F = intensities(a.files, X, Settings3D(mode="film", gmax=1.3), "bi2se3_intensities.npz")
ql = X.cell[2, 2] / 3
m = ModelOptions(energy_eV=q.meta["energy_eV"], gmax=1.3, s_strong=.03, s_weak=.08, laue=True, rods=True, centro=True,
                 thickness_nodes=tuple(ql * i for i in range(1, 11)), absorption="none", chunk=64,
                 convergence=a.convergence, twins=() if a.no_twin else (((-1, 0, 0), (0, -1, 0), (0, 0, 1)),))
o = FitOptions(start="structure" if a.start == "disturbed" else a.start, seed=a.seed, epochs=a.epochs, scale="global",
               rel_error=.1, floor=5e-3, batch=110, lr_geometry=.04, refine_tilt_map=True, robust=8.0,
               kinematic_weight=a.kinematic_weight, refine_convergence=a.convergence > 0)
hold = np.arange(len(q.tilts)) % 5 == 0
f = Fit(F, part(q, np.flatnonzero(~hold)), m, o, 57.0)
if a.start == "disturbed":
    f.set_u(f.u_start * np.random.default_rng(a.seed).uniform(.6, 1.4, len(f.u_start)))
f.run(progress=lambda p, t: print(t, flush=True))
name = f"bi2se3_{a.start}_{a.seed}_c{a.convergence:g}_k{a.kinematic_weight:g}" + ("_notwin" if a.no_twin else "")
f.save(name + ".npz")
r = f.result()
u, ref, g = r["u"].real, r["u_model"].real, np.linalg.norm(F.g(r["hkl"]), axis=1)
w = np.abs(ref) > 1e-4
k = (u * ref)[w & (g < 1.3)].sum() / (u * u)[w & (g < 1.3)].sum()                 # film: only relative values are fixed
print("R %.1f %%, withheld tilts %.1f %%; twins %s; quintuple layers %s; scale of U %.2f; convergence %.2f" % (
    100 * f.history[-1][1], 100 * withheld_r(f, q, np.flatnonzero(hold)), r["twin_shares"].round(2),
    r["thickness_shares"].round(2), k, r["convergence"]))
for lo, hi in ((0, .5), (.5, .9), (.9, 1.3)):
    s = w & (g > lo) & (g <= hi)
    print("|g| %.1f - %.1f: R(U) = %.0f %%, correlation %.2f (%d)" % (lo, hi, 100 * np.abs(k * u - ref)[s].sum() / np.abs(
        ref)[s].sum(), (u * ref)[s].sum() / np.sqrt((u[s] ** 2).sum() * (ref[s] ** 2).sum()), s.sum()))

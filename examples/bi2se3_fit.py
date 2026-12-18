"""Bi2Se3 film (NOMAD project xIocFzVpS36t0x4NHSDZtg of the HU Berlin, 1373 tilts, 120 kV).

    python examples/bi2se3_fit.py "data/*.nxs" [--start structure | disturbed | patterson | kinematic] [--seed 0]

All reflections of a spot (a rod along c*) are added coherently; twin domains (180 degrees about c) share the structure
factors; the thickness is a histogram over whole quintuple layers; every 5th tilt is withheld from the fit.

The beam moves over a fold of the film during the scan. Local crystal tilt, thickness, twin share and bending inside the
beam are therefore smooth maps over the beam tilt (--flat: without them). They are fitted first, with fixed structure
factors, then together with the structure factors."""
import argparse
from dataclasses import replace

import numpy as np
from common3d import intensities, part, withheld_r

from fitlarbed import crystal as cr
from fitlarbed.fit import Fit, FitOptions
from fitlarbed.model import ModelOptions
from fitlarbed.pipeline3d import Settings3D

ap = argparse.ArgumentParser()
ap.add_argument("files"), ap.add_argument("--start", default="structure"), ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=50), ap.add_argument("--first", type=int, default=14)
ap.add_argument("--flat", action="store_true"), ap.add_argument("--every", type=int, default=1)
ap.add_argument("--step", type=float, default=25.0), ap.add_argument("--no-twin", action="store_true")
ap.add_argument("--kinematic-weight", type=float, default=0.0), ap.add_argument("--convergence", type=float, default=0.0)
a = ap.parse_args()
X = cr.bi2se3()
q, F = intensities(a.files, X, Settings3D(mode="film", gmax=1.3), "bi2se3_intensities.npz")
ql = X.cell[2, 2] / 3
m = ModelOptions(energy_eV=q.meta["energy_eV"], gmax=1.3, s_strong=.03, s_weak=.08, laue=True, rods=True, centro=True,
                 thickness_nodes=tuple(ql * i for i in (1, 3, 5, 6, 7, 8, 9, 10, 12, 14)), absorption="none", chunk=55,
                 convergence=a.convergence, twins=() if a.no_twin else (((-1, 0, 0), (0, -1, 0), (0, 0, 1)),),
                 field=() if a.flat else ("tilt", "thickness", "bend") + (() if a.no_twin else ("twins",)),
                 field_step=a.step, bend=() if a.flat else (15.0, 0.0))
o = FitOptions(start="structure" if a.start == "disturbed" else a.start, seed=a.seed, epochs=a.first, scale="global",
               rel_error=.1, floor=5e-3, batch=110, lr=1e-9, lr_geometry=.05, refine_offset=a.flat, robust=8.0, background=True,
               kinematic_weight=a.kinematic_weight, refine_convergence=a.convergence > 0)
hold = np.arange(len(q.tilts)) % 5 == 0
used = part(q, np.flatnonzero(~hold)[::a.every])
f = Fit(F, used, m, o, 75.0)
if a.start == "disturbed":
    f.set_u(f.u_start * np.random.default_rng(a.seed).uniform(.6, 1.4, len(f.u_start)))
show = dict(progress=lambda p, t: print(t, flush=True))
if a.start in ("structure", "disturbed"):                                        # maps first, structure factors fixed
    f.run(**show)
    print("structure factors fixed: R %.1f %%, withheld tilts %.1f %%" % (
        100 * f.history[-1][1], 100 * withheld_r(f, q, np.flatnonzero(hold))), flush=True)
first, f = f, Fit(F, used, m, replace(o, lr=.02, epochs=a.epochs), 75.0)
f.model.load_state_dict(first.model.state_dict())
f.log_bg.data.copy_(first.log_bg.data)
f.run(**show)
name = f"bi2se3_{a.start}_{a.seed}_c{a.convergence:g}_k{a.kinematic_weight:g}" + "_notwin" * a.no_twin + "_flat" * a.flat
f.save(name + ".npz")
r = f.result()
if not a.flat:
    from fitlarbed.app import local_figure
    local_figure(f.model.tilts, r).savefig(name + "_maps.png", dpi=130)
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

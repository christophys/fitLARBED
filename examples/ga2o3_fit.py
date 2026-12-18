"""beta-Ga2O3 [010]: fit of simulated data (python -m fitlarbed.simulate --half --box 60 --n 600 --sigma 7 --out sim ...).

    python examples/ga2o3_fit.py sim 7200 --model weak --start static [--withhold 0.5]

The start values are those of the static crystal (0 K) -- or, with --start low, only their part below --withhold, all
higher orders zero.  --withhold G: reflections with |g| > G are not used in the fit."""
import argparse

import numpy as np

from fitlarbed import crystal as cr
from fitlarbed import simulate as sm
from fitlarbed.fit import Fit, FitOptions, compare
from fitlarbed.model import ModelOptions

ap = argparse.ArgumentParser()
ap.add_argument("sim"), ap.add_argument("T", type=float)
ap.add_argument("--model", choices=["weak", "strong"], default="weak")
ap.add_argument("--start", choices=["static", "low", "random"], default="static")
ap.add_argument("--withhold", type=float, default=0.0)
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--convergence", type=float, default=0.0, help="semi-angle in mrad (start value, refined)")
ap.add_argument("--kinematic-weight", type=float, default=0.0)
a = ap.parse_args()
q, F = sm.intensities(a.sim, a.T)
q = sm.unfold_twofold(q)
F = cr.Frame(cr.ga2o3().scaled(0), (0, 1, 0), (1, 0, 0))                    # the fit knows the static crystal only
truth = cr.ga2o3().scaled(a.T / 273)
m = ModelOptions(gmax=1.6, selection="coupling", c_strong=10, c_weak=60, convergence=a.convergence) if a.model == "weak" else \
    ModelOptions(gmax=0.8, s_strong=0.02, s_weak=0.0)
f = Fit(F, q, m, FitOptions(start="random" if a.start == "random" else "structure", epochs=a.epochs, scale="pattern", rel_error=.05, floor=1e-3, batch=64,
                            g_data=a.withhold, s_data=0 if a.kinematic_weight else .02, lr=.05 if a.start == "random" else .03,
                            refine_convergence=a.convergence > 0, kinematic_weight=a.kinematic_weight), 385.0)
if a.start == "low":
    f.set_u(np.where(np.linalg.norm(F.g(f.model.uhkl), axis=1) < a.withhold, f.u_start, 0))
f.run(progress=lambda p, t: print(t, flush=True))
print("convergence %.2f mrad, misfit %.3f, R %.1f %%" % (f.result()["convergence"], f.history[-1][0], 100 * f.history[-1][1]))
for r in compare(f.model.u(), truth.ug(f.model.uhkl, 200e3), f.model.uhkl, F, (0, .3, .5, .7, 1.0))[0]:
    print("|g| %.1f - %.1f: R = %3.0f %%, correlation %.3f (%d structure factors)" % (
        r["lo"], r["hi"], 100 * r["R"], r["cc"], r["n"]))

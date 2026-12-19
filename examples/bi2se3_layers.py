# SPDX-License-Identifier: BSD-3-Clause
"""Bi2Se3 film with twins and stacking faults, calculated layer by layer (fitlarbed/layers.py).

    python examples/bi2se3_layers.py intensities.npz                       start: known structure
    python examples/bi2se3_layers.py intensities.npz --starts 8            random phases, independent of each other
    python examples/bi2se3_layers.py intensities.npz --starts 8 --swarm    the same as a particle swarm

intensities.npz: extracted as a 3D thin film (tab 2, or examples/bi2se3_fit.py).  Every 5th tilt is withheld from the
fit and judges the result."""
import argparse
import os

import numpy as np
import torch

from fitlarbed import crystal as cr
from fitlarbed.app import local_figure, stack_figure
from fitlarbed.extract import Intensities
from fitlarbed.fit import FitOptions
from fitlarbed.layers import LayerFit
from fitlarbed.model import ModelOptions
from fitlarbed.search import run_many

ap = argparse.ArgumentParser()
ap.add_argument("data"), ap.add_argument("--starts", type=int, default=0), ap.add_argument("--swarm", action="store_true")
ap.add_argument("--absorption", default="none", choices=["none", "proportional", "free"])
ap.add_argument("--complex", action="store_true"), ap.add_argument("--epochs", type=int, default=60), ap.add_argument("--first", type=int, default=0)
ap.add_argument("--stacking", default="faults", choices=["perfect", "faults", "any"]), ap.add_argument("--out", default=".")
a = ap.parse_args()
q = Intensities.load(a.data)
F = cr.Frame.from_dict(cr.bi2se3(), q.meta["frame"])
hold = np.arange(len(q.tilts)) % 5 == 0
part = lambda i: Intensities(q.hkl, q.tilts[i], q.I[i], q.sigma[i], q.valid[i], meta=q.meta)
reach = float(np.abs(q.tilts).max())
mo = ModelOptions(kind="layers", energy_eV=q.meta["energy_eV"], gmax=1.36, centro=not a.complex, absorption=a.absorption, stacking=a.stacking,
                  field=("tilt", "thickness", "bend"), field_step=25.0, field_range=reach, bend=(15.0, 0.0))
film = os.path.join(a.out, f"bi2se3_film_{a.stacking}.npz")                     # shared by all starts and options


def make(start, seed, data=part(~hold)):
    return LayerFit(F, data, mo, FitOptions(epochs=a.epochs, start=start, seed=seed, rel_error=.1, floor=5e-3,
                                            background=True), 75.0, film=film, progress=lambda x, t: None)


starts = [(f"random {k}", "kinematic", k, True) for k in range(a.first, a.first + a.starts)] or [("known", "structure", 0, False)]
runs = run_many(make, starts, a.epochs, a.swarm, progress=lambda x, t: print(f"{100 * x:3.0f} % {t}", flush=True))
for name, f in runs:
    print(f"{name:10s} misfit {f.final:.3f}  R {100 * f.history[-1][1]:.1f} %  correlation with the structure "
          f"{f.result()['cc']:.3f}  mean thickness {f.mean_thickness():.0f} A")
f = runs[0][1]
print(*f.notes, sep="\n")


def withheld_r(f):
    """R factor of the tilts that were not fitted."""
    g = make("structure", 0, part(hold))
    g.model.set_stacks(f.model.stacks)
    g.model.load_state_dict({k: v for k, v in f.model.state_dict().items() if k not in ("f_B", "t_tilts")}, strict=False)
    M, I, v = [], g.I_np * g.norm, g.use
    with torch.no_grad():
        for i in np.array_split(np.arange(len(I)), 4):
            M.append(g.model.intensities(i) * torch.exp(f.model.log_s) + torch.exp(f.log_bg)[None])
    M = torch.cat(M).cpu().numpy() * f.norm
    return float((abs(M - I) * v).sum() / (I * v).sum())


print("R of the withheld tilts: %.1f %%" % (100 * withheld_r(f)))
name = os.path.join(a.out, "bi2se3_layers_" + ("swarm" if a.swarm else "random" if a.starts else "known") + (
    "" if a.absorption == "none" else "_" + a.absorption) + "_complex" * a.complex)
f.save(name + ".npz")
r = f.result()
for s in r["shells"]:
    print("%.1f < |g| <= %.1f: deviation from the known U %.0f %% (%d independent)" % (s["lo"], s["hi"], 100 * s["R"], s["n"]))
if a.absorption == "proportional":
    print("absorptive / elastic potential: %.3f" % r["kappa"])
for i in np.argsort(-r["stack_shares"])[:10]:
    print("%5.1f %%  %s" % (100 * r["stack_shares"][i], r["stacks"][i]))
stack_figure(r).savefig(name + "_stacks.png", dpi=130)
local_figure(f.model.tilts, r).savefig(name + "_maps.png", dpi=130)

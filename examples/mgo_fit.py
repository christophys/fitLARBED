"""MgO nanocubes (NOMAD project fKhXBFooQNmN54BtAVYMZg of the HU Berlin, 14 .nxs files = one scan of 1961 tilts).

    python examples/mgo_fit.py "data/*.nxs" [--start structure | disturbed | patterson | kinematic] [--seed 0]"""
import argparse
import glob
import os

import numpy as np

from fitlarbed import crystal as cr
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions
from fitlarbed.io import LarbedData
from fitlarbed.model import ModelOptions
from fitlarbed.pipeline import ExtractSettings, run

ap = argparse.ArgumentParser()
ap.add_argument("files"), ap.add_argument("--start", default="structure"), ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--epochs", type=int, default=150)
ap.add_argument("--thickness", type=float, default=700.0, help="centre of the start distribution (Angstrom)")
ap.add_argument("--convergence", type=float, default=0.0, help="semi-angle in mrad (start value, refined)")
ap.add_argument("--kinematic-weight", type=float, default=0.0)
a = ap.parse_args()
F = cr.Frame(cr.mgo(), (0, 0, 1), (2, 0, 0))
if not os.path.exists("intensities.npz"):
    d = LarbedData(sorted(glob.glob(a.files)))
    print(d.summary())
    q, st = run(d, F, ExtractSettings(facets=((1, 0, 0), (0, 1, 0)), tails=((85, -70),)))
    print("\n".join(st.notes))
    q.save("intensities.npz")
q = Intensities.load("intensities.npz")
f = Fit(F, q, ModelOptions(gmax=2.6, selection="coupling", c_strong=10, c_weak=80, centro=True, convergence=a.convergence,
                           thickness_nodes=(150, 300, 500, 800, 1200, 1700, 2400)),
        FitOptions(start="structure" if a.start == "disturbed" else a.start, seed=a.seed, epochs=a.epochs, scale="pattern",
                   rel_error=.1, floor=2e-3, frame_tilt=.3, refine_tilt_map=True, batch=490,
                   refine_convergence=a.convergence > 0, kinematic_weight=a.kinematic_weight), a.thickness)
if a.start == "disturbed":                                                  # +-40 % at random
    f.set_u(f.u_start * np.random.default_rng(a.seed).uniform(.6, 1.4, len(f.u_start)))
f.run(progress=lambda p, t: print(t, flush=True))
f.save(f"mgo_{a.start}_{a.seed}_c{a.convergence:g}_k{a.kinematic_weight:g}_t{a.thickness:g}.npz")
r = f.result()
for s in r["shells"]:
    print("|g| %.1f - %.1f: R = %3.0f %%, correlation %.3f" % (s["lo"], s["hi"], 100 * s["R"], s["cc"]))
print("convergence %.2f mrad, misfit %.3f, R %.1f %%" % (r["convergence"], f.history[-1][0], 100 * f.history[-1][1]))
print("thickness shares", dict(zip(r["thickness_nodes"].tolist(), r["thickness_shares"].round(3).tolist())))

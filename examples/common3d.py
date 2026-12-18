"""Helpers of the three-dimensional examples: intensities, withheld tilts."""
import glob
import os

import numpy as np
import torch

from fitlarbed import crystal as cr
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit
from fitlarbed.io import LarbedData
from fitlarbed.pipeline3d import run3d


def intensities(files, crystal, settings, out):
    if not os.path.exists(out):
        d = LarbedData(sorted(glob.glob(files)))
        print(d.summary())
        q, st = run3d(d, crystal, settings, progress=lambda f, t="": None)
        print("\n".join(st.notes))
        q.save(out)
    q = Intensities.load(out)
    return q, cr.Frame.from_dict(crystal, q.meta["frame"])


def part(q, i):
    return Intensities(q.hkl, q.tilts[i], q.I[i], q.sigma[i], q.valid[i], meta=q.meta)


def withheld_r(fit, q, i, u=None):
    """R factor for tilts that were not used in the fit (scale as in the fit: global, or one per pattern).  u: other structure factors."""
    f = Fit(fit.frame, part(q, i), fit.model.opt, fit.o, fit.mean_thickness())
    own, sd = f.model.state_dict(), fit.model.state_dict()
    for k in ("log_t", "log_w", "kappa", "offset", "tmap", "log_conv", "twin_logit",
              "field_tilt", "field_thick", "field_twin", "bend", "field_bend"):
        own[k].copy_(sd[k])
    look = {tuple(h): j for j, h in enumerate(fit.model.uhkl)}
    v = fit.model.u() if u is None else u
    f.set_u(np.array([v[look[tuple(h)]] if tuple(h) in look else 0 for h in f.model.uhkl], complex))
    ih = {tuple(x): i for i, x in enumerate(fit.model.hkl)}                  # background per reflection
    f.log_bg.data = torch.as_tensor([float(fit.log_bg[ih[tuple(x)]]) if tuple(x) in ih else -7.0 for x in f.model.hkl],
                                    dtype=f.log_bg.dtype) + float(np.log(fit.norm / f.norm))
    if fit.s:
        f.s = fit.s * fit.norm / f.norm
    with torch.no_grad():
        M = f.on_data() / f.norm
    j = np.flatnonzero(f.col >= 0)
    D = np.zeros_like(f.I_np)
    D[:, j] = np.nan_to_num(M[:, f.col[j]])
    return float(np.abs((D - f.I_np) * f.use).sum() / (f.I_np * f.use).sum())

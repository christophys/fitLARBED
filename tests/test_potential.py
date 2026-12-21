import numpy as np
import torch
from synthetic import frame, model

from fitlarbed import crystal as cr
from fitlarbed import potential as po
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions
from fitlarbed.model import ModelOptions


def _fit(epochs, noise=0.05):
    rng = np.random.default_rng(2)
    t = rng.uniform(-25, 25, (120, 2))
    m = model(t, gmax=1.5, c_strong=20, c_weak=60)
    I = m.simulate()
    I = I * (1 + noise * rng.standard_normal(I.shape)) + 2e-4 * rng.standard_normal(I.shape)
    q = Intensities(m.hkl, t, I, np.full_like(I, 3e-4), np.ones(I.shape, bool), meta=dict(energy_eV=2e5))
    return Fit(frame(), q, ModelOptions(gmax=1.5, selection="coupling", c_strong=20, c_weak=60, centro=True),
               FitOptions(start="disturbed", epochs=epochs, scale="global"), 235.0, "cpu")


def test_l1_prefers_sharp_atoms():
    f = _fit(1)
    u = torch.as_tensor(frame().crystal.ug(f.model.uhkl, 2e5))
    signs = torch.as_tensor(np.exp(1j * np.pi * np.random.default_rng(1).integers(0, 2, len(u))))
    assert f.sparsity(u) < 0.8 * f.sparsity(u * signs)                     # same |U|, atoms vs. noise


def test_corner_of_an_l():
    misfit = np.array([1.0, 1.0, 1.01, 1.05, 2.0, 5.0])
    penalty = np.array([10.0, 5.0, 2.0, 1.1, 1.0, .95])
    assert po.corner(misfit, penalty) == 3


def test_l_curve_finds_a_weight_and_keeps_its_solution():
    f = _fit(120).run()
    lc = po.l_curve(f, [0, .3, 3, 30], 30)
    assert 0 < lc["best"] < 3 and f.o.l1 == lc["lam"][lc["best"]]
    assert lc["misfit"][-1] > lc["misfit"][0] and lc["penalty"][-1] < lc["penalty"][0]
    assert np.allclose(f.model.u(), lc["u"][lc["best"]]) and f.result()["cc"] > .998
    f.o.epochs = f.epoch + 5
    f.run()                                                                  # continues with that weight


def test_volume_projection_and_isosurface():
    c, F, e = cr.mgo(), frame(), 2e5
    H = np.array([(a, b, l) for a in range(-7, 8) for b in range(-7, 8) for l in range(0, 8)
                  if l > 0 or b > 0 or (b == 0 and a > 0)])
    H = H[np.linalg.norm(c.g(H), axis=1) < 1.6]
    u = c.ug(H, e)
    assert po.is_3d(H, F) and not po.is_3d(H[H[:, 2] == 0], F)
    V = po.volume(u, H, c, e)
    assert np.unravel_index(V.argmax(), V.shape) == (0, 0, 0)               # Mg at the origin
    z = H[:, 2] == 0
    _, _, thick = po.projection(u, H, F, e, slab=1e5, n=80, cells=1)
    _, _, zolz = po.projection(u[z], H[z], F, e, slab=30, n=80, cells=1)
    assert abs(thick - zolz).max() < 1e-2 * abs(zolz).max()                  # Fourier slice: only the plane g.n = 0
    _, _, turned = po.projection(u, H, F, e, 90, 0, slab=1e5, n=80, cells=1)  # [001] turned by 90 deg about x: [0 -1 0]
    y = H[:, 1] == 0
    _, _, ref = po.projection(u[y], H[y], F, e, 90, 0, slab=30, n=80, cells=1)
    assert abs(turned - ref).max() < 1e-2 * abs(ref).max()
    vert, faces = po.isosurface(V, c, po.view_axes(F, 10, 5), 0.5 * V.max())
    assert len(faces) > 100 and np.isfinite(vert).all()
    po.figure3d(u, H, F, e, 10, 5, V=V)

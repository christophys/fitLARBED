import numpy as np
from synthetic import frame, model

from fitlarbed import crystal as cr
from fitlarbed import flipping as fl
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions, compare
from fitlarbed.model import ModelOptions

OPT = dict(gmax=1.45, s_strong=.03, s_weak=.06, absorption="none")


def _ga2o3():
    F = cr.Frame(cr.ga2o3(), (0, 1, 0), (1, 0, 0))
    h = np.array([(a, 0, c) for a in range(-14, 15) for c in range(-7, 8)])
    h = h[(np.linalg.norm(F.g(h), axis=1) > 0) & (np.linalg.norm(F.g(h), axis=1) < 2.0)]
    h = h[(h[:, 0] > 0) | ((h[:, 0] == 0) & (h[:, 2] > 0))]                       # one of each pair
    return F, h, F.crystal.ug(h, 200e3) * np.exp(2j * np.pi * h @ np.array([.13, 0, .29]))


def test_map_round_trip():
    F, h, u = _ga2o3()
    n = fl.grid_shape(h)
    back, mean = fl.from_map(fl.to_map(u, h, n), h, n)
    assert np.allclose(back, u, atol=1e-9 * abs(u).max()) and abs(mean) < 1e-12


def test_charge_flipping_finds_phases_from_true_moduli():
    F, h, u = _ga2o3()
    n = fl.grid_shape(h)
    rng = np.random.default_rng(0)
    v, c = abs(u) * np.exp(1j * rng.uniform(0, 2 * np.pi, len(u))), 0.0
    before = compare(v, u, h, F)[2]
    for _ in range(150):
        W, c, frac = fl.flip(fl.to_map(v, h, n), c, 0.6)
        v = abs(u) * np.exp(1j * np.angle(fl.from_map(W, h, n)[0]))
    assert compare(v, u, h, F)[2] > max(0.6, before + 0.3) and 0 < frac < 1


def test_flipping_step_keeps_what_the_data_fix_and_runs_in_the_fit():
    r = np.arange(-30, 31, 10.0)
    t = np.array([(x, y) for x in r for y in r if x * x + y * y <= 900])
    m = model(t, 30.0, **OPT)
    I = m.simulate()
    q = Intensities(m.hkl, t, I, 0.02 * I + 1e-5, np.ones(I.shape, bool))
    f = Fit(frame(), q, ModelOptions(**OPT), FitOptions(start="kinematic", epochs=12, scale="global", flip_every=4,
                                                         flip_until=0.7, flip_cycles=5), 30.0, device="cpu")
    f.evaluate()
    D = fl.curvature(f, samples=2, patterns=20).mean(1)
    g = np.linalg.norm(f.frame.g(f.model.uhkl), axis=1)
    lo, hi = g < np.quantile(g, .2), g > np.quantile(g, .8)
    assert np.median(D[lo]) > 10 * np.median(D[hi])                        # data fix the low orders firmly
    f.run()
    assert [s["epoch"] for s in f.flipper.log] == [4, 8] and all(0 < s["flipped"] < 1 for s in f.flipper.log)
    assert np.isfinite(f.evaluate())

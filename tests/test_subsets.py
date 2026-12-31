import numpy as np
from synthetic import frame, model

from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions
from fitlarbed.model import ModelOptions

OPT = dict(gmax=1.45, s_strong=.03, s_weak=.06, absorption="none")


def _q():
    r = np.arange(-30, 31, 10.0)
    t = np.array([(x, y) for x in r for y in r if x * x + y * y <= 900])
    m = model(t, 15.0, **OPT)
    I = m.simulate()
    return Intensities(m.hkl, t, I, 0.02 * I + 1e-5, np.ones(I.shape, bool))


def _fit(q, **k):
    return Fit(frame(), q, ModelOptions(**OPT), FitOptions(scale="global", **k), 15.0, device="cpu")


def test_random_subsets_change_every_few_epochs_and_differ_between_seeds():
    q = _q()
    a, b = _fit(q, start="kinematic", epochs=6, subset=0.5, subset_every=3, seed=1), \
        _fit(q, start="kinematic", epochs=6, subset=0.5, subset_every=3, seed=2)
    seen = []
    for e in range(6):
        a.epoch = e
        seen.append(a.patterns().copy())
    assert all(len(s) == round(0.5 * len(q.tilts)) for s in seen)
    assert np.array_equal(seen[0], seen[2]) and not np.array_equal(seen[2], seen[3])
    b.epoch = 0
    assert not np.array_equal(b.patterns(), seen[0])
    a.epoch = 0
    a.subset_now = None
    a.run()
    assert np.isfinite(a.evaluate()) and len(a.history) == 6
    assert _fit(q, start="kinematic", subset=1.0).patterns() is None


def test_first_start_three_beam_then_random():
    q = _q()
    f0 = _fit(q, start="triplet_first", seed=0, epochs=1)
    f1 = _fit(q, start="triplet_first", seed=1, epochs=1)
    assert "thickness" in f0.triplet and not hasattr(f1, "triplet")
    assert np.abs(np.angle(f1.u_start)).max() <= 0.0100001                 # second start: phases near 0
    f2 = _fit(q, start="triplet_first", seed=2, epochs=1)
    assert np.abs(np.angle(f2.u_start)).max() > 1.0                         # further starts: random


def test_collapsed_particle_starts_again():
    from fitlarbed.search import Board, Particle
    q = _q()
    a = _fit(q, start="kinematic", epochs=60, seed=1)
    b = _fit(q, start="kinematic", epochs=40, seed=2)
    b.set_u(a.model.u() * np.exp(2j * np.pi * a.model.uhkl @ np.array([.25, .5, 0])))   # same solution, other origin
    board, msgs = Board(), []
    board.put(1, a.evaluate() * 0.5, b.model.u(), 0)                                  # a better particle there
    p = Particle(a, board, 0, every=5, log=msgs.append)
    u0 = a.model.u()
    a.epoch = 5
    p(a)
    assert p.restarts == 1 and "starts again" in msgs[-1]
    assert np.allclose(abs(a.model.u()), abs(u0), rtol=1e-5) and p.similarity(u0, a.model.u()) < 0.9
    a.epoch = 10
    p(a)                                                                              # on its own for `free` epochs
    assert p.restarts == 1 and p.free_until == 25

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

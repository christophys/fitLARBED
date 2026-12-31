import numpy as np
import scipy.linalg as sl
import torch
from synthetic import frame, model

from fitlarbed import triplet as tp
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions
from fitlarbed.model import ModelOptions

OPT = dict(gmax=1.45, s_strong=.03, s_weak=.06, absorption="none")


def test_path_coefficients_are_the_derivatives_of_the_scattering_matrix():
    rng = np.random.default_rng(0)
    n, T = 6, 0.7j
    a = np.r_[0, rng.normal(0, 3, n - 1)]
    V = rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n))
    V = V + V.conj().T
    np.fill_diagonal(V, 0)
    psi = lambda e: sl.expm(T * (np.diag(a) + e * V))[:, 0]
    h = 1e-3
    d1 = (psi(h) - psi(-h)) / (2 * h)
    d2 = (psi(h) - 2 * psi(0) + psi(-h)) / (2 * h * h)
    x = T * a
    first = T * tp._first(x) * V[:, 0]
    second = T ** 2 * (tp._second(x[1:], x) * V[:, 1:] * V[1:, 0][None]).sum(1)
    assert np.abs(first[1:] - d1[1:]).max() < 1e-4 * np.abs(d1[1:]).max()
    assert np.abs(second[1:] - d2[1:]).max() < 1e-4 * np.abs(d2[1:]).max()


def _data(thickness=15.0):
    r = np.arange(-30, 31, 6.0)
    t = np.array([(x, y) for x in r for y in r if x * x + y * y <= 900])
    m = model(t, thickness, **OPT)
    I = m.simulate()
    return Intensities(m.hkl, t, I, 0.02 * I + 1e-5, np.ones(I.shape, bool))


def _fit(q, start="kinematic", thickness=15.0):
    return Fit(frame(), q, ModelOptions(**{**OPT, "centro": True}),
               FitOptions(start=start, epochs=5, scale="global", rel_error=.02, floor=1e-4), thickness, device="cpu")


def test_three_beam_paths_follow_the_full_model_and_favour_the_true_phases():
    from fitlarbed import crystal as cr
    from fitlarbed.model import LarbedModel
    F = cr.Frame(cr.ga2o3(), (0, 1, 0), (1, 0, 0))
    r = np.arange(-30, 31, 10.0)
    T = np.array([(x, y) for x in r for y in r if x * x + y * y <= 900])
    o = dict(gmax=1.2, s_strong=.02, s_weak=.05, absorption="none")
    m = LarbedModel(F, T, ModelOptions(**o), device="cpu", thickness=20.0)
    u = F.crystal.ug(m.uhkl, 200e3) * np.exp(2j * np.pi * m.uhkl @ np.array([.13, 0, .29]))     # acentric phases
    I = tp._simulate(m, u)
    f = Fit(F, Intensities(m.hkl, T, I, .03 * I + 1e-6, np.ones(I.shape, bool)), ModelOptions(**o),
            FitOptions(start="kinematic", scale="global", rel_error=.03, floor=1e-4), 20.0, device="cpu")
    t, A, table = tp.kinematic(f, (10.0, 14.0, 20.0, 28.0, 40.0))
    assert 14.0 <= t <= 28.0 and table["error"] >= 0 and not table["edge"]  # thickness from the rocking curves
    ok = np.isfinite(A) & (abs(u) > 1e-3)
    assert np.corrcoef(A[ok], abs(u[ok]))[0, 1] > .9
    use = f.use.copy()
    use[:, 0] = False
    paths = tp.Paths(f.model, use, 20.0, abs(u))
    rng = np.random.default_rng(0)
    b, a, r2 = tp.calibrate(f.model, paths, abs(u), 6, rng, False)
    assert np.median(r2) > .5 and np.median(a) > 0                         # the expansion describes the phase dependence
    sc = tp.Score(f, paths, b, a, r2)
    true = sc.Q(np.angle(u)[None])[0]
    rnd = sc.Q(tp.random_phases(rng, len(u), 30, False))
    assert true > rnd.mean() + 5 * rnd.std()


def test_triplet_start_and_fit_option():
    q = _data()
    f = _fit(q)
    r = tp.triplet_start(f, tp.TripletOptions(starts=6, sweeps=(20, 5, 5), greedy=2, sets=3))
    assert r["u"].shape == (6, len(f.model.uhkl)) and (np.diff(r["gain"]) <= 1e-9).all()
    ph = np.angle(r["u"])
    assert np.allclose(np.sin(ph), 0, atol=1e-6)                          # centric: 0 or pi
    g = _fit(q, start="triplet")
    assert np.isfinite(g.evaluate()) and g.triplet["thickness"] > 0
    g.run(2)


def test_relinearise_keeps_the_better_branch():
    q = _data()
    f = _fit(q)
    f.run(3)
    before = f.evaluate()
    log = tp.relinearise(f, cycles=1, epochs=2, starts=2, sweeps=2, sets=2)
    assert log[0]["kept"] in ("stay", "jump 0", "jump 1") and f.evaluate() <= before * 1.5
    assert torch.isfinite(f.model.x).all()

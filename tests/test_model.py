import numpy as np
import scipy.linalg as sl
import torch
from synthetic import frame, model

from fitlarbed import crystal as cr
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions, align_origin, compare
from fitlarbed.model import ModelOptions, evolve

T = np.random.default_rng(0).uniform(-30, 30, (6, 2))


def test_structure_factors():
    c = cr.mgo()
    h = cr.reflections(frame(), 1.0)
    assert (h[0] == 0).all() and len(h) == 13                               # only even h, k in [001]
    u = c.ug(h, 200e3)
    assert abs(u.imag).max() < 1e-12 and 6.5 < u[1].real * 150.41 / cr.gamma(200e3) < 8.0      # volts
    g = cr.ga2o3()
    assert len(cr.translations(g)) == 1                                      # C centring
    assert abs(g.ug([[1, 0, 0]], 2e5)[0]) < 1e-6 * abs(g.ug([[0, 0, 0]], 2e5)[0])


def test_evolve_matches_expm_and_gradient():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(2, 7, 7)) * .05 + 1j * rng.normal(size=(2, 7, 7)) * .05 + np.array([np.diag(rng.uniform(-1, 1, 7))] * 2)
    c, t = np.array([.08, .07]), np.array([100., 260.])
    p = evolve(torch.tensor(A, dtype=torch.complex128), torch.tensor(c), torch.tensor(t)).numpy()
    for b in range(2):
        for k in range(2):
            assert abs(p[k, b] - sl.expm(1j * c[b] * t[k] * A[b])[:, 0]).max() < 1e-6
    a = [torch.tensor(v, requires_grad=True) for v in (A, c, t)]
    f = lambda A, c, t: (evolve(A, c, t).abs() ** 2 * torch.arange(1., 29.).reshape(2, 2, 7)).sum()
    f(*a).backward()
    for q, e in ((1, 1e-6), (2, 1e-3)):
        d = np.zeros(2)
        d[0] = e
        x = [A, c, t]
        hi, lo = [[torch.tensor(v + s * d if n == q else v) for n, v in enumerate(x)] for s in (1, -1)]
        assert abs(float(f(*hi) - f(*lo)) / (2 * e) - float(a[q].grad[0])) < 1e-3 * abs(float(a[q].grad[0])) + 1e-4
    d = np.zeros_like(A)
    d[0, 2, 3] = 1e-6
    num = float(f(torch.tensor(A + d), a[1], a[2]) - f(torch.tensor(A - d), a[1], a[2])) / 2e-6
    assert abs(num - a[0].grad[0, 2, 3].real.item()) < 1e-4 * abs(num) + 1e-5


def test_c_kernel_equals_torch():
    from fitlarbed.model import _c, _Evolve, _EvolveCPU
    if _c() is None:
        return                                                               # no compiler
    rng = np.random.default_rng(3)
    A = torch.tensor(rng.normal(size=(3, 20, 20)) * .03 + 1j * rng.normal(size=(3, 20, 20)) * .03, dtype=torch.complex64)
    A = A + torch.diag_embed(torch.tensor(rng.uniform(-2, 2, (3, 20)))).to(A.dtype)
    A[1, 12:], A[1, :, 12:] = 0, 0
    w = torch.tensor(rng.uniform(size=(2, 3, 20)), dtype=torch.float32)
    out = []
    for f in (_Evolve, _EvolveCPU):
        x = [A.clone().requires_grad_(), torch.tensor([.08, .07, .075], requires_grad=True),
             torch.tensor([[100.] * 3, [300.] * 3], requires_grad=True)]
        y = f.apply(*x)
        ((y.abs() ** 2) * w).sum().backward()
        out.append([y.detach()] + [v.grad for v in x])
    out[0][1][1, 12:], out[0][1][1, :, 12:] = 0, 0                           # padded part: not computed in C
    for a, b in zip(*out):
        assert (a - b).abs().max() < 2e-4 * a.abs().max()


def test_weak_beams_approach_the_full_matrix():
    full = model(T, gmax=2.4, selection="excitation", s_strong=1.0, s_weak=0.0)
    I = full.simulate()
    assert abs(I.sum(1) - 1).max() < 1e-3
    look = {tuple(h): j for j, h in enumerate(full.hkl)}

    def err(**k):
        m = model(T, gmax=2.4, selection="coupling", **k)
        J = np.zeros_like(I)
        J[:, [look[tuple(h)] for h in m.hkl]] = m.simulate()
        near = abs(full.excitation()) < .02
        return abs(J - I)[near].sum() / I[near].sum()
    strong = err(c_strong=10, c_weak=0)
    for method in ("symmetric", "wang", "bethe"):
        assert err(c_strong=10, c_weak=100, method=method) < 0.65 * strong
    assert err(c_strong=40, c_weak=200) < 0.04


def test_kinematic_limit_of_weak_beams():
    m = model(T, thickness=2.0, gmax=2.0, selection="excitation", s_strong=1e-9, s_weak=1.0)   # only 000 is strong
    I, s = m.simulate(), m.excitation()
    u = frame().crystal.ug(m.hkl, 200e3)
    kin = (np.pi * 2.0 * abs(u) / m.K * np.sinc(s * 2.0)) ** 2
    far = abs(s) > .01                                                       # weak beams are far from the Ewald sphere
    assert abs(I - kin)[far].sum() < 0.05 * kin[far].sum()


def test_fit_recovers_structure_factors():
    rng = np.random.default_rng(2)
    t = rng.uniform(-25, 25, (120, 2))
    m = model(t, gmax=1.5, c_strong=20, c_weak=60)
    I = m.simulate()
    q = Intensities(m.hkl, t, I, np.full_like(I, 1e-4), np.ones(I.shape, bool), meta=dict(energy_eV=2e5))
    f = Fit(frame(), q, ModelOptions(gmax=1.5, selection="coupling", c_strong=20, c_weak=60, centro=True),
            FitOptions(start="structure", epochs=150, scale="global"), 235.0, "cpu")
    f.set_u(f.u_start * np.random.default_rng(0).uniform(.6, 1.4, len(f.u_start)))
    f.run()
    r = f.result()
    assert abs(r["thickness"] - 250) < 3 and r["shells"][0]["R"] < .03 and f.history[-1][1] < .03


def test_align_origin():
    h = cr.reflections(frame(), 1.4)[1:]
    ref = cr.mgo().ug(h, 2e5)
    v, cc = align_origin(ref * np.exp(2j * np.pi * h @ [.13, .31, 0]), ref, h, (0, 0, 1))
    assert cc > .999999 and abs(v - ref).max() < 1e-5
    assert compare(ref, ref, h, frame())[0][0]["R"] < 1e-5

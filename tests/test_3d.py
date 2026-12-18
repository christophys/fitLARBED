"""Three-dimensional lattice, rods, twins, beam convergence, kinematic weights, particle shape, NeXus files."""
import numpy as np
import pytest
import torch
from scipy.linalg import expm
from scipy.spatial.transform import Rotation as Ro

from fitlarbed import crystal as cr
from fitlarbed import lattice3d as l3
from fitlarbed import nexus, shape
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions, second_order
from fitlarbed.io import LarbedData
from fitlarbed.model import LarbedModel, ModelOptions
from fitlarbed.pipeline3d import Settings3D, fit_spots, locate, spot_table

E = 2e5
TW = (((-1, 0, 0), (0, -1, 0), (0, 0, 1)),)


def film_frame(tilt=6.0):
    X = cr.bi2se3()
    R = Ro.from_euler("zx", [20, tilt], degrees=True).as_matrix()
    return cr.Frame(X, (0, 0, 1), (1, 0, 0), matrix=R, surface=(0, 0, 1))


def disc(r, step):
    g = np.arange(-r, r + 1)
    t = np.array([(x, y) for x in g for y in g if x * x + y * y <= r * r], float)
    return t * step


class Fake:
    """Scan with Gaussian spots of a crystal in a general orientation (kinematic rocking curves)."""

    def __init__(self, X, R, tilts, M, scale, n=256, width=1.2e-3):
        F = cr.Frame(X, (0, 0, 1), (1, 0, 0), matrix=R)
        self.tilts, self.shape, self.scale, self.energy_eV, self.n = tilts, (n, n), scale, E, n
        tau = tilts @ M.T
        self.h = cr.reflections_3d(F, .62, tau, .003, E)
        g, K = F.g(self.h), 1 / cr.wavelength(E)
        self.s = (-(2 * K * cr.directions(tau) @ g.T) - (g ** 2).sum(1)) / (2 * K)
        self.U = np.abs(X.ug(self.h, E))
        self.off, self.w = g[:, :2] / scale, width

    def __len__(self):
        return len(self.tilts)

    def __getitem__(self, i):
        rng = np.random.default_rng(i)
        y, x = np.mgrid[:self.n, :self.n]
        f = np.full(self.shape, 20.0)
        I = 4e8 * self.U ** 2 * np.exp(-self.s[i] ** 2 / (2 * self.w ** 2)) * np.exp(-60 * self.w)
        I[0] = 3e5
        for (a, b), v in zip(self.off + self.n // 2, I):
            if v > 30 and 4 < a < self.n - 5 and 4 < b < self.n - 5:
                k, l = int(a), int(b)
                s = np.s_[max(k - 6, 0):k + 8, max(l - 6, 0):l + 8]
                f[s] += v / (2 * np.pi * 1.2 ** 2) * np.exp(-((y[s] - a) ** 2 + (x[s] - b) ** 2) / (2 * 1.2 ** 2))
        return rng.poisson(f).astype(np.float32)

    def blocks(self, size=10):
        for i in range(len(self)):
            yield np.array([i]), self[i][None]


def test_orientation_from_peaks_without_hints():
    rng = np.random.default_rng(3)
    sym = ["Nb"] * 6 + ["O"] * 10
    X = cr.Crystal(np.diag([14.0, 14.0, 4.1]), sym, rng.random((16, 3)), .005)
    R = Ro.from_euler("zxz", [33, 71, 12], degrees=True).as_matrix()
    M = l3.rotation2(90, -1)
    d = Fake(X, R, disc(11, 5.0), M, .0052)
    st = locate(d, X, Settings3D(gmax=.6))
    o = st.orientation
    assert o.indexed > .8 and o.chance < .1
    # same lattice: UB differs by a symmetry of the tetragonal cell (integer matrix) only
    T = np.linalg.inv(o.UB) @ (R @ X.rec)
    assert np.abs(T - np.round(T)).max() < .04 and abs(abs(np.linalg.det(np.round(T))) - 1) < 1e-6
    assert np.abs(np.linalg.svd(o.M)[1] - 1).max() < .04
    spot_table(st, X, d, Settings3D(gmax=.6, s_max=.003))
    assert len(st.hkl) > 40


def test_close_spots_are_separated():
    rng = np.random.default_rng(0)
    p = np.array([[30.2, 30.4], [30.2, 35.6], [35.1, 33.0], [50, 20.5]])
    I = np.array([5000, 800, 2500, 0.0])
    y, x = np.mgrid[:64, :64]
    f = 12 + sum(v / (2 * np.pi * 1.69) * np.exp(-((y - a) ** 2 + (x - b) ** 2) / 3.38) for (a, b), v in zip(p, I))
    r = fit_spots(rng.poisson(f).astype(float), p, 1.3)
    assert (np.abs(r["I"] - I) < 4 * r["sigma"] + .02 * I).all() and r["valid"].all()


def test_twins_equal_separate_domains():
    F, X, n = film_frame(), cr.bi2se3(), (28.636, 57.272)
    Rz = np.diag([-1.0, -1, 1])
    G = cr.Frame(X, (0, 0, 1), (1, 0, 0), matrix=np.asarray(F.matrix) @ Rz, surface=(0, 0, 1))
    t = disc(3, 20.0)
    o = dict(energy_eV=1.2e5, gmax=.8, s_strong=.03, s_weak=.07, laue=True, rods=True, thickness_nodes=n, centro=True,
             absorption="none")
    mk = lambda fr, **k: (lambda m: (m.x.data.copy_(torch.as_tensor(np.c_[(X.ug(m.uhkl, 1.2e5) / m.env).real,
                                                                        0 * m.env], dtype=torch.float32)), m)[1])(
        LarbedModel(fr, t, ModelOptions(**o, **k)))
    a, b, c = mk(F), mk(G), mk(F, twins=TW)
    A, B, C = a.simulate_nodes(), b.simulate_nodes(), c.simulate_nodes()
    for h in ((1, 0), (0, 1), (-1, 1), (1, 1), (2, -1)):
        i = np.flatnonzero((a.hkl[:, :2] == h).all(1))[0]
        j = np.flatnonzero((b.hkl[:, :2] == tuple(-np.array(h))).all(1))[0]
        k = np.flatnonzero((c.hkl[:, :2] == h).all(1))[0]
        assert np.allclose(C[:2, :, k], A[:, :, i], atol=1e-5) and np.allclose(C[2:, :, k], B[:, :, j], atol=1e-5)


def test_rods_are_coherent():
    """A film of whole quintuple layers: kinematic limit equals the sum over the layers, |sum_l U_l sinc|^2."""
    F, X = film_frame(), cr.bi2se3()
    t, T = disc(4, 15.0), 28.636 * 2 / 3
    m = LarbedModel(F, t, ModelOptions(energy_eV=1.2e5, gmax=.9, s_strong=.004, s_weak=.5, laue=True, rods=True,
                                       absorption="none"), thickness=T)
    f = 1e-2                                                     # weak scattering: kinematic
    m.x.data = torch.as_tensor(np.c_[(X.ug(m.uhkl, 1.2e5) / m.env).real, (X.ug(m.uhkl, 1.2e5) / m.env).imag] * f,
                               dtype=torch.float32)
    hk = (1, 0)
    j = np.flatnonzero((m.hkl[:, :2] == hk).all(1))
    s, K = m.excitation()[:, j], 1 / cr.wavelength(1.2e5)
    kn = cr.directions(t) @ F.normal
    a = (X.ug(m.hkl[j], 1.2e5)[None] * f * np.sinc(s * T / kn[:, None]) * np.exp(1j * np.pi * s * T / kn[:, None])
         * np.exp(2j * np.pi * (F.g(m.hkl[j]) @ F.normal) * T)).sum(1)
    ref = np.abs(np.pi * T / K / kn * a) ** 2
    I = m.simulate()[:, j[0]]
    assert np.abs(I - ref).max() < .08 * ref.max()


def test_convergence_is_the_average_over_the_cone():
    F = cr.Frame(cr.mgo(), (0, 0, 1), (2, 0, 0))
    t = np.array([[3.0, 1.0], [8.0, -5.0]])
    o = dict(gmax=1.6, s_strong=.02, s_weak=0.0, absorption="none")

    def mk(tt, **k):
        m = LarbedModel(F, tt, ModelOptions(**o, **k), thickness=800.0)
        u = cr.mgo().ug(m.uhkl, E) / m.env
        m.x.data = torch.as_tensor(np.c_[u.real, u.imag], dtype=torch.float32)
        return m
    al = .8
    rng = np.random.default_rng(0)
    r, a = al * np.sqrt(rng.random(1500)), 2 * np.pi * rng.random(1500)
    ref = mk((t[:, None] + np.stack([r * np.cos(a), r * np.sin(a)], -1)[None]).reshape(-1, 2)).simulate().reshape(
        2, 1500, -1).mean(1)
    I, I0 = mk(t, convergence=al).simulate(), mk(t).simulate()
    assert np.abs(I - ref).max() < .25 * np.abs(I0 - ref).max()


def test_fit_finds_convergence():
    F = cr.Frame(cr.mgo(), (0, 0, 1), (2, 0, 0))
    t = disc(9, 1.6)
    o = dict(gmax=1.0, s_strong=.02, s_weak=0.0, absorption="none", centro=True)
    m = LarbedModel(F, t, ModelOptions(**o, convergence=1.0), thickness=700.0)
    m.x.data = torch.as_tensor(np.c_[(cr.mgo().ug(m.uhkl, E) / m.env).real, 0 * m.env], dtype=torch.float32)
    I = m.simulate()
    q = Intensities(m.hkl, t, I, np.full_like(I, 1e-4), np.ones(I.shape, bool), meta=dict(energy_eV=E))
    f = Fit(F, q, ModelOptions(**o, convergence=.4), FitOptions(start="structure", epochs=60, refine_convergence=True,
            refine_offset=False, refine_thickness=False, lr=0.0, lr_geometry=.05), 700.0).run()
    assert abs(f.result()["convergence"] - 1.0) < .1


def test_second_order_coefficients():
    F = cr.Frame(cr.mgo(), (0, 0, 1), (2, 0, 0))
    m = LarbedModel(F, np.array([[4.0, 2.0]]), ModelOptions(gmax=1.0, s_strong=.05, s_weak=0.0), thickness=300.0)
    c = second_order(m, 300.0)[0]
    a = m.excitation()[0] * 2 * m.K
    T = 1j * np.pi * 300 / (m.K * cr.directions(m.tilts)[0, 2])
    j = np.flatnonzero(m.category()[0])
    for g in j[:6]:
        b = max(abs(expm(T * np.array([[0, 1, 0], [0, a[h], 1], [0, 0, a[g]]]))[0, 2]) for h in j)
        assert b == pytest.approx(c[g], rel=.01)


def test_particle_width_from_streaks():
    L, sc = 400.0, .0045
    h = 36
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    u = np.array([.8, .6])
    al, ac = yy * u[0] + xx * u[1], xx * u[0] - yy * u[1]
    core = np.exp(-(yy ** 2 + xx ** 2) / (2 * 2.2 ** 2)) / (2 * np.pi * 2.2 ** 2)
    q = np.maximum(np.abs(al), 1) * sc
    streak = sc / (2 * np.pi ** 2 * L * q ** 2) * np.exp(-ac ** 2 / (2 * 1.3 ** 2)) / np.sqrt(2 * np.pi * 1.3 ** 2)
    rng = np.random.default_rng(0)
    S = np.array([core + streak * (np.abs(al) > 3) + rng.normal(0, 1e-6, core.shape) for _ in range(40)])
    r = shape.streak_widths(S, yy, xx, sc, {"a": u, "none": [2 * u[0] + u[1], 2 * u[1] - u[0]]}, n_boot=8)
    assert abs(r.width["a"][0] / L - 1) < .15 and r.width["none"][0] > 5 * L
    assert shape.predicted_width([100, 300], [.5, .5]) == pytest.approx(150)


def test_nexus_round_trip(tmp_path):
    import h5py
    t = disc(2, 3.0)
    rng = np.random.default_rng(0)
    P = rng.random((len(t), 20, 24)).astype(np.float32)
    f = nexus.write_larbed(tmp_path / "a.nxs", P, t, .01, E, "test", dict(name="X"), True, tables=dict(
        peaks=(dict(I=np.arange(5.0)), {}, "table")))
    d = LarbedData(str(f))
    assert np.allclose(d.tilts, t) and np.allclose(d[3], P[3]) and d.scale == pytest.approx(.01) and d.energy_eV == E
    with h5py.File(f) as h:
        g = h
        while "default" in g.attrs:
            g = g[g.attrs["default"]]
        assert g.attrs["signal"] == "data" and np.allclose(g["data"][()], P.sum(0))


def _film_data(F, t, field, **par):
    """Intensities of a film whose quantities vary over the scan; par: functions of the tilts for the model's maps."""
    o = dict(energy_eV=1.2e5, gmax=.8, s_strong=.03, s_weak=0.0, laue=True, rods=True, centro=True, absorption="none",
             field_step=60.0, field_range=90.0)
    m = LarbedModel(F, t, ModelOptions(**o, field=field, bend=par.get("bend", ())), thickness=60.0)
    X = F.crystal
    m.x.data = torch.as_tensor(np.c_[(X.ug(m.uhkl, 1.2e5) / m.env).real, 0 * m.env], dtype=torch.float32)
    for k in ("field_tilt", "field_thick"):
        if k in par:
            getattr(m, k).data = torch.as_tensor(par[k](m.field_points), dtype=torch.float32)
    I = m.simulate()
    first = np.unique(m.rod, return_index=True)[1]
    q = Intensities(m.hkl[first], t, I[:, first], np.full((len(t), len(first)), 1e-5), np.ones((len(t), len(first)), bool),
                    meta=dict(energy_eV=1.2e5))
    return m, q, o


def test_fit_finds_maps_of_tilt_and_thickness():
    F, t = film_frame(), disc(8, 10.0)
    m, q, o = _film_data(F, t, ("tilt", "thickness"), field_tilt=lambda c: np.c_[8 * np.sin(c[:, 0] / 60), 0 * c[:, 0]],
                         field_thick=lambda c: .2 * np.sin(c[:, 1:] / 60))
    f = Fit(F, q, ModelOptions(**o, field=("tilt", "thickness")), FitOptions(
        start="structure", epochs=60, lr=0.0, lr_geometry=.05, refine_offset=False, field_smooth=.01), 60.0).run()
    a, b = m.local(), f.model.local()
    assert np.abs(a["tilt"]).max() > 5 and np.sqrt(np.mean((a["tilt"] - b["tilt"]) ** 2)) < 1.0
    assert np.std(a["thickness"]) > 3 and np.sqrt(np.mean((a["thickness"] - b["thickness"]) ** 2)) < 1.5
    flat = Fit(F, q, ModelOptions(**o), FitOptions(start="structure", epochs=40, lr=0.0, lr_geometry=.05), 60.0).run()
    assert f.history[-1][1] < .3 * flat.history[-1][1]


def test_bend_is_an_average_over_orientations():
    F, t = film_frame(), np.array([[5.0, 3.0], [-20.0, 11.0]])
    b = np.array([12.0, -4.0])
    _, q, o = _film_data(F, t, (), bend=tuple(b))
    x = np.linspace(-2.2, 2.2, 41)
    w = np.exp(-x ** 2 / 2)
    _, r, _ = _film_data(F, np.concatenate([t + a * b for a in x]), ())
    look = {tuple(h): i for i, h in enumerate(r.hkl)}
    for j, h in enumerate(q.hkl):
        if tuple(h) in look and np.linalg.norm(F.g(h)) < .5:
            ref = np.average(r.I[:, look[tuple(h)]].reshape(41, 2), axis=0, weights=w)
            assert np.allclose(q.I[:, j], ref, atol=.12 * q.I[:, 1:].max())


def test_film_geometry_from_rods():
    """A wrong scale of the recorded tilts (12 %) is found from the places of the maxima alone."""
    from fitlarbed.pipeline3d import refine_film
    F, t = film_frame(), disc(12, 8.0)
    _, q, _ = _film_data(F, t, ())
    S = np.array([[1.12, -.03], [.03, 1.10]])
    bad = Intensities(q.hkl, t @ np.linalg.inv(S).T, q.I, q.sigma, q.valid, meta=q.meta)
    r = refine_film(bad, F, 1.2e5, g_range=(.1, .8))
    assert np.sqrt(np.mean((r["tilts"] - t) ** 2)) < 2.5

"""Layer model, choice of the stacks, swarm and many starts, selection of the beams by intensity, views."""
import json
import os

import numpy as np
import pytest
import torch

from fitlarbed import crystal as cr
from fitlarbed import layers as ly
from fitlarbed.extract import Intensities
from fitlarbed.fit import Fit, FitOptions, make_fit
from fitlarbed.model import LarbedModel, ModelOptions, measured_strength
from fitlarbed.search import Board, Particle, Variants, run_many

E = 1.2e5


def frame():
    c = cr.bi2se3()
    a = np.radians(8.0)
    R = np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])
    f = cr.Frame(c, (0, 0, 1), (1, 0, 0))
    return cr.Frame(c, (0, 0, 1), (1, 0, 0), matrix=R @ f.axes, surface=(0, 0, 1))


def tilts(r=80, step=16.0):
    x = np.arange(-r, r + 1, step)
    t = np.stack(np.meshgrid(x, x), -1).reshape(-1, 2)
    return t[np.hypot(*t.T) <= r]


def options(**k):
    return ModelOptions(**{**dict(kind="layers", energy_eV=E, gmax=.8, gmax_u=1.2, centro=True, absorption="none", slices=5), **k})


def data(F, t, stacks, shares, **k):
    m = ly.LayerModel(F, t, options(**k), stacks)
    m.set_stacks(stacks, shares)
    m.x.data[:, 0] = torch.as_tensor(F.crystal.ug(m.uhkl, E).real / m.env, dtype=torch.float32)
    with torch.no_grad():
        I = m.intensities(np.arange(len(t))).numpy()
    return Intensities(m.hkl, t, I, np.full(I.shape, 1e-5), np.ones(I.shape, bool), meta=dict(energy_eV=E, rods=True))


def test_layer_geometry():
    L = ly.Layer(cr.bi2se3())
    assert L.n == 3 and abs(L.d - 28.636 / 3) < 1e-6 and L.hollow
    ops = ly.operations(cr.bi2se3())
    assert len(ops) == 12                                                      # -3m
    h = np.array([[1, 0, 1], [-1, 1, 1], [0, -1, 1], [0, 1, -1], [1, 0, -2]])
    i, c, rep = ly.equivalent(h, ops)
    assert len(set(i[:4])) == 1 and i[4] != i[0]
    assert len(ly.all_stacks(L, "faults", 4)) == 2 * (2 + 4 + 8)
    s = L.perfect(5, -1)
    assert ly.stack_parse(ly.stack_name(s)) == s
    with pytest.raises(ValueError, match="perpendicular"):
        ly.Layer(cr.ga2o3())


def test_perfect_stack_equals_the_beam_model():
    """Two independent calculations of the same film: Bloch equation in three dimensions, and layer by layer."""
    F, t = frame(), tilts(60, 30.0)
    L = ly.Layer(F.crystal)
    q = data(F, t, [L.perfect(5)], [1.0], gmax=1.2, gmax_u=2.4, slices=12)
    b = LarbedModel(F, t, ModelOptions(energy_eV=E, gmax=1.2, s_strong=.2, s_weak=0.0, laue=True, rods=True, centro=True,
                                       absorption="none", chunk=8), thickness=5 * L.d)
    u = F.crystal.ug(b.uhkl, E)
    b.x.data = torch.as_tensor(np.c_[u.real / b.env, 0 * b.env], dtype=torch.float32)
    I, first = b.simulate(), np.unique(b.rod, return_index=True)[1]
    from fitlarbed.model import same_spot
    j = same_spot(F, q.hkl, b.hkl[first], True)
    ok = (j > 0) & (np.linalg.norm(F.g(b.hkl[first]), axis=1) < .9)
    x, y = I[:, first[ok]], q.I[:, j[ok]]
    assert ok.sum() > 15 and np.corrcoef(x.ravel(), y.ravel())[0, 1] > .99 and abs(x - y).sum() < .12 * x.sum()


def test_stacking_is_found(tmp_path):
    F, t = frame(), tilts()
    true = [ly.stack_parse("+A+B+A+B+A"), ly.Layer(F.crystal).perfect(6, -1)]
    q = data(F, t, true, [.6, .4])
    o = FitOptions(epochs=2, start="structure", rel_error=.05, floor=2e-3, background=True)
    f = ly.LayerFit(F, q, options(max_layers=6), o, 55.0, film=str(tmp_path / "film.npz"))
    w = dict(zip(map(ly.stack_name, f.model.stacks), torch.softmax(f.model.log_w, 0).tolist()))
    assert abs(w["+A+B+A+B+A"] - .6) < .12 and abs(w["-A-C-B-A-C-B"] - .4) < .12, w
    f.run()
    assert f.history[-1][1] < .06
    f.save(str(tmp_path / "fit.npz"))
    g = ly.LayerFit(F, q, options(max_layers=6), o, 55.0, film=str(tmp_path / "film.npz"))
    assert g.model.stacks == f.notes or len(g.model.stacks) == len(f.model.stacks)        # taken from the file
    g.restore(str(tmp_path / "fit.npz"))
    assert g.epoch == 2 and np.allclose(g.model.u(), f.model.u())
    M = f.on_data()
    assert M.shape == q.I.shape and np.nanmax(abs(M - q.I)[:, 1:]) < .1 * q.I[:, 1:].max()
    r = f.result()
    assert len(r["hkl"]) == len(r["u"]) == len(r["reached"]) and r["cc"] > .95


def test_swarm_exchanges_and_keeps_the_known_structure_out(tmp_path):
    F, t = frame(), tilts(80, 20.0)
    q = data(F, t, [ly.Layer(F.crystal).perfect(5)], [1.0])
    o = FitOptions(epochs=8, rel_error=.05, floor=2e-3)
    film = str(tmp_path / "film.npz")
    make = lambda s, k: make_fit(F, q, options(stacking="perfect"), FitOptions(**{**o.__dict__, "start": s, "seed": k}), 48.0,
                                 film=film)
    R = run_many(make, [("a", "kinematic", 0, True), ("b", "kinematic", 1, True), ("known", "structure", 0, False)], 8, True,
                 block=2)
    assert [f.epoch for _, f in R] == [8, 8, 8] and R[0][0] == "known" and R[0][1].final <= R[1][1].final
    # between programs: through a folder
    A, B = Board(str(tmp_path / "s")), Board(str(tmp_path / "s"))
    f = make("kinematic", 3)
    A.put(0, 1.0, f.ref, 4)
    p = Particle(f, B, 1, every=2, c1=0, c2=1.0, w=0)
    V = Variants(f.model)
    far = lambda: np.abs(V.align(f.model.u(), f.ref) - f.ref).sum()
    d0 = far()
    f.epoch = 2
    p(f)
    assert p.moves == 1 and far() < d0
    assert set(A.all()) == {0, 1}


def test_variants():
    F = cr.Frame(cr.mgo(), (0, 0, 1), (2, 0, 0))
    mod = lambda **k: LarbedModel(F, [[0, 0], [5, 3]], ModelOptions(gmax=1.0, selection="coupling", **k))
    m = mod(centro=True)
    V, u = Variants(m), F.crystal.ug(m.uhkl, 2e5)
    I = lambda v: (setattr(m.x, "data", torch.as_tensor(np.c_[(v / m.env).real, (v / m.env).imag], dtype=torch.float32)),
                   m.simulate())[1]
    for s in V.origins:                                                        # other origin: exactly the same intensities
        assert np.allclose(V.align(s * u, u), u) and np.allclose(I(s * u), I(u), atol=2e-6)
    assert np.allclose(V.align(-u, u), u)
    m = mod(centro=False)
    v = Variants(m).align(np.conj(u * np.exp(2j * np.pi * (m.uhkl @ [.013, .021, 0]))), u)
    assert np.abs(v - u).max() < 2e-3 * np.abs(u).max()
    # layers: reversed signs and the inversion centre between the layers
    f = frame()
    L = ly.LayerModel(f, tilts(40, 40.0), options())
    V, u = Variants(L), f.crystal.ug(L.uhkl, E)
    near = V.near(u)
    assert len(near) == 4 and np.allclose(near[0], u) and all(np.allclose(V.align(x, u), u) for x in near)


def test_swarm_with_the_beam_model():
    from synthetic import frame as mgo
    from synthetic import model, scan, true_map
    t = true_map(scan(6, 2.0))
    m = model(t, gmax=.9)
    I = m.simulate()
    q = Intensities(m.hkl, t, I, .01 * I + 1e-5, np.ones(I.shape, bool), meta=dict(energy_eV=2e5))
    mo = ModelOptions(gmax=.9, selection="coupling", c_strong=10, c_weak=60, absorption="none", centro=True)
    R = run_many(lambda s, k: make_fit(mgo(), q, mo, FitOptions(epochs=6, start=s, seed=k), 250.0),
                 [(str(k), "kinematic", k, True) for k in range(3)], 6, True, block=2)
    assert len(R) == 3 and R[0][1].final == min(f.final for _, f in R)


def test_beams_are_chosen_by_intensity():
    from synthetic import frame as mgo
    from synthetic import model, scan, true_map
    t = true_map(scan(6, 2.0))
    m = model(t, gmax=1.2)
    I = m.simulate()
    ok = np.ones(I.shape, bool)
    q = Intensities(m.hkl, t, I.copy(), .01 * I + 1e-5, ok, meta=dict(energy_eV=2e5))
    q.valid[7, 3], q.I[7, 3] = False, I[:, 1:].max()                            # clipped: strong
    r = measured_strength(q)
    f = Fit(mgo(), q, ModelOptions(gmax=1.2, selection="data", i_strong=.1, i_weak=.01, absorption="none", centro=True),
            FitOptions(epochs=1), 250.0)
    cat = f.model.category()
    assert (f.model.hkl == q.hkl).all() and (cat[:, 0] == 2).all()
    c, r = cat[:, 1:], r[:, 1:]
    assert ((c == 2) == (r >= .1)).all() and ((c == 1) == ((r >= .01) & (r < .1))).all()
    with pytest.raises(ValueError, match="needs the intensities"):
        LarbedModel(mgo(), t, ModelOptions(gmax=1.2, selection="data"))


def test_views():
    from synthetic import frame as mgo
    from synthetic import scan, true_map

    from fitlarbed.views import beams_at, ewald_figure
    t = true_map(scan(6, 2.0))
    for sel in ("coupling", "excitation"):
        o = ModelOptions(gmax=1.4, selection=sel, c_strong=10, c_weak=60, s_strong=.004, s_weak=.02)
        m = LarbedModel(mgo(), t, o)
        b = beams_at(mgo(), o, t[5], depth=.3)                                  # the plot shows what the model does
        role = {tuple(h): r for h, r in zip(b["hkl"], b["role"])}
        assert all(role[tuple(h)] == c for h, c in zip(m.hkl, m.category()[5])) and sum(
            r > 0 for r in b["role"]) == (m.category()[5] > 0).sum()
        ewald_figure(mgo(), o, t, 5)
        ewald_figure(mgo(), o, t, None)
    F, t = frame(), tilts(80, 20.0)
    q = data(F, t, [ly.Layer(F.crystal).perfect(5)], [1.0])
    for k in (dict(kind="layers"), dict(selection="data"), dict(selection="excitation")):
        ewald_figure(F, ModelOptions(energy_eV=E, gmax=.8, s_strong=.03, s_weak=.08, laue=True, rods=True, **k), t, 3, q)


def test_layer_job_with_a_swarm(tmp_path):
    from fitlarbed import job as jb
    F, t = frame(), tilts(80, 20.0)
    q = data(F, t, [ly.Layer(F.crystal).perfect(5)], [1.0])
    q.meta["frame"] = F.to_dict()
    o = FitOptions(epochs=8, rel_error=.05, floor=2e-3)
    c = jb.make_config("layers", F.crystal, F.zone, F.gx, 48.0, options(max_layers=4, bend=(5.0, 0.0), field=("tilt",)), o,
                       [dict(start="kinematic", seed=0), dict(start="kinematic", seed=1), dict(start="structure", seed=0)],
                       intensities="intensities.npz", frame=F.to_dict(), search="swarm")
    d = jb.export(str(tmp_path / "job"), c, q)
    jb.main(["local", os.path.join(d, "config.json")])
    s = json.load(open(os.path.join(d, "report", "summary.json")))
    assert len(s["runs"]) == 3 and os.path.exists(os.path.join(d, "report", "stacks.csv"))
    assert sorted(os.listdir(os.path.join(d, "swarm"))) == ["p000.npz", "p001.npz"]       # not the known structure


def test_complex_values_and_absorption():
    """Complex U keep the potential real (the beam is conserved); absorption removes intensity; its size is found."""
    F, t = frame(), tilts(80, 20.0)
    s = [ly.Layer(F.crystal).perfect(6)]
    u0 = None
    for centro in (True, False):
        m = ly.LayerModel(F, t, options(centro=centro), s)
        u = F.crystal.ug(m.uhkl, E)
        m.x.data = torch.as_tensor(np.c_[(u / m.env).real, (u / m.env).imag], dtype=torch.float32)
        I = m.intensities(np.arange(len(t))).detach().numpy()
        assert np.allclose(I.sum(1), 1, atol=1e-4)
        assert u0 is None or np.allclose(I, u0, atol=1e-5)                       # the same crystal either way
        u0 = I
        if not centro:
            m.x.data += .2 * torch.randn_like(m.x)
            assert np.allclose(m.intensities(np.arange(len(t))).detach().sum(1).numpy(), 1, atol=1e-4)
    a = ly.LayerModel(F, t, options(absorption="proportional"), s)
    a.x.data[:, 0] = torch.as_tensor(F.crystal.ug(a.uhkl, E).real / a.env, dtype=torch.float32)
    a.kappa.data += .1
    with torch.no_grad():
        J = a.intensities(np.arange(len(t))).numpy()
    q = Intensities(a.hkl, t, J, np.full(J.shape, 1e-5), np.ones(J.shape, bool), meta=dict(energy_eV=E, rods=True))
    o = FitOptions(epochs=150, start="structure", rel_error=.02, floor=5e-4, lr_geometry=.02, lr=1e-9)
    f = ly.LayerFit(F, q, options(absorption="proportional"), o, 57.0, stacks=s)
    f.run()
    assert abs(float(f.model.kappa.detach()) - .1) < .02

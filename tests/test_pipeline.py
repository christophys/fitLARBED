import numpy as np
import pytest
from synthetic import frame, true_map, write

from fitlarbed import extract as ex
from fitlarbed.io import LarbedData
from fitlarbed.pipeline import ExtractSettings, run


def test_integration_subtracts_background():
    yy, xx = np.mgrid[:80, :80]
    spot = lambda y, x, a: a * np.exp(-((yy - y) ** 2 + (xx - x) ** 2) / 8) / (8 * np.pi)
    f = spot(30.3, 40.2, 5000) + spot(30, 58, 20000) + 10 + .2 * xx
    h = np.arange(-9, 10)
    p = np.exp(-(h[:, None] ** 2 + h[None] ** 2) / 8)
    r = ex.integrate(f, [[30.3, 40.2], [30, 58], [60, 20], [1, 1]], ex.ExtractOptions(r_in=5, r_gap=1, r_out=11), None, 4, p / p.sum())
    assert abs(r["I"][0] - 5000) < 40 and abs(r["I"][1] - 20000) < 200 and abs(r["I"][2]) < 5
    assert r["raw"][0] > 6000 and list(r["valid"]) == [True, True, True, False]


def test_streaks_of_small_crystals_are_not_background():
    yy, xx = np.mgrid[-40:41, -40:41]
    L = 12.0                                                                  # cube edge in units of 1 / pixel * 81
    f = 1e4 * np.sinc(yy * L / 81) ** 2 * np.sinc(xx * L / 81) ** 2
    o = dict(r_in=9, r_gap=1, r_out=18)
    a = ex.integrate(f, [[40, 40]], ex.ExtractOptions(**o, clip=99))
    b = ex.integrate(f, [[40, 40]], ex.ExtractOptions(**o, clip=99, streaks=[[0, 1], [1, 0]]))
    assert b["bg"][0] < .5 * a["bg"][0]


def test_raw_data_to_calibrated_intensities(tmp_path):
    files, t = write(tmp_path)
    d = LarbedData(files)
    assert len(d) == len(t) and np.allclose(d.tilts, t) and abs(d.scale - .02) < 1e-6
    r, st = run(d, frame(), ExtractSettings(gmax=1.4, r_in=5, ring_width=5))
    assert abs(r.meta["lag"] - 1) < .45                  # coarse scan: 1.6 mrad steps
    seen = ex.lag_tilts(t, 1.0)
    want = true_map(seen)
    if r.meta["tilt_map"]["flip"]:
        want = want * [1, -1]
    # the 4-fold symmetry of MgO leaves the choice of axes open
    best = min(np.sqrt(((r.tilts - want @ np.array(R)) ** 2).sum(1).mean()) for R in (
        np.eye(2), [[0, 1], [-1, 0]], [[-1, 0], [0, -1]], [[0, -1], [1, 0]], [[1, 0], [0, -1]], [[-1, 0], [0, 1]],
        [[0, 1], [1, 0]], [[0, -1], [-1, 0]]))
    assert best < 1.0, best                                                # mrad; scan step 1.6 mrad
    r.save(tmp_path / "i.npz")
    assert np.allclose(ex.Intensities.load(tmp_path / "i.npz").tilts, r.tilts)


def test_missing_tilts_and_duplicates(tmp_path):
    files, _ = write(tmp_path)
    with pytest.raises(ValueError):
        LarbedData([files[0], files[0]])

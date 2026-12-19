"""Windows refuses to replace a file that is open: nothing may stay open after it was read."""
import os
import sys

import numpy as np
import pytest

from fitlarbed import files


def is_open(path):
    d, p = "/proc/self/fd", os.path.realpath(path)
    return any(os.path.realpath(os.path.join(d, f)) == p for f in os.listdir(d))


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="needs /proc")
def test_results_are_closed_after_reading(tmp_path):
    from synthetic import frame, model
    from fitlarbed.extract import Intensities
    from fitlarbed.fit import Fit, FitOptions
    from fitlarbed.job import collect
    from fitlarbed.model import ModelOptions
    t = np.random.default_rng(0).uniform(-10, 10, (4, 2))
    m = model(t, gmax=.6)
    I, fr = m.simulate(), frame()
    q = Intensities(m.hkl, t, I, .01 * I + 1e-5, np.ones(I.shape, bool), meta=dict(energy_eV=2e5))
    p = tmp_path / "run" / "fit.npz"
    p.parent.mkdir()
    q.save(str(tmp_path / "i.npz"))
    q = Intensities.load(str(tmp_path / "i.npz"))
    f = Fit(fr, q, ModelOptions(gmax=.6), FitOptions(epochs=1), 200.0).run()
    f.save(str(p))
    r = collect([str(p.parent)])
    f.restore(str(p))
    assert r[0]["z"]["history"].shape[0] == 1
    assert not is_open(p) and not is_open(tmp_path / "i.npz")
    f.save(str(p))


def test_replace_waits_for_other_programs(tmp_path, monkeypatch):
    a, b, n, real = tmp_path / "a", tmp_path / "b", [], os.replace

    def busy(x, y):
        n.append(1)
        if len(n) < 4:
            raise PermissionError(13, "Access is denied")
        real(x, y)
    a.write_text("new"), b.write_text("old")
    monkeypatch.setattr(os, "replace", busy)
    files.replace(a, b)
    assert b.read_text() == "new"
    a.write_text("x")
    monkeypatch.setattr(os, "replace", lambda x, y: (_ for _ in ()).throw(PermissionError(13, "denied")))
    with pytest.raises(PermissionError, match="in use by another program"):
        files.replace(a, b, seconds=.1)

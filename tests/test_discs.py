import numpy as np
from synthetic import frame

from fitlarbed import discs as ds


def _scan(step=1.0, r=12.0):
    x = np.arange(-r, r + step / 2, step)
    t = np.array([(a, b) for a in x for b in x if a * a + b * b <= r * r])
    return t + np.random.default_rng(0).normal(0, .05, t.shape)


def test_interpolation_is_finer_and_smooth():
    t = _scan()
    f = lambda p: np.exp(-((p[..., 0] - 2) ** 2 + (p[..., 1] + 1) ** 2) / 30)  # noqa: E731
    ip = ds.Interpolator(t)
    x, y, m = ip(f(t), 100)
    X, Y = np.meshgrid(x, y)
    inside = np.isfinite(m)
    assert m.shape == (100, 100) and inside.mean() > .6 and np.isnan(m[0, 0])          # corner outside the scan
    assert np.abs(m - f(np.dstack([X, Y])))[inside].max() < 5e-3


def test_gaps_stay_empty():
    t = _scan()
    v = np.ones(len(t))
    v[np.linalg.norm(t - [6, 0], axis=1) < 3] = np.nan                                  # not measured there
    x, y, m = ds.Interpolator(t)(v, 80)
    i, j = np.argmin(abs(y)), np.argmin(abs(x - 6))
    assert np.isnan(m[i, j]) and np.nanmax(abs(m - 1)) < 1e-6


def test_whole_pattern_has_both_scales():
    t, F = _scan(), frame()
    hkl = np.array([[0, 0, 0], [2, 0, 0], [-2, 0, 0], [0, 2, 0], [0, -2, 0], [2, 2, 0]])
    g = F.g(hkl)[:, :2]
    I = np.exp(-((t @ g.T) + 0.5 * np.linalg.norm(g, axis=1) * 25.08) ** 2 / 4)          # a line normal to every g
    for scale in ("linear", "log"):
        f = ds.pattern_figure(I, t, hkl, F, 2e5, gmax=1.0, scale=scale)
        text = " ".join(x.get_text() for x in f.axes[0].texts)
        assert "mrad of beam tilt" in text and "λ|g| =" in text
    assert len(ds.figure_bytes(f, "png", 100)) > 1e4 and ds.figure_bytes(f, "pdf")[:4] == b"%PDF"

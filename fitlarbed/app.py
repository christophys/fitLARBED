# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Dashboard (ipywidgets): raw LARBED patterns -> background-subtracted intensities -> structure factors, here or on
a GPU cluster.  Runs in Jupyter / Voila, as a Solara app (webapp/solara_app.py) and inside NOMAD (fitlarbed_nomad)."""
from __future__ import annotations

import html
import io
import json
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import warnings

import ipywidgets as W
import numpy as np

from . import __version__
from . import crystal as cr
from . import extract as ex
from . import job as jb
from . import pipeline as pl
from .files import load_npz
from .io import LarbedData, tilt_step
from .nomad import NOMAD_URLS, NomadClient, NomadError, RemoteFile
from .tiltmap import TiltMap

S = {"description_width": "150px"}
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#9c9c9c"


def _lay(w="340px"):
    return W.Layout(width=w)


def _num(v, d, **k):
    return W.FloatText(value=v, description=d, style=S, layout=_lay(), **k)


def _int(v, d):
    return W.IntText(value=v, description=d, style=S, layout=_lay())


def _text(v, d, **k):
    return W.Text(value=v, description=d, style=S, layout=_lay(k.pop("width", "340px")), **k)


def _floats(text, n=None):
    v = tuple(float(x) for x in re.split(r"[\s,;]+", text.strip().strip("[]()")) if x)
    if n and len(v) != n:
        raise ValueError(f"enter {n} numbers instead of '{text}'")
    return v


def _hkl(text):
    return tuple(int(x) for x in _floats(text, 3))


def _vectors(text, n):
    return tuple(_floats(t, n) for t in text.split(";") if t.strip())


STORED = "as stored with the intensities"


class Subset:
    """Every step-th pattern of a data set (quick preview)."""

    def __init__(self, data, step):
        self.d, self.i = data, np.arange(0, len(data), step)
        self.tilts = None if data.tilts is None else data.tilts[self.i]
        self.shape, self.scale, self.energy_eV = data.shape, data.scale, data.energy_eV

    def __len__(self):
        return len(self.i)

    def __getitem__(self, k):
        return self.d[int(self.i[k])]

    def blocks(self, size=1):
        for k in range(len(self)):
            yield np.array([k]), self[k][None]


class Task:
    """One computation at a time in a thread, with progress bar and stop button."""

    def __init__(self, name="", hidden=False):
        self.bar = W.FloatProgress(min=0, max=1, layout=_lay("380px"))
        self.msg, self.btn = W.HTML(), W.Button(description="stop", icon="stop", disabled=True, layout=_lay("90px"))
        self.btn.on_click(lambda _: setattr(self, "flag", True))
        self.flag, self.thread = False, None
        self.box = W.HBox([W.HTML(f"<b>{name}</b>", layout=_lay("150px")), self.bar, self.btn, self.msg])
        self.box.layout.display = "none" if hidden else ""

    @property
    def busy(self):
        return self.thread is not None and self.thread.is_alive()

    def stop(self):
        return self.flag

    def progress(self, f, text=""):
        if self.flag:
            raise InterruptedError
        self.bar.value = float(np.clip(f, 0, 1))
        self.msg.value = f"<small>{html.escape(text)} ({time.time() - self.t0:.0f} s)</small>"

    def run(self, fn, fail=None, block=False):
        self.box.layout.display = ""
        if self.busy:
            self.msg.value = "<span style='color:#b00020'>still running: wait, or press stop</span>"
            return
        self.flag, self.t0, self.bar.value, self.btn.disabled = False, time.time(), 0, False

        def target():
            try:
                fn()
                self.msg.value, self.bar.value = f"<small>done ({time.time() - self.t0:.0f} s)</small>", 1
            except InterruptedError:
                self.msg.value = "stopped"
            except Exception as e:  # noqa: BLE001
                t = html.escape(str(e) or type(e).__name__)
                self.msg.value = f"<span style='color:#b00020'>{t}</span>"
                if fail:
                    fail(e)
                if not isinstance(e, (ValueError, NomadError, OSError)) and type(e).__name__ not in (
                        "SubmitError", "UnknownHost", "TransferError"):
                    traceback.print_exc()
            finally:
                self.btn.disabled = True
        if block:
            target()
        else:
            self.thread = threading.Thread(target=target, daemon=True)
            self.thread.start()


def figure3d(st, q, frame, n=15000):
    """Point cloud of the peaks (3D mode) or the rods (film)."""
    from matplotlib.figure import Figure
    f = Figure(figsize=(14, 4.6), layout="constrained")
    K = 1 / cr.wavelength(q.meta["energy_eV"])
    if st.cloud is None:                                       # film: intensity along the strongest rods
        ax = f.subplots(1, 4)
        n_ = frame.normal
        g0 = frame.g(q.hkl)
        g0 = g0 - (g0 @ n_)[:, None] * n_
        k = K * cr.directions(q.tilts)
        top = np.where(q.valid, q.I, 0).max(0) * (np.hypot(*g0.T[:2]) > .1)
        done = []
        for j in np.argsort(-top):
            r = round(float(np.linalg.norm(g0[j])), 2)
            if any(abs(r - d) < .03 for d in done):
                continue
            a = ax[len(done)]
            done.append(r)
            for i in np.flatnonzero(np.abs(np.linalg.norm(g0, axis=1) - r) < .02)[:6]:
                p, b = k @ n_, 2 * k @ g0[i] + g0[i] @ g0[i]
                v = q.valid[:, i]
                a.plot((-p + np.sqrt(p * p - b))[v], q.I[v, i], ".", ms=2, label=" ".join(map(str, q.hkl[i])))
            a.set(xlabel="place on the rod (1/Å)", title=f"rods at {r:.2f} 1/Å")
            a.legend(fontsize=7, markerscale=4, frameon=False)
            if len(done) == 4:
                break
        ax[0].set_ylabel("intensity (counts)")
        return f
    ax = f.subplots(1, 3)
    X, I = st.cloud[:n, :3], st.cloud[:n, 3]
    R = frame.axes                                               # into the crystal: coordinates along a*, b*, c*
    h = (X @ R) @ np.linalg.inv(frame.crystal.rec).T
    o = [(0, 1), (0, 2), (1, 2)]
    s = np.clip(2 * np.sqrt(I / np.median(I)), .3, 8)
    for a, (i, j) in zip(ax, o):
        a.scatter(h[:, i], h[:, j], s=s, color=BLUE, lw=0, alpha=.5)
        a.set(xlabel="hkl"[i], ylabel="hkl"[j])
        for d, lim in ((a.xaxis, a.get_xlim()), (a.yaxis, a.get_ylim())):
            if lim[1] - lim[0] < 14:
                d.set_ticks(range(int(np.ceil(lim[0])), int(lim[1]) + 1))
        a.grid(color="#dddddd", lw=.5)
    ax[1].set_title("peaks of all patterns in three dimensions, in units of the reciprocal cell", fontsize=11)
    return f


def local_figure(tilts, r):
    """Maps of the local crystal tilt, thickness, twin share and bending over the beam tilt (result of a fit)."""
    from matplotlib.figure import Figure
    d = r["local_tilt"] - np.median(r["local_tilt"], 0)
    P = []
    if np.ptp(d) > 1e-6:
        m = max(2.0, float(np.percentile(np.abs(d), 98)))
        P += [(d[:, 0], "crystal tilt x (mrad)", "RdBu", (-m, m)), (d[:, 1], "crystal tilt y (mrad)", "RdBu", (-m, m))]
    if np.ptp(r["local_thickness"]) > 1e-6:
        P.append((r["local_thickness"], "mean thickness (Å)", "viridis", None))
    if r["local_twins"].shape[1] > 1 and np.ptp(r["local_twins"]) > 1e-6:
        P.append((r["local_twins"][:, 0], "share of the main twin", "PuOr", (0, 1)))
    b = np.hypot(*r["local_bend"].T)
    if b.max() > 1e-6:
        P.append((b, "bending (mrad rms)", "magma", (0, float(b.max()))))
    if not P:
        return None
    f = Figure(figsize=(14, 14 / len(P) * .85 + .3), layout="constrained")
    for i, (a, (v, n, c, l)) in enumerate(zip(np.atleast_1d(f.subplots(1, len(P))), P)):
        im = a.scatter(*tilts.T, c=v, s=max(4, 90000 / len(tilts) / len(P) ** 1.6), marker="s", lw=0, cmap=c,
                       vmin=l[0] if l else None, vmax=l[1] if l else None)
        if "bending" in n:
            k = slice(None, None, max(1, len(tilts) // 60))
            a.quiver(*tilts[k].T, *r["local_bend"][k].T, color="#59d0ff", headaxislength=0, headlength=0, headwidth=1,
                     pivot="mid")
        f.colorbar(im, ax=a, shrink=.8)
        a.set_title(n, fontsize=10)
        a.set(xlabel="beam tilt x (mrad)", ylabel="beam tilt y (mrad)" if i == 0 else None, aspect="equal")
    return f


def shape_figure(r, directions, scale, fit=None):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle
    f = Figure(figsize=(14, 4.6), layout="constrained")
    a = f.subplots(1, 3)
    P = r.profile
    h = P.shape[0] // 2
    yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    b = np.nanmedian(P[np.hypot(yy, xx) > .9 * h])
    a[0].imshow(np.log10(np.clip((P - b) / np.nanmax(P), 10 ** -4.3, None)), cmap="magma", extent=(-h, h, h, -h))
    for c in r.q_range:
        a[0].add_patch(Circle((0, 0), c / scale, fill=False, color="w", lw=.7, ls=":"))
    for k, u in directions.items():
        if "control" in k:
            continue
        u = np.asarray(u) / np.hypot(*u)
        for s in (1, -1):
            a[0].plot([s * .8 * h * u[1], s * h * u[1]], [s * .8 * h * u[0], s * h * u[0]], color="#7fd3ff", lw=1.5)
    a[0].set(title="mean spot (log); blue: face normals", xlabel="pixels", xlim=(-h, h), ylim=(h, -h))
    y = r.azimuth / np.nanmedian(r.azimuth)
    a[1].plot(r.angles, y, color=BLUE, lw=1.5)
    for k, u in directions.items():
        if "control" not in k:
            for s in (0, 180):
                a[1].axvline((np.degrees(np.arctan2(u[0], u[1])) + s) % 360, color=ORANGE, lw=1, ls="--")
    lo, hi = np.nanpercentile(y, [2, 93])
    a[1].set(xlabel="angle in the pattern (deg)", ylabel="q² × intensity (median = 1)", ylim=(lo - .1 * (hi - lo),
             hi + 1.2 * (hi - lo)), title="ring between the dotted circles", xticks=range(0, 361, 60))
    n = [k for k in r.width if "control" not in k]
    for i, k in enumerate(n):
        w, l, u = (min(v / 10, 1e4) for v in r.width[k])
        a[2].errorbar([w], [i], xerr=[[w - l], [max(u - w, 0)]], fmt="o", color=BLUE, ms=9, capsize=4)
    a[2].set_yticks(range(len(n)), [f"width along {k}" for k in n])
    if fit is not None:
        from .shape import predicted_width
        a[2].axvline(predicted_width(*fit) / 10, color=ORANGE, lw=2, label="cubes with the fitted thicknesses")
        a[2].legend(frameon=False, loc="lower right")
    a[2].set(xlabel="nm", ylim=(-.7, len(n) + .2), title="mean particle width from the streaks")
    a[2].set_xlim(0, max(200, 1.1 * min(400, max([r.width[k][2] / 10 for k in n if np.isfinite(r.width[k][2])] or [1]))))
    for x in a[1:]:
        x.spines[["top", "right"]].set_visible(False)
    return f


def direct_beam(m):
    """(row, column) of the brightest spot of one pattern (centre of mass around the smoothed maximum)."""
    from scipy.ndimage import gaussian_filter
    p = np.unravel_index(gaussian_filter(np.asarray(m, float), 3).argmax(), m.shape)
    y, x = [np.arange(max(0, q - 8), min(n, q + 9)) for q, n in zip(p, m.shape)]
    w = np.clip(m[np.ix_(y, x)] - np.median(m), 0, None)
    return (float((w.sum(1) * y).sum() / w.sum()), float((w.sum(0) * x).sum() / w.sum())) if w.sum() > 0 else p


def stack_figure(r, most=14):
    """The stacks of a layer fit, drawn as columns of layers, with their shares of the area."""
    from matplotlib.figure import Figure
    col = dict(zip("ABCDEFGH", ("#257de0", "#f47230", "#2e9e6b", "#8a63d2", "#c9a100", "#d1477a", "#5b6770", "#1b1b1b")))
    o = np.argsort(-r["stack_shares"])[:most]
    S, w = [str(r["stacks"][i]) for i in o], r["stack_shares"][o]
    f = Figure(figsize=(14, 4.4), layout="constrained")
    a, b = f.subplots(2, 1, height_ratios=[2.6, 1], sharex=True)
    top = max(len(s) // 2 for s in S)
    for i, s in enumerate(S):
        for j in range(len(s) // 2):
            t, p = s[2 * j], s[2 * j + 1]
            a.bar(i, .9, .62, bottom=j, color=col[p], alpha=1 if t == "+" else .55, hatch=None if t == "+" else "///",
                  edgecolor="w", lw=0)
            a.text(i, j + .45, p, ha="center", va="center", color="w" if t == "+" else "k", fontsize=9, weight="bold")
    a.set(ylabel="layer (beam enters at 1)", ylim=(top, 0), yticks=np.arange(top) + .45)
    a.set_yticklabels(range(1, top + 1))
    a.set_title("Stacking found in the film: letters = lateral position; hatched = twin (rotated by 180°)", fontsize=11)
    b.bar(range(len(S)), 100 * w, .62, color="#8a949e")
    b.set(ylabel="area (%)", xticks=[], xlabel=f"the {len(S)} stacks with the largest shares ({100 * w.sum():.0f} % of the area)")
    for x in (a, b):
        x.spines[["top", "right"]].set_visible(False)
    return f


MANUAL_URL = "https://github.com/christophys/fitLARBED/raw/main/docs/fitLARBED_User_Manual.pdf"



class PatternPanel:
    """The whole LARBED pattern (every disc at its g) as a figure to look at and to download in high resolution."""

    def __init__(self, show, source, choices, work_dir):
        self._showfig, self.source, self.work_dir = show, source, work_dir
        self.which = W.Dropdown(options=choices, value=choices[0][1], description="intensities", style=S, layout=_lay())
        self.scale = W.Dropdown(options=[("linear", "linear"), ("logarithmic", "log")], value="log",
                                description="scale", style=S, layout=_lay())
        self.vmin = _text("", "min", placeholder="automatic")
        self.vmax = _text("", "max", placeholder="automatic")
        self.gmax = _num(1.0, "discs up to |g| (1/Å)")
        self.n = W.BoundedIntText(value=160, min=40, max=600, description="grid points per disc", style=S,
                                  layout=_lay())
        self.img, self.links, self.msg = W.Image(format="png", layout=W.Layout(width="70%", display="none")), W.HTML(), \
            W.HTML()
        go = W.Button(description="draw the whole pattern", icon="th", button_style="primary",
                      layout=W.Layout(width="230px"))
        go.on_click(lambda _b: self.draw())
        self.box = W.VBox([
            W.HTML("<b>Whole pattern</b> <small>every disc at the place of its reflection g, on a grid finer than the tilts "
                   "(smooth); the tilts are those of the crystal frame (refined by the fit, if there is one), so Bragg lines "
                   "run normal to g. The discs are magnified: the figure states the disc diameter in mrad of beam tilt and "
                   "the distance λ|g| of two spots. min, max: intensity range, empty = automatic. Simulated: one intensity scale "
                   "for all patterns; a reflection is computed only at the tilts where the beam selection takes it in, "
                   "elsewhere it is 0.</small>"),
            W.HBox([W.VBox([self.which, self.scale, self.gmax]), W.VBox([self.vmin, self.vmax, self.n]), go]),
            self.msg, self.links, self.img])

    def draw(self):
        import base64
        from .discs import Interpolator, figure_bytes, pattern_figure
        try:
            self.msg.value = "<small>drawing …</small>"
            I, tilts, hkl, frame, e, label = self.source(self.which.value)
            num = lambda w: float(w.value) if w.value.strip() else None  # noqa: E731
            weights = self.which.value == "weights"
            f = pattern_figure(I, tilts, hkl, frame, e, self.gmax.value, "linear" if weights else self.scale.value,
                               0.0 if weights else num(self.vmin), 1.0 if weights else num(self.vmax),
                               self.n.value, title=label, interp=Interpolator(tilts),
                               **(dict(cmap="viridis", label="weight (relative)") if weights else {}))
            self._showfig(self.img, f)
            name = f"larbed_pattern_{self.which.value}_{self.scale.value}"
            links = []
            for fmt, mime, dpi in (("png", "image/png", 300), ("pdf", "application/pdf", 300)):
                b = figure_bytes(f, fmt, dpi)
                with open(os.path.join(self.work_dir, f"{name}.{fmt}"), "wb") as h:
                    h.write(b)
                links.append(f"<a download='{name}.{fmt}' href='data:{mime};base64,{base64.b64encode(b).decode()}' "
                             f"target='_blank'>{fmt.upper()} ({len(b) / 1e6:.1f} MB)</a>")
            self.links.value = ("<b>download:</b> " + " &nbsp; ".join(links) +
                                f" <small>(PNG with 300 dpi; also saved in {html.escape(self.work_dir)})</small>")
            self.msg.value = ""
        except Exception as ex:  # noqa: BLE001
            self.msg.value = f"<span style='color:#b00020'>{html.escape(str(ex))}</span>"


class PotentialView:
    """The fitted potential in 3D (when the reflections reach beyond the zero-order Laue zone): iso-surface and
    projection, both seen along a direction turned from the zone axis by tilt x and tilt y."""

    def __init__(self, show, image):
        self._showfig, self.img = show, image
        sl = lambda d, lo, hi, step, v=0.0: W.FloatSlider(value=v, min=lo, max=hi, step=step, description=d,  # noqa: E731
                                                          continuous_update=False, readout_format=".1f", style=S,
                                                          layout=_lay("380px"))
        self.tx, self.ty = sl("tilt x (°)", -60, 60, .1), sl("tilt y (°)", -60, 60, .1)
        self.level = W.FloatSlider(value=.5, min=.05, max=.95, step=.05, description="iso-surface level",
                                   continuous_update=False, readout_format=".2f", style=S, layout=_lay("380px"))
        self.cells = W.Dropdown(options=[("1", 1), ("2 × 2 × 2", 2)], value=1, description="unit cells", style=S,
                                layout=_lay("220px"))
        self.slab = _num(30.0, "slab of the projection (Å)")
        self.which = W.Dropdown(options=[("the fit", "fit"), ("structure model, same reflections", "model")], value="fit",
                                description="show", style=S, layout=_lay("380px"))
        self.msg = W.HTML()
        zero = W.Button(description="zone axis", icon="crosshairs", layout=W.Layout(width="120px"))
        zero.on_click(lambda _b: self._zero())
        for w in (self.tx, self.ty, self.level, self.cells, self.slab):
            w.observe(lambda _c: self.draw(), "value")
        self.which.observe(lambda _c: self._volume() or self.draw(), "value")
        self.box = W.VBox([
            W.HTML("<b>Potential in 3D</b> <small>(the reflections reach beyond the zero-order Laue zone)</small>"),
            W.HBox([W.VBox([W.HBox([self.tx, *self._arrows(self.tx)]), W.HBox([self.ty, *self._arrows(self.ty)])]),
                    W.VBox([self.level, W.HBox([self.cells, zero])]), W.VBox([self.slab, self.which])]),
            W.HTML("<small>Left: iso-surface of the potential from the structure factors, seen along the turned "
                   "direction. Right: the potential projected along the same direction (Fourier slice theorem): every "
                   "U<sub>g</sub> counts with sinc(g·n × slab), so only reflections nearly perpendicular to the direction "
                   "contribute. A thick slab shows the projection of a thick crystal: sharp only near zone axes; use the "
                   "small arrows (0.1°) to find them. Reflections that were not determined are missing in both views; "
                   "<i>structure model, same reflections</i> shows which features come from that alone.</small>"),
            self.msg, self.img])
        self.box.layout.display = "none"
        self.data, self.V, self._busy = None, None, False

    @staticmethod
    def _arrows(slider):
        out = []
        for d, icon in ((-.1, "caret-left"), (.1, "caret-right")):
            b = W.Button(icon=icon, tooltip=f"{d:+.1f}°", layout=W.Layout(width="34px"))
            b.on_click(lambda _b, d=d: setattr(slider, "value", float(np.clip(round(slider.value + d, 1), slider.min,
                                                                                  slider.max))))
            out.append(b)
        return out

    def _zero(self):
        self._busy = True
        self.tx.value = self.ty.value = 0.0
        self._busy = False
        self.draw()

    def set(self, u, hkl, frame, energy_eV, u_model=None):
        """Shows the viewer if hkl reach beyond the zero-order Laue zone, else hides it."""
        from .potential import is_3d
        if not is_3d(hkl, frame):
            self.box.layout.display = "none"
            self.data = None
            return False
        hkl = np.asarray(hkl)
        self.models = dict(fit=np.asarray(u), model=frame.crystal.ug(hkl, energy_eV) if u_model is None else
                           np.asarray(u_model))
        self.data = [self.models[self.which.value], hkl, frame, energy_eV]
        self._volume()
        self.box.layout.display = ""
        self.draw()
        return True

    def _volume(self):
        from .potential import volume
        if self.data is not None:
            self.data[0] = self.models[self.which.value]
            self.V = volume(self.data[0], self.data[1], self.data[2].crystal, self.data[3])

    def draw(self):
        if self.data is None or self._busy:
            return
        from .potential import figure3d
        u, hkl, frame, e = self.data
        try:
            self._showfig(self.img, figure3d(u, hkl, frame, e, self.tx.value, self.ty.value, max(self.slab.value, 0.0),
                                             self.level.value, self.cells.value, V=self.V))
            self.msg.value = ""
        except Exception as ex:  # noqa: BLE001
            self.msg.value = f"<span style='color:#b00020'>{html.escape(str(ex))}</span>"


class App:
    def __init__(self, data_dir=None, work_dir=None, server_mode=False, secure=True, allowed_hosts=None,
                 trusted_hosts=None, cookies=None):
        from emingest.browserstore import BrowserStore
        self.store = BrowserStore(cookies)  # settings remembered in the browser (never tokens or passwords)
        self.data_dir = os.path.abspath(data_dir or os.getcwd())
        self.work_dir = os.path.abspath(work_dir or "fitlarbed_results")
        os.makedirs(self.work_dir, exist_ok=True)
        self.server_mode, self.secure = server_mode, secure
        self.allowed_hosts = allowed_hosts or []
        self.trusted = dict(trusted_hosts or {})
        # three things can run at the same time: work on the data here, storing and running cluster jobs, showing results
        self.task, self.task_hpc, self.task_res = Task("computation here"), Task("NOMAD, cluster", True), Task("results", True)
        self.data = self.state = self.inten = self.fit = self.cfg = self.staged = self.cluster = None
        self.sources = []                              # [(upload id or "", path)] of the open data set
        self.stored_crystal = None                     # crystal that came with loaded intensities
        self.logbox = W.Textarea(layout=W.Layout(width="98%", height="120px"), disabled=True)
        tabs = [("1 Data", self._tab_data()), ("2 Intensities", self._tab_extract()), ("3 Model and fit",
                self._tab_fit()), ("4 GPU cluster", self._tab_hpc()), ("5 Results", self._tab_results())]
        self.tabs = W.Tab(children=[t for _, t in tabs])
        for i, (n, _) in enumerate(tabs):
            self.tabs.set_title(i, n)
        self.ui = W.VBox([W.HTML(f"<h3 style='margin:4px 0'>fitLARBED {__version__}</h3><small>Structure factors from "
                                 "rocking-beam electron diffraction · <a href='" + MANUAL_URL + "' target='_blank' "
                                 "rel='noopener'>User manual (PDF)</a></small>"), self._presets_box(), self.tabs, self.task.box, self.task_hpc.box, self.task_res.box, self.logbox])
        self.tabs.observe(lambda c: c["new"] == 3 and self._owner_defaults(), "selected_index")

    # ------------------------------------------------------------------ helpers
    def log(self, text):
        self.logbox.value = (time.strftime("%H:%M:%S ") + str(text) + "\n" + self.logbox.value)[:20000]

    # ------------------------------------------------------------------ parameter sets (all settings)
    PRESET_PREFIXES = ("m_", "w_", "h_", "e_", "d_")

    def _param_widgets(self):
        """The settings of all tabs: widgets with a simple value, never tokens, passwords, addresses or projects."""
        from . import presets
        skip = (W.HTML, W.Label, W.Button, W.FileUpload, W.Password, W.HTMLMath)
        out = {}
        for n, w in vars(self).items():
            if (n.startswith(self.PRESET_PREFIXES) and isinstance(w, W.ValueWidget) and not isinstance(w, skip)
                    and presets.allowed(n) and isinstance(w.value, (str, int, float, bool, tuple, list))):
                out[n] = w
        return out

    def get_settings(self):
        return {n: (list(w.value) if isinstance(w.value, tuple) else w.value) for n, w in self._param_widgets().items()}

    def set_settings(self, settings):
        """Apply a parameter set; returns (applied, skipped) names."""
        ws, done, skipped = self._param_widgets(), [], []
        for n, v in settings.items():
            w = ws.get(n)
            if w is None:
                skipped.append(n)
                continue
            try:
                if isinstance(w, (W.Dropdown, W.RadioButtons, W.Select, W.ToggleButtons)):
                    vals = [o[1] if isinstance(o, tuple) else o for o in w.options]
                    if v not in vals:
                        skipped.append(n)
                        continue
                w.value = tuple(v) if isinstance(w.value, tuple) else v
                done.append(n)
            except Exception:  # noqa: BLE001 - a value the widget does not take
                skipped.append(n)
        return done, skipped

    def _preset_user(self):
        """(user id, name) of the NOMAD account of tab 1; outside NOMAD without an account: ('local', '')."""
        try:
            if self.w_token.value.strip():
                me = self.client().me()
                return str(me.get("user_id") or me.get("username")), str(me.get("name") or me.get("username") or "")
        except Exception:  # noqa: BLE001
            pass
        return (None, "") if self.server_mode else ("local", "")

    def _presets_box(self):
        lab = lambda t: W.HTML(t, layout=W.Layout(width="110px"))  # noqa: E731
        self.p_sel = W.Dropdown(options=[("(no saved parameter sets)", "")], layout=W.Layout(width="420px"))
        self.p_name = W.Text(placeholder="name, e.g. 'Ga2O3 [010], three-beam + flipping'", layout=W.Layout(width="420px"))
        self.p_shared = W.Checkbox(value=False, description="for all users", indent=False, layout=W.Layout(width="auto"))
        self.p_link, self.p_msg = W.HTML(), W.HTML()
        b = lambda d, i, f, w="90px": W.Button(description=d, icon=i, layout=W.Layout(width=w))  # noqa: E731
        bl, bd, bs, bf, br = (b("load", "folder-open", None), b("delete", "trash", None), b("save", "save", None),
                              b("download", "download", None, "110px"), b("refresh", "refresh", None))
        bl.on_click(lambda _: self._preset_load())
        bd.on_click(lambda _: self._preset_delete())
        bs.on_click(lambda _: self._preset_save())
        bf.on_click(lambda _: self._preset_download())
        br.on_click(lambda _: self._presets_refresh())
        up = W.FileUpload(accept=".yaml,.yml", multiple=False, description="load from disk", layout=W.Layout(width="160px"))
        up.observe(lambda c: self._preset_upload(c["new"]), "value")
        box = W.VBox([
            W.HTML("<small>All settings of tabs 1 - 5 (not the NOMAD address, project, tokens or passwords), saved on "
                   "the server for you or for all users, or as a file.</small>"),
            W.HBox([lab("Saved sets:"), self.p_sel, bl, bd, br]),
            W.HBox([lab("Save as:"), self.p_name, self.p_shared, bs]),
            W.HBox([lab("File:"), bf, self.p_link, up]), self.p_msg])
        acc = W.Accordion(children=[box])
        acc.set_title(0, "Parameter sets: save and load all settings")
        acc.selected_index = None
        acc.observe(lambda c: c["new"] == 0 and self._presets_refresh(), "selected_index")
        return acc

    def _presets_refresh(self, select=None):
        from . import presets
        uid, _ = self._preset_user()
        items = presets.listing(uid) if uid else []
        self._presets = {t["path"]: t for t in items}
        opts = [(("👥 " if t["shared"] else "") + t["name"] + (f"  ({t['saved'][:10]}" + (
            f", {t['saved_by']})" if t["shared"] and t["saved_by"] else ")") if t["saved"] else ""), t["path"])
            for t in items]
        self.p_sel.options = opts or [("(no saved parameter sets)" if uid else
                                       "(enter a NOMAD token in tab 1 for saved parameter sets)", "")]
        if select in self._presets:
            self.p_sel.value = select

    def _preset_apply(self, settings, what):
        done, skipped = self.set_settings(settings)
        self._say(self.p_msg, f"{len(done)} settings taken from {what}" + (
            f"; {len(skipped)} not applicable here" if skipped else ""))
        self.log(f"parameter set {what}: {len(done)} settings")

    def _preset_load(self):
        from . import presets
        path = self.p_sel.value
        if not path:
            return self._say(self.p_msg, "choose a parameter set", False)
        try:
            s, head = presets.load(path)
        except Exception as e:  # noqa: BLE001
            return self._say(self.p_msg, f"cannot read the parameter set: {e}", False)
        self._preset_apply(s, f"'{head.get('name') or os.path.basename(path)}'")

    def _preset_save(self):
        from . import presets
        uid, uname = self._preset_user()
        name = self.p_name.value.strip()
        if not uid:
            return self._say(self.p_msg, "enter a NOMAD token in tab 1 to save parameter sets on the server", False)
        if not name:
            return self._say(self.p_msg, "give the parameter set a name", False)
        try:
            path = presets.save(self.get_settings(), name, uid, uname, shared=self.p_shared.value,
                                program=f"fitlarbed {__version__}")
        except Exception as e:  # noqa: BLE001
            return self._say(self.p_msg, f"cannot save the parameter set: {e}", False)
        self._presets_refresh(select=path)
        self._say(self.p_msg, f"parameter set '{name}' saved" + (" for all users" if self.p_shared.value else ""))

    def _preset_delete(self):
        from . import presets
        path, (uid, _) = self.p_sel.value, self._preset_user()
        if not path or not uid:
            return self._say(self.p_msg, "choose a parameter set", False)
        name = (self._presets.get(path) or {}).get("name", "")
        try:
            presets.delete(path, uid)
        except Exception as e:  # noqa: BLE001
            return self._say(self.p_msg, f"cannot delete the parameter set: {e}", False)
        self._presets_refresh()
        self._say(self.p_msg, f"parameter set '{name}' deleted")

    def _preset_download(self):
        import base64
        from . import presets
        uid, uname = self._preset_user()
        name = self.p_name.value.strip() or "fitLARBED parameters " + time.strftime("%Y-%m-%d")
        text = presets.dump(self.get_settings(), name, uname, uid if uid not in (None, "local") else "",
                            f"fitlarbed {__version__}")
        fn = presets.slug(name) + ".fitlarbed-parameters.yaml"
        self.p_link.value = (f"<a download='{html.escape(fn)}' href='data:application/x-yaml;base64,"
                             f"{base64.b64encode(text.encode()).decode()}' style='margin-left:8px'>💾 save "
                             f"{html.escape(fn)}</a>")
        self._say(self.p_msg, "click the link to save the file")

    def _preset_upload(self, value):
        from . import presets
        if not value:
            return
        v = value[0] if isinstance(value, (list, tuple)) else next(iter(value.values()))
        try:
            s, head = presets.parse(bytes(v["content"]))
        except Exception as e:  # noqa: BLE001
            return self._say(self.p_msg, f"cannot read the file: {e}", False)
        self._preset_apply(s, f"the file '{v.get('name', '')}'")

    @staticmethod
    def _say(w, text, ok=True):
        w.value = f"<span style='color:{'#1b5e20' if ok else '#b00020'}'>{html.escape(str(text))}</span>"

    @staticmethod
    def _show(img, fig):
        b = io.BytesIO()
        fig.savefig(b, format="png", dpi=100)
        img.value = b.getvalue()
        img.layout.display = ""

    @staticmethod
    def _image(width="98%"):
        return W.Image(format="png", layout=W.Layout(width=width, display="none"))

    def _button(self, text, fn, status, icon="", style="", thread=True, width="230px", task=None):
        b = W.Button(description=text, icon=icon, button_style=style, layout=_lay(width))

        def click(_):
            err = lambda e: self._say(status, e, False)
            if thread:
                (task or self.task).run(fn, err)
            else:
                try:
                    fn()
                except Exception as e:  # noqa: BLE001
                    err(e)
        b.on_click(click)
        return b

    # ================================================================== 1 data
    def _tab_data(self):
        # NOMAD settings used by all tabs; they follow the data source panel below (not shown)
        self.w_url = W.Text(value=os.environ.get("FITLARBED_NOMAD_API") or NOMAD_URLS["hu"])
        self.w_token = W.Password()
        self.w_upload = W.Text()
        self.s_data = W.HTML()
        # NOMAD (instance, token, project, file tree) and the user's computer: the panel shared by the dashboards
        from emingest.datasource import DataSource
        extra = None
        if not self.server_mode:
            self.w_local = _text(self.data_dir, "files (wildcards)", width="460px")
            extra = [W.HBox([self.w_local, self._button("open local files", self._open_local, self.s_data)])]
        self.source = DataSource(
            what="LARBED scans", server_mode=self.server_mode, work_dir=self.work_dir, default_folder="larbed",
            default_url=self.w_url.value, open_label="open the selected files", on_nomad=self._open_nomad,
            on_local=self._open_uploaded, local_extra=extra,
            open_tooltip="open the selected .nxs file(s) of one scan; the patterns are read from NOMAD on demand",
            help_html="<p style='margin:2px 0'><b>fitLARBED</b>: select the <b>.nxs</b> file(s) of one scan (or "
                      "their folder); files that belong together are merged by their frame numbers. Patterns are "
                      "read from NOMAD on demand. Intensities, cluster jobs and results go into the same project; "
                      "the GPU cluster (tab 4) reads the raw data from there.</p>")
        # the NOMAD settings w_url / w_token / w_upload follow the results block of tab 4 (emingest.target)
        box = [self.source.box]
        self.w_crystal = W.Dropdown(options=list(cr.PRESETS) + ["CIF file"], value="MgO", description="crystal",
                                    style=S, layout=_lay())
        self.w_cif = W.FileUpload(accept=".cif", multiple=False, description="CIF")
        self.w_zone, self.w_g1, self.w_g2 = _text("0 0 1", "zone axis [uvw]"), _text("2 0 0", "basis reflection 1"), \
            _text("0 2 0", "basis reflection 2")
        self.w_u = _num(1.0, "⟨u²⟩ × factor")
        self.w_crystal.observe(self._preset, "value")
        self.i_data, self.i_pat = self._image("98%"), None
        self.d_scale = W.Dropdown(options=[("logarithmic", "log"), ("linear", "lin")], value="log", description="intensity scale",
                                  style=S, layout=_lay())
        self.d_range = W.SelectionRangeSlider(options=[("0", 0.0), ("1", 1.0)], index=(0, 1), description="min, max (counts)",
                                              continuous_update=False, style=S, layout=_lay("640px"))
        self.d_box, self._pat, self._quiet = W.HBox([self.d_scale, self.d_range]), None, False
        self.d_box.layout.display = "none"
        self.d_scale.observe(lambda c: self._range_options(), "value")
        self.d_range.observe(lambda c: self._quiet or self._draw_pattern(), "value")
        return W.VBox(box + [self.s_data, self.d_box, self.i_data, W.HTML("<b>Specimen</b>"),
                             W.HBox([W.VBox([self.w_crystal, self.w_cif, self.w_u]),
                                     W.VBox([self.w_zone, self.w_g1, self.w_g2])])])

    def _preset(self, c):
        if c["new"] in cr.PRESETS and c["new"] != "Bi2Se3" and self.m_kind.value == "layers":         # back to one flat crystal
            self.m_kind.value, self.m_bend.value, self.m_twin.value, self.m_abs.value = "beams", "", "", "proportional"
            self.m_ftilt.value = self.m_fthick.value = self.m_fbend.value = self.m_bg.value = False
            self.m_floor.value, self.m_scale.value, self.m_ft.value = 0.002, "pattern", 0.3
        if c["new"] == "MgO":
            self.w_zone.value, self.w_g1.value, self.w_g2.value = "0 0 1", "2 0 0", "0 2 0"
            self.w_mode.value = "2d"
        elif c["new"] == "beta-Ga2O3":
            self.w_zone.value, self.w_g1.value, self.w_g2.value = "0 1 0", "2 0 0", "0 0 1"
            self.w_mode.value = "2d"
        elif c["new"] == "Bi2Se3":
            self.w_zone.value, self.w_g1.value, self.w_g2.value = "0 0 1", "1 0 0", "0 1 0"
            self.w_mode.value, self.w_gmax.value, self.m_gmax.value = "film", 1.3, 1.3
            self.m_s1.value, self.m_s2.value = 0.03, 0.08
            self.m_kind.value, self.m_bend.value, self.m_t.value = "layers", "15 0", 75
            self.m_twin.value = "-1 0 0; 0 -1 0; 0 0 1"
            self.m_ftilt.value = self.m_fthick.value = self.m_fbend.value = self.m_bg.value = True
            self.m_abs.value, self.m_floor.value, self.m_scale.value, self.m_ft.value = "proportional", 0.005, "global", 0.0
        elif c["new"] == "K2Nb14O36":
            self.w_zone.value, self.w_g1.value, self.w_g2.value = "0 0 1", "1 0 0", "0 1 0"
            self.w_mode.value, self.w_gmax.value, self.m_gmax.value = "crystal", 0.9, 0.75
            self.m_s1.value, self.m_s2.value, self.m_t.value = 0.004, 0.015, 1350

    def frame(self, oriented=True):
        if self.w_crystal.value == STORED:
            c = cr.Crystal.from_dict(self.stored_crystal)
        elif self.w_crystal.value == "CIF file":
            v = self.w_cif.value
            if not v:
                raise ValueError("upload a CIF file")
            f = v[0] if isinstance(v, (list, tuple)) else next(iter(v.values()))
            p = os.path.join(self.work_dir, "crystal.cif")
            with open(p, "wb") as h:
                h.write(bytes(f["content"]))
            c = cr.Crystal.from_file(p)
        else:
            c = cr.PRESETS[self.w_crystal.value]()
        c = c.scaled(self.w_u.value)
        f = self.inten.meta.get("frame") if self.inten is not None else None
        if f and oriented:                                     # three-dimensional data carry their orientation
            return cr.Frame.from_dict(c, f)
        return cr.Frame(c, _floats(self.w_zone.value, 3), _hkl(self.w_g1.value))

    def client(self):
        return NomadClient(self.w_url.value, self.w_token.value)

    def _target_changed(self, t):
        """NOMAD and project of the results (tab 4: those of tab 1, or others): used for intensities, jobs and
        results."""
        self.w_url.value, self.w_token.value = t.url or self.w_url.value, t.token or ""
        self.w_upload.value = "" if t.new_project else (t.upload_id or "")

    def _jobs_folder(self):
        """Folder of the cluster jobs in the project of the results (tab 4; default hpc_jobs)."""
        return self.target.folder or "hpc_jobs"

    def _open_nomad(self, sel):
        """Files chosen in the tree of tab 1: read from NOMAD on demand."""
        files = [p for p in sel.paths if p.lower().endswith((".nxs", ".h5", ".hdf5"))]
        if not files:
            raise ValueError("select one or more .nxs files (or their folder)")
        up = sel.upload_id

        def work():
            cl = NomadClient(sel.client.url, sel.client.token)  # the NOMAD of tab 1
            src = []
            for i, p in enumerate(files):
                self.task.progress(i / len(files), "opening " + p.split("/")[-1])
                src.append(RemoteFile(cl, up, p, block_size=2 << 20, max_blocks=48))
            self._set(LarbedData(src, [p.split("/")[-1] for p in files]), [(up, p) for p in files])
        self.task.run(work, lambda e: self._say(self.s_data, e, False))

    def _open_uploaded(self, paths, stored):
        """Files transferred from the user's computer (and perhaps stored in the NOMAD project)."""
        files = [p for p in paths if p.lower().endswith((".nxs", ".h5", ".hdf5"))]
        if not files:
            self._say(self.s_data, "no .nxs files among the uploaded ones", False)
            return
        src = [(stored[os.path.abspath(p)]["upload_id"], stored[os.path.abspath(p)]["path"])
               if os.path.abspath(p) in stored else ("", p) for p in files]
        self.task.run(lambda: self._set(LarbedData(files), src), lambda e: self._say(self.s_data, e, False))

    def _open_local(self):
        import glob
        f = sorted(glob.glob(os.path.expanduser(self.w_local.value)))
        f = [p for p in f if os.path.isfile(p)]
        if not f:
            raise ValueError("no file matches")
        self._set(LarbedData(f), [("", p) for p in f])

    def _set(self, data, sources):
        if data.tilts is None:
            raise ValueError("the files contain no beam tilts (tag group QED/Frames)")
        self.data, self.sources, self.state, self.inten, self.fit = data, sources, None, None, None
        self._say(self.s_data, data.summary())
        self.log(data.summary())
        self._tilts_changed()
        self._show_pattern()

    def _show_pattern(self, lattice=None):
        """Tab 1: one pattern in 1/Å.  lattice: scale found with the crystal lattice (1/Å per pixel), better than the one
        stored in the files."""
        data = self.data
        n = len(data) // 2
        m = data[n] if self._pat is None or self._pat["data"] is not data else self._pat["m"]
        new = self._pat is None or self._pat["data"] is not data
        self._pat = dict(data=data, m=m, n=n, c=direct_beam(m), scale=lattice or data.scale, kept={},
                         how="calibrated with the crystal lattice" if lattice else "calibration stored in the files"
                         if data.scale else "not calibrated")
        if new:
            self._range_options()
        else:
            self._draw_pattern()
        if lattice and data.scale and abs(lattice / data.scale - 1) > .02:
            self.log(f"scale of the patterns from the lattice: {lattice:.5f} 1/Å per pixel; the files say {data.scale:.5f} "
                     f"({100 * (data.scale / lattice - 1):+.0f} %)")

    def _range_options(self):
        """Steps of the slider: even in the logarithm for both scales, since the direct beam is so much brighter than the rest."""
        if self._pat is None:
            return
        m, log = self._pat["m"], self.d_scale.value == "log"
        top = max(float(m.max()), 2.0)
        v = np.geomspace(1, top, 200)
        if not log:
            v = np.r_[min(0.0, float(m.min())), v]
        lo, hi = (max(1.0, float(np.median(m))), top) if log else (v[0], float(np.quantile(m, .9998)))
        lab = [f"{x:,.0f}" if x >= 100 else f"{x:.3g}" for x in v]
        self._quiet = True
        try:
            self.d_range.index = (0, 0)
            self.d_range.options = list(zip(lab, v.tolist()))
            i, j = (int(np.abs(v - x).argmin()) for x in (lo, hi))
            self.d_range.index = (min(i, len(v) - 2), max(j, i + 1, 1))
        finally:
            self._quiet = False
        self.d_box.layout.display = ""
        self._draw_pattern()

    def _draw_pattern(self):
        from matplotlib.colors import LogNorm, Normalize
        from matplotlib.figure import Figure
        p = self._pat
        if p is None:
            return
        m, c, sc, log = p["m"], p["c"], p["scale"], self.d_scale.value == "log"
        lo, hi = self.d_range.value
        hi = max(hi, lo * 1.1 + .1)                                              # both handles at the same place
        f = Figure(figsize=(13, 6), layout="constrained")
        a = f.subplots(1, 2, width_ratios=[1.25, 1])
        e = (np.array([-.5 - c[1], m.shape[1] - .5 - c[1], m.shape[0] - .5 - c[0], -.5 - c[0]]) * (sc or 1)).tolist()
        im = a[0].imshow(np.clip(m, lo, None) if log else m, cmap="magma", extent=e,
                         norm=(LogNorm if log else Normalize)(lo, hi))
        f.colorbar(im, ax=a[0], shrink=.85, extend="both").set_label("intensity (counts" + (", log)" if log else ")"))
        unit = "1/Å" if sc else "pixels; the files contain no calibration"
        a[0].set(title=f"pattern {p['n']}, {p['how']}", xlabel=f"x ({unit})", ylabel="y (1/Å)" if sc else "y (pixels)")
        a[1].scatter(*p["data"].tilts.T, s=4, color=BLUE)
        a[1].set(title="beam tilts", xlabel="x (mrad)", ylabel="y (mrad)", aspect="equal")
        self._show(self.i_data, f)

    def _lattice_scale(self, st):
        """1/Å per pixel from the indexed pattern (mean of both directions)."""
        if getattr(st, "scale", None):
            return float(st.scale)
        e = self.frame(False).g([_hkl(self.w_g1.value), _hkl(self.w_g2.value)])[:, :2]
        return float(np.sqrt(abs(np.linalg.det(e) / np.linalg.det(st.basis))))

    # ================================================================== 2 intensities
    def _tab_extract(self):
        self.w_mode = W.Dropdown(options=[("one zone axis (2D lattice)", "2d"), ("3D lattice from the peaks", "crystal"),
                                          ("3D, thin film (rods)", "film")], value="2d", description="lattice", style=S,
                                 layout=_lay())
        self.w_smax = _num(0.012, "3D: reach |s| (1/Å)")
        self.w_film = _num(60.0, "3D film: thickness (Å)")
        self.w_gmax = _num(3.6, "largest |g| (1/Å)")
        self.w_beam = _text("", "direct beam (row col)", placeholder="automatic")
        self.w_basis = _text("", "basis in pixels", placeholder="automatic; r c; r c")
        self.w_enc = _num(0.96, "spot in aperture")
        self.w_rin = _num(0.0, "aperture (px, 0 auto)")
        self.w_ring = _num(8.0, "background ring (px)")
        self.w_facets = _text("1 0 0; 0 1 0", "face normals (hkl)",
                              tooltip="small crystals: the shape transform has streaks along these directions")
        self.w_tails = _text("", "one-sided streaks", placeholder="dr dc; ... (shutter smear)")
        self.w_prof = W.Checkbox(value=True, description="correct spot tails with the mean spot shape", indent=False)
        self.w_dist = W.Checkbox(value=True, description="correct lens distortion", indent=False)
        self.w_lag = _text("auto", "image lag (frames)")
        self.w_step = _int(10, "preview: every n-th")
        self.s_ext = W.HTML()
        self.i_prep, self.i_maps = self._image(), self._image()
        self.w_disc = W.Dropdown(options=[("measured tilts", "points"), ("interpolated, smooth", "smooth")], value="points",
                                 description="discs", style=S, layout=_lay())
        self.w_disc.observe(lambda _c: self.inten is not None and self._maps(), "value")
        self.p2 = PatternPanel(self._show, self._pattern_source, [("measured", "data")], self.work_dir)
        self.w_shape = W.HTML()
        b = W.HBox([self._button("preview", self._preview, self.s_ext, "search"),
                    self._button("extract all patterns", self._extract, self.s_ext, "cogs", "primary"),
                    self._button("particle shape", self._shape, self.s_ext, "cube", width="150px"),
                    self._button("store in NOMAD", self._store, self.s_ext, task=self.task_hpc, icon="cloud-upload", width="170px")])
        self.i_shape = self._image()
        up = W.FileUpload(accept=".npz", multiple=False, description="load intensities", layout=_lay("230px"))
        up.observe(lambda c: self._load_int(c["new"]), "value")
        self.w_stored = W.Combobox(description="stored in NOMAD", style=S, layout=_lay("560px"), ensure_option=False,
                                   placeholder="find them, or enter the path of an intensities.npz")
        stored = W.HBox([self.w_stored, self._button("find in NOMAD", self._find_int, self.s_ext, "list", width="150px"),
                         self._button("load from NOMAD", self._load_nomad, self.s_ext, "cloud-download", width="170px")])
        return W.VBox([
            W.HTML("Every reflection is summed inside an aperture; the diffuse background is a plane fitted to a ring "
                   "around it. For <b>small crystals</b> the shape transform belongs to the Bragg intensity, and its "
                   "streaks along the face normals are kept out of the ring."),
            W.HTML("<b>3D</b>: with a large cell along the beam or a tilted crystal, the reflections belong to several Laue "
                   "zones. Every peak is then lifted to three dimensions with the beam tilt at which it appears, and the "
                   "known cell is fitted to this point cloud."),
            W.HBox([W.VBox([self.w_mode, self.w_gmax, self.w_enc, self.w_rin, self.w_ring, self.w_facets, self.w_tails]),
                    W.VBox([self.w_beam, self.w_basis, self.w_lag, self.w_smax, self.w_film, self.w_step, self.w_prof,
                            self.w_dist])]),
            b, W.HTML("<b>Intensities extracted before</b>: from the NOMAD project of tab 1, or from a file"), stored, up,
            self.s_ext, self.i_prep, self.w_shape, self.i_shape, self.w_disc, self.i_maps, self.p2.box])

    def settings(self):
        lag = self.w_lag.value.strip()
        return pl.ExtractSettings(
            g1=_hkl(self.w_g1.value), g2=_hkl(self.w_g2.value), gmax=self.w_gmax.value,
            beam=_floats(self.w_beam.value, 2) if self.w_beam.value.strip() else (),
            basis=_vectors(self.w_basis.value, 2), r_in=self.w_rin.value, enclosed=self.w_enc.value,
            ring_width=self.w_ring.value, use_profile=self.w_prof.value,
            facets=tuple(_hkl(t) for t in self.w_facets.value.split(";") if t.strip()),
            tails=_vectors(self.w_tails.value, 2), distortion=self.w_dist.value,
            lag="auto" if lag in ("", "auto") else float(lag))

    def settings3d(self):
        from .pipeline3d import Settings3D
        return Settings3D(mode=self.w_mode.value, gmax=self.w_gmax.value, s_max=self.w_smax.value,
                          beam=_floats(self.w_beam.value, 2) if self.w_beam.value.strip() else (),
                          g1=_hkl(self.w_g1.value), g2=_hkl(self.w_g2.value), thickness=self.w_film.value)

    def _need(self, v, text):
        if v is None:
            raise ValueError(text)
        return v

    def _preview(self):
        d = Subset(self._need(self.data, "open a data set first (tab 1)"), max(1, self.w_step.value))
        if self.w_mode.value == "crystal":
            raise ValueError("the 3D lattice needs the peaks of all patterns: use 'extract all patterns'")
        self.inten = None
        st = pl.prepare(d, self.frame(), self.settings(), self.task.progress)
        self._show_state(st, "Preview")

    def _show_state(self, st, title):
        from matplotlib.figure import Figure
        f = Figure(figsize=(14, 5.2), layout="constrained")
        a = f.subplots(1, 3, width_ratios=[1.3, 1, 1])
        c = st.centres.mean(0)
        a[0].imshow(np.log(np.clip(st.mx, 0, None) + 10), cmap="magma")
        p = c + st.offsets
        a[0].plot(p[:, 1], p[:, 0], "o", mfc="none", mec="#7fd3ff", ms=8, mew=.8)
        o = st.options
        a[0].set_title("maximum of all patterns, indexed positions")
        if st.profile is not None:
            h = st.profile.shape[0] // 2
            a[1].imshow(np.log10(np.clip(st.profile / st.profile.max(), 1e-4, None)), cmap="viridis",
                        extent=(-h, h, h, -h))
            t = np.linspace(0, 2 * np.pi, 100)
            for r in (o.r_in, o.r_in + o.r_gap, o.r_out):
                a[1].plot(r * np.cos(t), r * np.sin(t), color="w", lw=1)
            a[1].set(title="mean spot (log), aperture and ring", xlim=(-h, h), ylim=(h, -h))
            a[2].plot(st.radius, st.enclosed, color=BLUE, lw=2)
            a[2].axvline(o.r_in, color=GREY, lw=1)
            a[2].set(xlabel="radius (px)", title="share of the spot inside the radius")
        self._show(self.i_prep, f)
        self._show_pattern(self._lattice_scale(st))
        self._say(self.s_ext, f"{title}: " + "; ".join(st.notes))
        for n in st.notes:
            self.log(n)

    def _extract(self):
        d = self._need(self.data, "open a data set first (tab 1)")
        if self.w_mode.value != "2d":
            return self._extract3d(d)
        fr, s = self.frame(False), self.settings()
        self.inten, self.state = pl.run(d, fr, s, self.task.progress, self.task.stop)
        self._show_state(self.state, "Extracted")
        self._remember()
        self._maps()

    def _extract3d(self, d):
        from .pipeline3d import run3d
        c = self.frame(False).crystal
        self.inten, self.state = run3d(d, c, self.settings3d(), self.task.progress, self.task.stop)
        self._remember()
        for n in self.state.notes:
            self.log(n)
        self._say(self.s_ext, "Extracted: " + "; ".join(self.state.notes))
        self._show_pattern(self.state.scale or None)
        self._show(self.i_prep, figure3d(self.state, self.inten, self.frame()))
        self._maps()

    def _shape(self):
        """Particle shape from the streaks of the mean spot (tab 2, after preview or extraction)."""
        from . import shape as sh
        d = self._need(self.data, "open a data set first (tab 1)")
        st = self._need(self.state, "run 'extract all patterns' first")
        s, fr = self.settings(), self.frame(False)
        if not s.facets:
            raise ValueError("enter the face normals (hkl) of the particle")
        n = max(1, len(d) // 650)
        if getattr(st, "spots", None) is None:
            st.spots = sh.deep_profile(d, st.centres if len(st.centres) == len(d) else np.tile(st.centres.mean(0),
                                       (len(d), 1)), st.offsets, 36, frames=np.arange(0, len(d), n),
                                       saturation=min(5e4, st.options.saturation), progress=self.task.progress)
        S_, _, yy, xx = st.spots
        e = fr.g([s.g1, s.g2])[:, :2]
        scale = np.sqrt(abs(np.linalg.det(e) / np.linalg.det(st.basis)))
        name = lambda h: "[" + " ".join(map(str, h)) + "]"
        u = {name(h): ex.in_plane([h], s.g1, s.g2)[0] @ st.basis for h in s.facets}
        if len(s.facets) > 1:                                          # control: no face expected
            h = tuple(2 * np.array(s.facets[0]) + s.facets[1])
            u[name(h) + " (control)"] = ex.in_plane([h], s.g1, s.g2)[0] @ st.basis
        r = sh.streak_widths(S_, yy, xx, scale, u, tails=s.tails)
        fit = None
        if self.fit is not None:
            q = self.fit.result()
            fit = (q["thickness_nodes"], q["thickness_shares"])
        self._show(self.i_shape, shape_figure(r, u, scale, fit))
        t = "; ".join("%s %s nm" % (k, "no streak" if not np.isfinite(v[0]) else "%.0f (%.0f - %s)" % (
            v[0] / 10, v[1] / 10, "%.0f" % (v[2] / 10) if np.isfinite(v[2]) else "∞")) for k, v in r.width.items())
        if fit is not None:
            t += (f". Cubes with the fitted thickness distribution would show {sh.predicted_width(*fit) / 10:.0f} nm "
                  f"(mean thickness {float(np.sum(fit[0] * fit[1])) / 10:.0f} nm)")
        self._say(self.s_ext, "Mean lateral width from the streaks: " + t)
        self.log("particle shape: " + t)

    def _load_int(self, v):
        if not v:
            return
        f = v[0] if isinstance(v, (list, tuple)) else next(iter(v.values()))
        if self.task.busy:
            return self._say(self.s_ext, "a computation with the present data is running: wait, or press stop", False)
        try:
            self._use(ex.Intensities.load(io.BytesIO(bytes(f["content"]))))
        except Exception as e:  # noqa: BLE001
            self._say(self.s_ext, e, False)

    def _remember(self):
        """Keep crystal and axes with the intensities, so that they can be used again later."""
        c = self.frame(False).crystal
        self.inten.meta["specimen"] = dict(crystal=c.to_dict(), zone=self.w_zone.value, g1=self.w_g1.value,
                                           g2=self.w_g2.value)
        self.inten.save(os.path.join(self.work_dir, "intensities.npz"))
        self._tilts_changed()

    def _use(self, q, where="", specimen=None):
        """Continue with intensities that were extracted before."""
        self.inten, self.state, self.fit = q, None, None
        self._tilts_changed()
        sp = q.meta.get("specimen") or specimen
        self.w_mode.value = "2d" if not q.meta.get("frame") else "film" if q.meta.get("rods") else "crystal"
        if sp:
            self.stored_crystal = sp["crystal"]
            self.w_crystal.options = list(cr.PRESETS) + ["CIF file", STORED]
            self.w_crystal.value, self.w_u.value = STORED, 1.0
            self.w_zone.value, self.w_g1.value, self.w_g2.value = sp["zone"], sp["g1"], sp.get("g2") or self.w_g2.value
        if self.data is None:
            self.h_src.value = "npz"                                       # no raw data open: send these to the cluster
        self._maps()
        self._say(self.s_ext, f"{q.I.shape[0]} patterns, {q.I.shape[1]} reflections loaded{where}. " + (
            f"Crystal: {sp['crystal'].get('name') or 'as stored'}" if sp else
            f"The file does not say which crystal it is: check tab 1 (now {self.w_crystal.value})"))

    def _find_int(self):
        """Intensities in the project: stored from this tab (fitlarbed/) and extracted by cluster jobs (hpc_jobs/)."""
        cl, up, out = self.client(), self._target(), []
        for base, subs in (("fitlarbed", ("",)), (self._jobs_folder(), ("results/", ""))):
            try:
                d = sorted((n for n, f, _ in cl.listdir(up, base) if not f), reverse=True)
            except NomadError as e:
                if "(404)" not in str(e):
                    raise
                continue
            for i, n in enumerate(d):
                self.task.progress(i / len(d), f"looking in {base}/{n}")
                for sub in subs:
                    try:
                        have = {m for m, f, _ in cl.listdir(up, f"{base}/{n}/{sub}".rstrip("/")) if f}
                    except NomadError as e:
                        if "(404)" not in str(e):
                            raise
                        continue
                    if have & {"intensities.npz", "intensities.npz.parts.json"}:
                        out.append(f"{base}/{n}/{sub}intensities.npz")
                        break
        self.w_stored.options = out
        if out and not self.w_stored.value:
            self.w_stored.value = out[0]
        self._say(self.s_ext, f"{len(out)} set(s) of intensities in this project", bool(out))

    def _load_nomad(self):
        from . import nomad_hpc as nh
        path = self.w_stored.value.strip().strip("/")
        if not path.endswith(".npz") or ".." in path.split("/"):
            raise ValueError("choose one of the stored intensities ('find in NOMAD'), or enter the path of an .npz file")
        cl, up = self.client(), self._target()
        api, folder, name = nh.Api(cl.url, cl.token, log=self.log, retries=2), *(["", *path.rsplit("/", 1)][-2:])
        show = lambda p, a, b, t: self.task.progress(a / max(b, 1), "loading " + name)
        with tempfile.TemporaryDirectory() as d:
            local, man = os.path.join(d, name), path + nh.MANIFEST
            if api.stat(up, path) is None and api.stat(up, man) is not None:             # a large file, sent in parts
                nh.download(api, up, man, local + nh.MANIFEST, progress=show)
                with open(local + nh.MANIFEST) as f:
                    parts = json.load(f)["parts"]
                for p in parts:
                    if os.path.basename(p) != p:
                        raise ValueError("invalid list of parts")
                    nh.download(api, up, f"{folder}/{p}".strip("/"), os.path.join(d, p), progress=show)
                nh.join_parts(local + nh.MANIFEST)
            else:
                nh.download(api, up, path, local, progress=show)
            q = ex.Intensities.load(local)
            m = re.match(r"(" + re.escape(self._jobs_folder()) + r"/[^/]+)/", path)
            sp = None
            if m and not q.meta.get("specimen") and api.stat(up, m[1] + "/config.json") is not None:     # cluster job
                c = json.loads(api.read(up, m[1] + "/config.json"))
                t = lambda v: " ".join(f"{x:g}" for x in v)
                sp = dict(crystal=c["crystal"], zone=t(c["zone"]), g1=t(c["gx"]))
        self._use(q, " from NOMAD", sp)

    def _maps(self, model=None, img=None):
        """LARBED patterns (intensity against tilt) of the strongest reflections; with a model below them."""
        from matplotlib.figure import Figure
        q, fr = self.inten, self.frame()
        I = np.where(q.valid, q.I, np.nan)
        I[:, ~q.hkl.any(1)] = np.nan
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            top = np.nan_to_num(np.nanquantile(np.where(np.isnan(I).mean(0) > .5, np.nan, I), .995, axis=0))
        js = np.argsort(-top)[:16 if model is None else 7]
        js = js[np.argsort(np.linalg.norm(fr.g(q.hkl[js]), axis=1))]
        n = 8 if model is None else len(js)
        f = Figure(figsize=(14, 4.2), layout="constrained")
        ax = np.atleast_2d(f.subplots(2, n, sharex=True, sharey=True))
        tilts = self._tilts_shown()
        size = max(1.5, 5 * tilt_step(tilts) / np.ptp(tilts[:, 0]) * 40)
        kw = dict(s=size, cmap="viridis")
        smooth = (self.m_disc if model is not None else self.w_disc).value == "smooth"
        if smooth:
            from .discs import Interpolator
            ip = Interpolator(tilts)
            x, y, A = ip(np.where(q.valid[:, js], q.I[:, js], np.nan), 120)
            B = ip(np.where(q.valid[:, js], model[:, js], np.nan), 120)[2] if model is not None else None
            ext = (x[0], x[-1], y[0], y[-1])
        for k, j in enumerate(js):
            v = q.valid[:, j]
            a = ax[k // n, k % n] if model is None else ax[0, k]
            if smooth:
                a.imshow(np.sqrt(np.clip(A[k], 0, top[j])), origin="lower", extent=ext, vmin=0, vmax=np.sqrt(top[j]),
                         cmap="viridis", interpolation="bilinear")
            else:
                a.scatter(*tilts[v].T, c=np.sqrt(np.clip(q.I[v, j], 0, top[j])), vmin=0, vmax=np.sqrt(top[j]), **kw)
            a.set_title(" ".join(map(str, q.hkl[j])), fontsize=9)
            if model is not None:
                if smooth:
                    ax[1, k].imshow(np.sqrt(np.clip(B[k], 0, top[j])), origin="lower", extent=ext, vmin=0,
                                    vmax=np.sqrt(top[j]), cmap="viridis", interpolation="bilinear")
                else:
                    ax[1, k].scatter(*tilts[v].T, c=np.sqrt(np.clip(model[v, j], 0, top[j])), vmin=0,
                                     vmax=np.sqrt(top[j]), **kw)
        for a in ax.ravel():
            a.set_aspect("equal")
            a.tick_params(labelsize=7)
        ax[0, 0].set_ylabel("measured" if model is not None else "tilt y (mrad)")
        ax[1, 0].set_ylabel("fit" if model is not None else "tilt y (mrad)")
        self._show(img or self.i_maps, f)

    _cmp = None

    def _tilts_shown(self):
        """Tilts of the intensities, as refined by the present fit if it belongs to them."""
        from .discs import refined_tilts
        f = self.fit
        if f is not None and getattr(f, "inten", None) is self.inten:
            try:
                return refined_tilts(f)
            except Exception:  # noqa: BLE001
                pass
        return self.inten.tilts

    def _pattern_source(self, which):
        """(I, tilts, hkl, frame, energy, title) for the whole pattern."""
        q = self._need(self.inten, "extract or load the intensities first (tab 2)")
        e = q.meta.get("energy_eV", 2e5)
        refined = self.fit is not None and getattr(self.fit, "inten", None) is q
        fr = self.fit.frame if refined else self.frame()
        if which == "weights":
            if not refined:
                raise ValueError("fit first (tab 3): the weights are those of the fit")
            return self.fit.weights_on_data(), self._tilts_shown(), q.hkl, fr, e, "weights of the misfit (relative)"
        if which == "fit":
            if not refined:
                raise ValueError("fit first (tab 3): the simulated intensities come from the fit")
            try:
                I = self.fit.on_data(common=True)                               # one scale: smooth discs
            except TypeError:
                I = self.fit.on_data()
            label = "simulated (fit)"
        else:
            I = np.where(q.valid, q.I, np.nan)
            label = "measured"
        return I, self._tilts_shown(), q.hkl, fr, e, label + (", refined tilts" if refined else "")

    def _store(self):
        q = self._need(self.inten, "extract the intensities first")
        with tempfile.TemporaryDirectory() as d:                               # an extraction may run at the same time
            p = os.path.join(d, "intensities.npz")
            q.save(p)
            r = self.client().upload([p], self._target(), "fitlarbed/" + time.strftime("%Y%m%d_%H%M%S"))
        self._say(self.s_ext, f"stored in {r['folder']} of project {r['upload_id']}")

    def _target(self):
        """The NOMAD project of the results (tab 4; created now if "new project" is chosen)."""
        t = self.w_upload.value.strip()
        if not t and self.target.signed_in:
            t = self.target.ensure_project(self.target.base or "fitLARBED")
            self.w_upload.value = t
        if not t:
            raise ValueError("choose the NOMAD project of the results (tab 4)")
        return t

    # ================================================================== 3 model and fit
    def _tab_fit(self):
        dd = lambda o, v, d: W.Dropdown(options=o, value=v, description=d, style=S, layout=_lay())
        self.m_kind = dd([("beams (strong and weak)", "beams"), ("layer by layer (layered film)", "layers")], "beams",
                         "model")
        self.m_sel = dd([("coupling, or |s| in 3D", "auto"), ("distance |s|", "excitation"),
                         ("coupling |s|/λ|U|", "coupling"), ("measured intensity", "data")], "auto", "select beams by")
        self.m_i1, self.m_i2 = _num(0.05, "strong: I/I_max ≥"), _num(0.005, "weak: I/I_max ≥")
        self.m_gmax = _num(2.4, "beams up to |g| (1/Å)")
        self.m_cs, self.m_cw = _num(10.0, "strong: |s|/λ|U| ≤"), _num(80.0, "weak: |s|/λ|U| ≤")
        self.m_method = dd([("symmetric", "symmetric"), ("Wang & De Graef, eq. 20", "wang"), ("Bethe, eq. 7", "bethe")],
                           "symmetric", "weak-beam potentials")
        self.m_abs = dd([("none", "none"), ("proportional", "proportional"), ("free", "free")], "proportional",
                        "absorption")
        self.m_centro = W.Checkbox(value=False, description="inversion centre at the origin (real U)", indent=False)
        self.s_centro = W.HTML()
        self.m_t = _num(300.0, "thickness (Å)")
        self.m_tkin = W.Checkbox(value=False, description="start thickness from the rocking curves", indent=False)
        self.m_nodes = _text("", "thickness histogram (Å)", placeholder="e.g. 60 120 200 300 430 600")
        self.m_start = dd([("three-beam phases, then phases near 0, then random", "triplet_first"),
                           ("random phases", "kinematic"), ("phases near 0 (±0.01 rad)", "near_zero"),
                           ("zero phases", "patterson"), ("phases from three-beam interference (all starts)", "triplet"),
                           ("known structure", "structure"), ("known, disturbed by ±40 %", "disturbed"),
                           ("fully random", "random")], "triplet_first", "start")
        self.m_subset = _num(1.0, "fraction of the tilts fitted")
        self.m_subset_every = _int(5, "new random subset every (epochs)")
        how = [("independent of each other", "many"), ("particle swarm", "swarm")]
        self.m_nstart, self.m_search = _int(1, "number of starts"), dd(how, "many", "several starts")
        self.h_search = dd(how, "swarm", "several starts")
        self.m_stack = dd([("perfect crystal, two twins", "perfect"), ("with stacking faults", "faults"),
                           ("any, rotated layers too", "any")], "faults", "stacking")
        self.m_layers = _int(0, "layers at most (0: auto)")
        self.m_sym = W.Checkbox(value=True, description="equal U for equivalent reflections", indent=False)
        self.m_epochs, self.m_lr = _int(100, "epochs"), _num(0.02, "step (relative to |U|)")
        self.m_l1 = _num(0.0, "L1 weight (sharp peaks)")
        self.m_flip = _int(0, "potential flipping every (epochs, 0: off)")
        self.m_flipk = _num(1.0, "flipping threshold (k sigma)")
        self.m_lc = _text("0 0.1 0.3 1 3 10 30", "L-curve: weights")
        self.m_lce = _int(50, "L-curve: epochs per weight")
        self.m_scale = dd([("one per pattern", "pattern"), ("one for all", "global")], "pattern", "intensity scale")
        self.m_rel, self.m_floor = _num(0.1, "relative error"), _num(0.002, "error floor (rel.)")
        self.m_s1, self.m_s2 = _num(0.004, "strong: |s| ≤ (1/Å)"), _num(0.015, "weak: |s| ≤ (1/Å)")
        self.m_conv = _num(0.0, "convergence (mrad)")
        self.m_convfit = W.Checkbox(value=True, description="refine the convergence angle (if > 0)", indent=False)
        self.m_kin = _num(0.0, "kinematic weights until")
        self.m_kinfix = W.Checkbox(value=True, description="1/C2 weights in all epochs", indent=False)
        self.m_loss = dd([("weighted squares", "squares"), ("Poisson deviance (Kornilov)", "poisson")], "squares",
                         "misfit")
        self.m_twin = dd([("none", ""), ("180° about the normal", "-1 0 0; 0 -1 0; 0 0 1")], "", "twin domains")
        cb = lambda text: W.Checkbox(value=False, description=text, indent=False, layout=W.Layout(width="190px"))
        self.m_ftilt, self.m_fthick = cb("local crystal tilt"), cb("local thickness")
        self.m_ftwin, self.m_fbend = cb("local twin share"), cb("local bending")
        self.m_fstep = _num(25.0, "step of the maps (mrad)")
        self.m_bend = _text("", "bent in the beam (mrad)", placeholder="flat; e.g. 15 -5")
        self.m_bg = W.Checkbox(value=False, description="constant background per reflection", indent=False)
        self.i_local = self._image()
        self.m_ft = _num(0.3, "tilt error/frame (mrad)")
        self.m_gdata = _num(0.0, "compare |g| ≤ (0: all)")
        self.s_fit, self.i_fit, self.i_cmp, self.i_stack = W.HTML(), self._image(), self._image(), self._image()
        self.e_show = dd([("the whole scan", "scan"), ("one pattern", "one")], "scan", "show")
        self.e_n = W.BoundedIntText(value=0, min=0, max=0, description="pattern number", style=S, layout=_lay())
        self.e_map = TiltMap() if TiltMap is not None else None
        if self.e_map is not None:
            self.e_map.observe(self._picked, "picked")
            self.e_n.observe(lambda c: setattr(self.e_map, "sel", c["new"]), "value")
            self.e_show.observe(lambda c: setattr(self.e_map, "whole", c["new"] == "scan"), "value")
        self.e_az = W.FloatSlider(value=0, min=-90, max=90, step=1, description="direction of the cut (°)", readout_format=".0f",
                                  continuous_update=False, style=S, layout=_lay("420px"))
        self.e_auto = W.Checkbox(value=True, description="along the shortest reflections", indent=False)
        self.i_ew, self.s_ew = self._image(), W.HTML()
        for w in (self.m_kind, self.m_sel, self.m_gmax, self.m_cs, self.m_cw, self.m_s1, self.m_s2, self.m_i1, self.m_i2,
                  self.e_show, self.e_n, self.e_auto, self.m_twin):
            w.observe(self._ewald_changed, "value")
        self.e_az.observe(self._cut_moved, "value")
        for w in (self.m_kind, self.m_sel, self.w_mode):
            w.observe(self._which_fields, "value")
        for w in (self.m_centro, self.w_crystal, self.w_cif):
            w.observe(self._centro_hint, "value")
        b = W.HBox([self._button("count beams", self._count, self.s_fit, "calculator"),
                    self._button("scan thickness", self._scan, self.s_fit, "line-chart"),
                    self._button("fit here", self._run_fit, self.s_fit, "play", "primary"),
                    self._button("continue", lambda: self._run_fit(True), self.s_fit, "forward")])
        b_lc = W.HBox([self.m_lc, self.m_lce, self._button("L-curve", self._lcurve, self.s_fit, "line-chart")])
        self.pv3 = PotentialView(self._show, self._image())
        self.m_disc = W.Dropdown(options=[("measured tilts", "points"), ("interpolated, smooth", "smooth")], value="points",
                                 description="discs", style=S, layout=_lay())
        self.m_disc.observe(lambda _c: self._cmp is not None and self._maps(self._cmp, self.i_cmp), "value")
        self.p3 = PatternPanel(self._show, self._pattern_source,
                               [("measured", "data"), ("simulated (fit)", "fit"), ("weights of the fit", "weights")],
                               self.work_dir)
        self.box_layers = W.VBox([
            W.HTML("<small>The film is propagated layer by layer with all beams up to |g|. The maps of the uneven specimen and "
                   "the stacking are determined first, with the known structure; every start then uses this film. This "
                   "takes a few minutes the first time.</small>"),
            W.HBox([self.m_stack, self.m_layers, self.m_sym])])
        self._which_fields()
        self._centro_hint()
        from .manual import TAB3
        manual = W.Accordion(children=[W.HTML(TAB3)], selected_index=None)
        manual.set_title(0, "Instructions: what the buttons and parameters mean")
        return W.VBox([
            W.HTML("Strong beams are coupled exactly, weak beams through Bethe potentials (Wang &amp; De Graef 2016), so "
                   "that reflections of high order take part at little cost. Use this tab for tests; long fits with "
                   "many starts belong on the cluster (tab 4)."),
            W.HTML("<b>Which beams take part</b>"),
            W.HBox([W.VBox([self.m_kind, self.m_gmax, self.m_sel]),
                    W.VBox([self.m_cs, self.m_cw, self.m_i1, self.m_i2, self.m_s1, self.m_s2]),
                    W.VBox([self.e_show, self.e_n,
                            W.HBox([self.e_az, *self._arrows(self.e_az, -90, 90)]), self.e_auto,
                            self._button("show the Ewald sphere", self._ewald, self.s_ew, "globe", thread=False)]),
                    *([self.e_map] if self.e_map is not None else [])], layout=W.Layout(flex_flow="row wrap")),
            self.box_layers, self.s_ew, self.i_ew,
            W.HTML("<b>Model and fit</b>"),
            W.HBox([W.VBox([self.m_start, self.m_nstart, self.m_search, self.m_epochs, self.m_lr, self.m_loss, self.m_kin,
                            self.m_kinfix, self.m_gdata,
                            self.m_l1, self.m_flip, self.m_flipk, self.m_subset, self.m_subset_every]),
                    W.VBox([self.m_t, self.m_tkin, self.m_nodes, self.m_twin, self.m_method, self.m_abs, self.m_conv, self.m_convfit]),
                    W.VBox([self.m_scale, self.m_rel, self.m_floor, self.m_ft, self.m_fstep, self.m_bend, self.m_bg,
                            self.m_centro, self.s_centro])]),
            W.HTML("<small><b>several starts</b>: <i>independent</i> fits, the one with the lowest misfit is shown; or a "
                   "<i>particle swarm</i>: for the first 60 % of the epochs, every start is drawn again and again towards its "
                   "own best point and towards the best of three others; then they refine the best solutions and their "
                   "variants (other origin, reversed signs).</small>"),
            W.HBox([W.HTML("<b>Uneven specimen</b>: the beam moves over it during the scan &nbsp;"), self.m_ftilt,
                    self.m_fthick, self.m_ftwin, self.m_fbend]),
            W.HTML("<small>These quantities become smooth maps over the beam tilt (splines), fitted with the structure "
                   "factors. <b>bent in the beam</b>: start value of the rms spread of the orientation inside the beam, as a "
                   "vector (x y); the bending map needs it; seven times slower.</small>"),
            W.HTML("<small><b>kinematic weights</b>: share of the epochs (0 to 1) in which intensities with little multiple "
                   "scattering count more (1/C₂, after G. Kornilov); helps fits that start from random phases. While "
                   "the weights change, the misfit may rise; compare only its final values. "
                   "<b>convergence</b>: semi-angle of the illumination; 0 = parallel, otherwise four times slower.</small>"),
            W.HTML("<small><b>L1 weight</b>: adds the L1 norm of the potential in real space (its mean absolute "
                   "deviation from the median, relative to the rms potential expected from |U|) to the misfit. It favours "
                   "sharp peaks on a flat background and shrinks what the data do not demand. <b>L-curve</b>: continues the "
                   "present fit (or a new one) for every weight from the same state, plots misfit against L1, and takes the "
                   "weight at the corner (largest curvature); the fit then holds that solution, and the weight is entered "
                   "above, for 'continue' and for the cluster.</small>"),
            b, b_lc, self.s_fit, self.i_fit, self.i_stack, self.i_local, self.m_disc, self.i_cmp, self.p3.box,
            self.pv3.box, manual])

    def _which_fields(self, _=None):
        """Show only the settings that matter for this model and selection."""
        if self.w_mode.value != "film" and self.m_kind.value == "layers":
            self.m_kind.value = "beams"                                        # only films have layers to stack
        lay, three = self.m_kind.value == "layers", self.w_mode.value != "2d"
        sel = self.m_sel.value if self.m_sel.value != "auto" else "excitation" if three else "coupling"
        for w, on in ((self.m_cs, sel == "coupling"), (self.m_cw, sel == "coupling"), (self.m_s1, sel != "coupling"),
                      (self.m_s2, sel != "coupling"), (self.m_i1, sel == "data"), (self.m_i2, sel == "data")):
            w.layout.display = "" if on and not lay else "none"
        for w in (self.m_sel, self.m_nodes, self.m_twin, self.m_method, self.m_conv, self.m_convfit, self.m_kin, self.m_scale,
                  self.m_ft, self.m_ftwin):
            w.layout.display = "none" if lay else ""
        self.box_layers.layout.display = "" if lay else "none"

    def _arrows(self, slider, low=None, high=None):
        """Two small buttons that move a slider by one; with low, high it goes round (directions)."""
        out = []
        for d, icon, tip in ((-1, "caret-left", "one less"), (1, "caret-right", "one more")):
            b = W.Button(icon=icon, tooltip=tip, layout=W.Layout(width="34px"))

            def click(_, d=d):
                v = round(slider.value) + d
                if low is not None and not low <= v <= high:                     # a cut at 91 deg is the one at -89 deg
                    v += 180 if v < low else -180
                slider.value = min(max(v, slider.min), slider.max)
            b.on_click(click)
            out.append(b)
        return out

    def _cut_moved(self, _=None):
        if self._moving:
            return
        self._moving = True                                                    # chosen by hand: no longer automatic
        self.e_auto.value = False
        self._moving = False
        self._ewald_changed()

    _moving = False

    def _centro_hint(self, _=None):
        """Does the structure allow real structure factors?"""
        try:
            ok = cr.inversion_at_origin(self.frame(False).crystal)
        except Exception:  # noqa: BLE001
            self.s_centro.value = ""                                           # no structure yet
            return
        on = self.m_centro.value
        if ok:
            t = "" if on else "this crystal has one: ticking halves the number of unknowns"
        else:
            t = "this crystal has no inversion centre at the origin: " + ("remove the tick" if on else "leave this off")
        self.s_centro.value = f"<small style='color:{'#b00020' if on and not ok else '#555'}'>{t}</small>"

    def _tilts_changed(self):
        """Other data: their tilts in the map of tab 3."""
        t = self.inten.tilts if self.inten is not None else self.data.tilts if self.data is not None else None
        if t is None:
            return
        self.e_n.max = len(t) - 1                                              # cuts the value if necessary
        if self.e_map is not None:
            self.e_map.set_tilts(t)

    def _picked(self, c):
        """A click in the map selects this pattern."""
        i = int(c["new"][0])
        if not 0 <= i <= self.e_n.max:
            return
        moving, self._moving = self._moving, True                              # one new drawing, not two
        self.e_n.value, self.e_show.value = i, "one"
        self._moving = moving
        self._ewald_changed()

    def _ewald(self):
        """Ewald sphere from the side and from above, with the role of every reflection."""
        from .views import ewald_figure
        t = self.inten.tilts if self.inten is not None else self._need(self.data, "open data or intensities first").tilts
        n = self.e_n.value if self.e_show.value == "one" else None
        mo = self.options()[0]
        if mo.selection == "data" and self.inten is None:
            raise ValueError("the selection by measured intensity needs the intensities (tab 2)")
        from .views import shortest_direction
        if self.e_auto.value:
            az = shortest_direction(self.frame(), mo)
            moving, self._moving = self._moving, True
            self.e_az.value = round(az, 1)
            self._moving = moving
        else:
            az = self.e_az.value
        self._show(self.i_ew, ewald_figure(self.frame(), mo, t, n, self.inten, az))
        text = "The layer model couples all rods up to |g| exactly. " if mo.kind == "layers" else (
            "Shaded: distance from the Ewald sphere within which a reflection is strong (blue) or weak (orange)"
            + ("" if n is not None else ", for all tilts of the scan") + ". ") if mo.selection != "data" else (
            "Strong and weak follow the measured intensity; reflections that were not measured follow |s|. ")
        if n is not None:
            text += f"Beam tilt of this pattern: {t[n][0]:.1f}, {t[n][1]:.1f} mrad. "
        self._say(self.s_ew, text + ("" if self.inten is not None else
                                     "The recorded tilts are shown; they are calibrated in tab 2."))

    def _ewald_changed(self, _=None):
        if self.i_ew.layout.display == "none" or self._moving:
            return                                                             # not shown yet
        try:
            self._ewald()
        except Exception as e:  # noqa: BLE001
            self._say(self.s_ew, e, False)


    def options(self):
        from .fit import FitOptions
        from .model import ModelOptions
        e = self.inten.meta.get("energy_eV", 2e5) if self.inten is not None else \
            (self.data.energy_eV if self.data is not None else 2e5)
        m3 = self.inten.meta if self.inten is not None else {}
        three = bool(m3.get("frame")) or self.w_mode.value != "2d"
        field = tuple(n for n, b in (("tilt", self.m_ftilt), ("thickness", self.m_fthick), ("twins", self.m_ftwin),
                                     ("bend", self.m_fbend)) if b.value)
        bend = tuple(_floats(self.m_bend.value, 2)) if self.m_bend.value.strip() else ()
        if "bend" in field and not bend:
            raise ValueError("local bending needs a start value for 'bent in the beam', e.g. 15 -5")
        if "twins" in field and not self.m_twin.value:
            raise ValueError("a map of the twin share needs twin domains")
        rods, lay = bool(m3.get("rods")) or self.w_mode.value == "film", self.m_kind.value == "layers"
        if lay and not rods:
            raise ValueError("the layer model is for thin films: choose the lattice '3D, thin film (rods)' in tab 2")
        sel = self.m_sel.value if self.m_sel.value != "auto" else "excitation" if three else "coupling"
        mo = ModelOptions(kind=self.m_kind.value, i_strong=self.m_i1.value, i_weak=self.m_i2.value,
                          stacking=self.m_stack.value, max_layers=self.m_layers.value, symmetry=self.m_sym.value,
                          gmax_u=max(1.6, self.m_gmax.value), field=tuple(f for f in field if f != "twins") if lay else field, 
                          field_step=self.m_fstep.value, bend=bend, energy_eV=e,
                          gmax=self.m_gmax.value, selection=sel,
                          s_strong=self.m_s1.value, s_weak=self.m_s2.value, laue=three,
                          rods=rods, convergence=self.m_conv.value,
                          twins=(_vectors(self.m_twin.value, 3),) if self.m_twin.value else (),
                          chunk=64 if three else 128, c_strong=self.m_cs.value,
                          c_weak=self.m_cw.value, method=self.m_method.value, absorption=self.m_abs.value,
                          centro=self.m_centro.value, thickness_nodes=_floats(self.m_nodes.value))
        fo = FitOptions(epochs=self.m_epochs.value, lr=self.m_lr.value, scale=self.m_scale.value,
                        rel_error=self.m_rel.value, floor=self.m_floor.value, g_data=self.m_gdata.value,
                        start=self.m_start.value, frame_tilt=self.m_ft.value, refine_tilt_map="tilt" not in field,
                        refine_offset="tilt" not in field, refine_convergence=self.m_convfit.value and self.m_conv.value > 0,
                        kinematic_weight=self.m_kin.value, kinematic_fixed=self.m_kinfix.value, loss=self.m_loss.value,
                        background=self.m_bg.value, l1=max(self.m_l1.value, 0.0),
                        flip_every=max(self.m_flip.value, 0), flip_k=self.m_flipk.value,
                        subset=min(max(self.m_subset.value, 0.01), 1.0), subset_every=max(self.m_subset_every.value, 1),
                        thickness_from_data=self.m_tkin.value)
        return mo, fo

    def _fit_object(self):
        return self._make_fit()()

    def _make_fit(self):
        """Function (start, seed) -> fit with the settings of this tab."""
        import hashlib
        from dataclasses import asdict, replace as with_

        from .fit import make_fit
        fr, q, (mo, fo) = self.frame(), self._need(self.inten, "extract or load the intensities first (tab 2)"), self.options()
        t, film = self.m_t.value, {}
        if mo.kind == "layers":                                                 # the film is determined once
            h = hashlib.sha1(json.dumps([asdict(mo), t, fo.rel_error, fo.floor, fo.background, fr.to_dict(),
                                         fr.crystal.to_dict()], sort_keys=True).encode())
            h.update(q.I.tobytes() + q.tilts.tobytes())
            film = dict(film=os.path.join(self.work_dir, f"film_{h.hexdigest()[:12]}.npz"), progress=self.task.progress,
                        stop=self.task.stop)
        return lambda start=fo.start, seed=0: make_fit(fr, q, mo, with_(fo, start=start, seed=seed), t, **film)

    def _count(self):
        if self.m_kind.value == "layers":
            from .layers import LayerModel
            m = LayerModel(self.frame(), self._need(self.inten, "extract or load the intensities first (tab 2)").tilts,
                           self.options()[0])
            return self._say(self.s_fit, f"{len(m.hk)} rods, all coupled exactly; {len(m.uhkl)} independent structure "
                                         f"factors; layers of {m.layer.d:.2f} Å, {m.layer.n} lateral positions; device {m.dev}")
        f = self._fit_object()
        m = f.model
        n = [(a >= 0).sum(1) for a in (m.strong, m.weak)]
        self._say(self.s_fit, f"{n[0].mean():.0f} strong (at most {n[0].max()}) and {n[1].mean():.0f} weak beams per "
                              f"pattern; {len(m.uhkl)} structure factors, {f.n_obs} intensities; device {m.dev}")

    def _scan(self):
        from .fit import thickness_scan
        q = self._need(self.inten, "extract or load the intensities first (tab 2)")
        mo, fo = self.options()
        if mo.kind == "layers":
            raise ValueError("the layer model finds the thickness by itself (press 'fit here')")
        mo.thickness_nodes = ()
        t = np.geomspace(40, 2000, 45)
        v, R = thickness_scan(self.frame(), q, mo, fo, t, progress=self.task.progress)
        from matplotlib.figure import Figure
        f = Figure(figsize=(8, 3), layout="constrained")
        a = f.subplots()
        a.semilogx(v / 10, 100 * R, color=BLUE, lw=2)
        a.set(xlabel="thickness (nm)", ylabel="R (%)", title="Known structure against thickness")
        self._show(self.i_fit, f)
        self.m_t.value = float(round(v[R.argmin()], 1))
        self._say(self.s_fit, f"best single thickness {v[R.argmin()] / 10:.1f} nm (R = {100 * R.min():.0f} %)")

    def _run_fit(self, cont=False):
        n, many = self.m_nstart.value, []
        if (not cont or self.fit is None) and n > 1:
            if self.m_start.value in ("structure", "patterson"):
                raise ValueError("several starts differ in their random numbers: choose random phases, or the known "
                                 "structure disturbed")
            from .search import run_many
            many = run_many(self._make_fit(), [(f"start {k + 1}", self.m_start.value, k, True) for k in range(n)],
                            self.m_epochs.value, self.m_search.value == "swarm", self.task.progress, self.task.stop)
            f = self.fit = many[0][1]
            for name, g in many:
                self.log(f"{name}: misfit {g.final:.3f}, correlation with the structure model {g.result()['cc']:.3f}")
        else:
            if not cont or self.fit is None:
                self.fit = self._fit_object()
            f = self.fit
            if cont:
                f.o.epochs = f.epoch + self.m_epochs.value
            f.o.l1 = max(self.m_l1.value, 0.0)
            f.run(progress=lambda q, t: self.task.progress(q, t), stop=self.task.stop, every=2)
        self._fit_shown(f, many, n)

    def _lcurve(self):
        """L-curve of the L1 weight from the present fit (or a new one, fitted first without L1)."""
        from .potential import l_curve, l_curve_figure
        lam = _floats(self.m_lc.value)
        if len(lam) < 3 or min(lam) < 0:
            raise ValueError("the L-curve needs at least three weights >= 0, e.g. 0 0.1 0.3 1 3 10 30")
        f, fresh = self.fit, self.fit is None
        if fresh:
            f = self.fit = self._fit_object()
            f.o.l1 = 0.0
            f.run(progress=lambda q, t: self.task.progress(.3 * q, "fit without L1: " + t), stop=self.task.stop, every=2)
        lc = l_curve(f, lam, self.m_lce.value, lambda q, t: self.task.progress(.3 + .7 * q if fresh else q, t),
                     self.task.stop)
        self.m_l1.value = float(lc["lam"][lc["best"]])
        for w, c, p, r in zip(lc["lam"], lc["misfit"], lc["penalty"], lc["R"]):
            self.log(f"L-curve: weight {w:g}: misfit {c:.4f}, L1 {p:.4f}, R {100 * r:.2f} %")
        self._fit_shown(f, [], 1)
        self._show(self.i_stack, l_curve_figure(lc))
        self._say(self.s_fit, f"L-curve: corner at L1 weight {self.m_l1.value:g} (entered above); the fit holds this "
                              f"solution: misfit {lc['misfit'][lc['best']]:.3f}, R {100 * lc['R'][lc['best']]:.1f} %")

    def _fit_shown(self, f, many, n):
        for t in getattr(f, "notes", []):
            self.log("film: " + t)
        p = os.path.join(self.work_dir, "fit.npz")
        f.save(p)
        z = load_npz(p)
        r = dict(name=many[0][0] if many else "fit", z=z, meta=json.loads(str(z["meta"])))
        self._show(self.i_fit, jb.figure([r] + [dict(name=m, z=dict(history=np.array(g.history))) for m, g in many[1:]],
                                         f.frame))
        self.i_stack.layout.display = "none"
        if "stacks" in z:
            self._show(self.i_stack, stack_figure(z))
        self._say(self.s_fit, (f"best of {n}: {many[0][0]}; " if many else "") + f"epoch {f.epoch}: misfit {f.history[-1][0]:.3f}, R {100 * f.history[-1][1]:.1f} %, mean "
                              f"thickness {f.history[-1][2] / 10:.1f} nm" + (
                                  f", convergence {r['meta']['convergence']:.2f} mrad" if f.model.opt.convergence else "")
                              + f"; correlation with the structure model {r['meta']['cc']:.3f}")
        if f.model.opt.field:
            g = local_figure(f.model.tilts, f.result())
            if g is not None:
                self._show(self.i_local, g)
        M = np.nan_to_num(f.on_data())
        self._cmp = M
        self._maps(M, self.i_cmp)
        try:
            self.pv3.set(r["z"]["u_aligned"], r["z"]["hkl"], f.frame, f.model.opt.energy_eV, r["z"]["u_model"])
        except Exception as e:  # noqa: BLE001
            self.log(f"3D view of the potential: {e}")

    # ================================================================== 4 cluster
    def _tab_hpc(self):
        d = jb.SLURM_DEFAULTS
        self.h_name = _text("larbed_" + time.strftime("%Y%m%d"), "job name")
        self.h_src = W.Dropdown(options=[("raw data, pulled from NOMAD by the cluster", "raw"),
                                         ("intensities extracted here (tab 2)", "npz")], value="raw",
                                description="input", style=S, layout=_lay("460px"))
        self.h_epochs = _int(1500, "epochs")
        self.h_seeds = _int(8, "starts")
        self.h_patt = W.Checkbox(value=True, description="plus one start with zero phases", indent=False)
        self.h_struct = W.Checkbox(value=True, description="plus one start from the known structure", indent=False)
        self.h_trip = W.Checkbox(value=True, description="first start three-beam phases, second near 0, others random",
                                 indent=False)
        self.h_time, self.h_par = _text(d["time_fit"], "time per fit"), _int(d["max_parallel"], "fits at the same time")
        self.h_clean = W.Checkbox(value=True, description="free the space on the cluster afterwards", indent=False)
        self.h_token = W.Password(description="token for the cluster", style=S, layout=_lay(),
                                  placeholder="automatic")
        self.s_owner = W.HTML()
        self.s_stage, self.h_cmd = W.HTML(), W.Textarea(layout=W.Layout(width="98%", height="70px", display="none"))
        stage = self._button("1. store the job in NOMAD", self._stage, self.s_stage, task=self.task_hpc, icon="cloud-upload", style="primary", width="260px")
        self.h_lib = W.VBox(self._ssh_library())
        # where the results go (emingest.target) and where the job runs (emingest.hpc): the blocks shared by the
        # dashboards; their settings (never tokens or passwords) are remembered in the browser
        from emingest.hpc import HpcPanel
        from emingest.target import ResultTarget
        from .submit import Cluster
        self.target = ResultTarget(self.source, store=self.store, app="fitlarbed", what="fit of the LARBED data",
                                   work_dir=self.work_dir, default_folder="hpc_jobs",
                                   folder_hint="folder of the cluster jobs in the project (default hpc_jobs)",
                                   base_hint="base name of the job (default larbed_<date>)",
                                   codes={"exp": "LARBED", "meas": "Fit", "version": ""})
        self.target.on_target.append(self._target_changed)
        self._target_changed(self.target)
        t = self.target
        for w in [t.w_naming, t.w_base, *t.w_nc.values()]:
            w.observe(lambda _c: setattr(self.h_name, "value", self._job_name_from_target()), names="value")
        self.hpc = HpcPanel(
            app="fitlarbed", store=self.store, cluster_cls=Cluster, server_mode=self.server_mode, secure=self.secure,
            allowed_hosts=self.allowed_hosts, trusted=self.trusted, work_dir=self.work_dir,
            runner=lambda go: self.task_hpc.run(go, lambda e: self._say(self.s_ssh, e, False)), log=self.log,
            ssh_host_env="FITLARBED_SSH_HOST",
            slurm_defaults={"partition": d["partition"], "gres": d["gres"], "account": "", "modules": "",
                            "venv": d["venv"], "email": ""},
            job_name=lambda: self.h_name.value.strip(),
            actions={"submit": self._submit, "status": self._status, "cancel": self._cancel, "clean": self._clean,
                     "logout": self._logout},
            galaxy_inputs=self._galaxy_inputs, on_galaxy_results=self._galaxy_results, lib=self.h_lib,
            labels={"submit": "2. log in and submit"})
        h = self.hpc
        self.h_part, self.h_gres, self.h_acc = h.w_slurm["partition"], h.w_slurm["gres"], h.w_slurm["account"]
        self.h_mod, self.h_venv, self.h_mail = h.w_slurm["modules"], h.w_slurm["venv"], h.w_slurm["email"]
        self.h_host, self.h_user, self.h_pass, self.h_code = h.w_host, h.w_user, h.w_pass, h.w_code
        self.h_trust, self.s_ssh, self.h_out, self.h_cmd = h.w_trust, h.w_msg, h.w_out, h.w_cmd
        sec = lambda t: W.HTML(f"<b style='font-size:14px'>{t}</b>")  # noqa: E731
        return W.VBox([
            W.HTML("The job (settings and code) is stored in the NOMAD project of the results (below). The cluster "
                   "pulls it and the raw data through the NOMAD API, extracts the intensities, runs one fit per GPU "
                   "and writes the results back to <code>&lt;folder&gt;/&lt;job&gt;/results</code>."),
            sec("Where the results go"), self.target.box,
            sec("Where the job runs"), self.hpc.settings_box,
            sec("The job"),
            W.HBox([W.VBox([self.h_name, self.h_src, self.h_epochs, self.h_seeds, self.h_trip, self.h_search,
                            self.h_patt, self.h_struct]),
                    W.VBox([self.h_time, self.h_par, self.h_token, self.h_clean])]), self.s_owner,
            W.HTML("<small><b>token for the cluster</b>: leave empty to have one made. If your NOMAD does not allow that: "
                   "NOMAD profile menu &gt; Settings &gt; Tokens, new token with the scopes uploads:read and "
                   "uploads:write, and paste it here. It becomes part of the start script only.</small>"),
            W.HTML("<small><b>particle swarm</b>: the fits of the job exchange their best structure factors through the job "
                   "folder while they run. Only fits that run at the same time inform each other, so set <i>fits at the same "
                   "time</i> as high as your cluster allows. The start from the known structure never takes part.</small>"),
            W.HTML("<small><b>free the space on the cluster afterwards</b>: when all fits are finished, every result is read back from "
                   "NOMAD and compared. Only if all are identical, the raw data and the results are deleted on the cluster. Settings "
                   "and logs stay, and so do raw data that another job still needs. <i>delete data of the job</i> below does the "
                   "same for a job that is already finished.</small>"),
            stage, self.s_stage,
            sec("Start it"), self.hpc.run_box])

    def _job_name_from_target(self):
        t = self.target
        if not t.w_naming.value and not t.base:
            return "larbed_" + time.strftime("%Y%m%d")
        return t.file_name("") if t.w_naming.value else t.base

    def _readme_job(self, c):
        """README.md of the job folder in NOMAD (if chosen in the results block and the folder has none)."""
        t = self.target
        folder = f"{self._jobs_folder()}/{c['name']}"
        if not t.w_readme.value or t.readme_exists(folder):
            return
        par = [("epochs", self.h_epochs.value), ("starts", self.h_seeds.value),
               ("first start three-beam phases", self.h_trip.value),
               ("search", self.h_search.value), ("input", self.h_src.value), ("crystal", self.w_crystal.value)]
        inputs = [(f"NOMAD {self.source.url} upload {u}: {p}", "LARBED scan") for u, p in self.sources if u] or \
                 [("intensities extracted in the dashboard (intensities.npz)", "")]
        text = t.readme(f"fitLARBED job {c['name']}: structure factors from rocking-beam electron diffraction",
                        "the cluster writes the fits and the report to results/", inputs=inputs, parameters=par,
                        software=f"fitLARBED {__version__}", files=[("results/", "fits, report, structure factors")],
                        exp="LARBED", meas="Fit")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "README.md")
            with open(p, "w", encoding="utf-8") as fh:
                fh.write(text)
            self.client().upload([p], self._target(), folder)

    def _galaxy_inputs(self):
        """Files of the job for Galaxy: the job folder (zip, after 'store the job') and the raw data in NOMAD."""
        out = []
        if self.cfg is not None:
            d = os.path.join(self.work_dir, "jobs", self.cfg["name"])
            if os.path.isdir(d):
                z = shutil.make_archive(d, "zip", d)
                out.append({"name": os.path.basename(z), "path": z})
        if self.source.connected:
            out += [{"name": p.rsplit("/", 1)[-1], "nomad": (self.source.client, u, p)} for u, p in self.sources if u]
        return out

    def _galaxy_results(self, paths):
        """Outputs of the Galaxy job: into the job folder of the results."""
        name = self.h_name.value.strip() or "galaxy"
        r = self.client().upload(paths, self._target(), f"{self._jobs_folder()}/{name}/results")
        self._say(self.hpc.w_gmsg, f"{len(paths)} result file(s) of Galaxy stored in {r['folder']} of project "
                                   f"{r['upload_id']}")

    def _owner_defaults(self):
        """Account, user name and e-mail of tab 4 from the owner of the NOMAD project, where nothing was entered."""
        key = (self.w_url.value, self.w_token.value, self.w_upload.value.strip())
        if not key[2] or key == getattr(self, "_owner_key", None):
            return
        self._owner_key = key

        def ask():
            try:
                o = NomadClient(key[0], key[1], timeout=20).owner(key[2])
            except Exception:  # noqa: BLE001
                self._owner_key, self.s_owner.value = None, ""                    # only a convenience: no message
                return
            old, self._owner = getattr(self, "_owner", {}), dict(account=o["username"], user=o["username"], mail=o["email"])
            for k, w in (("account", self.h_acc), ("user", self.h_user), ("mail", self.h_mail)):
                if not w.value.strip() or w.value == old.get(k):                 # never over something entered by hand
                    w.value = self._owner[k]
            self._say(self.s_owner, f"Account, user name{' and e-mail' if o['email'] else ''} are those of "
                                    f"{o['name'] or o['username'] or 'the owner'}, the owner of the NOMAD project"
                                    + ("" if o["email"] else " (NOMAD shows the e-mail address only to the owner)")
                                    + ". Change them if your cluster uses others; without an account of your own there, leave "
                                      "'account' empty.")
        self._owner_thread = threading.Thread(target=ask, daemon=True)
        self._owner_thread.start()

    def _ssh_library(self):
        """Nothing if the SSH library is there; else a note, and a button that installs it (own computer only)."""
        from .submit import has_ssh
        if has_ssh():
            return []
        t = ("<b style='color:#b00020'>The Python package 'paramiko' (SSH) is missing here</b>; it is needed for the direct "
             "login. ")
        if self.server_mode:
            return [W.HTML(t + "Please ask the administrators of this NOMAD installation to install it, or use the command "
                               "below.")]
        self.s_lib = W.HTML()
        return [W.HTML(t + "Install it with this button, or use the command below."),
                self._button("install paramiko", self._install_ssh, self.s_lib, task=self.task_hpc, icon="download", style="warning"), self.s_lib]

    def _install_ssh(self):
        from .submit import install_ssh
        self.task_hpc.progress(.3, "installing paramiko")
        install_ssh(self.log)
        self._say(self.s_lib, "installed; you can log in now")
        self.h_lib.children = [self.s_lib]

    def job_config(self):
        raw = self.h_src.value == "raw"
        if raw and self.target.other and (self.target.url or "").rstrip("/") != (self.source.url or "").rstrip("/"):
            raise ValueError("the results go to another NOMAD than the data: the cluster cannot pull the raw data from "
                             "there with the token of the results. Choose input 'intensities extracted here', or the "
                             "same NOMAD for the results (tab 4)")
        mo, fo = self.options()
        fo.epochs = self.h_epochs.value
        runs = [dict(start="triplet_first" if self.h_trip.value else "kinematic", seed=k)
                for k in range(max(0, self.h_seeds.value))]
        if self.h_patt.value:
            runs.append(dict(start="patterson", seed=0))
        if self.h_struct.value:
            runs.append(dict(start="structure", seed=0))
        if not runs:
            raise ValueError("at least one start is needed")
        search = self.h_search.value
        if search == "swarm" and min(sum(r["start"] != "structure" for r in runs), self.h_par.value) < 2:
            search = "many"
            self.log("no particle swarm: it needs several starts without the known structure, and at least two fits at the "
                     "same time; the fits of this job are independent")
        if raw and (not self.sources or any(not u for u, _ in self.sources)):
            raise ValueError("open the data from NOMAD (tab 1), or send the intensities extracted here")
        if not raw:
            self._need(self.inten, "extract the intensities first (tab 2)")
        name = self.h_name.value.strip()
        fr = self.frame()
        sl = dict(partition=self.h_part.value.strip(), gres=self.h_gres.value.strip(), account=self.h_acc.value.strip(),
                  time_fit=self.h_time.value.strip(), max_parallel=self.h_par.value, modules=self.h_mod.value.strip(),
                  venv=self.h_venv.value.strip(), email=self.h_mail.value.strip())
        s = self.settings()
        three = raw and self.w_mode.value != "2d"
        if raw and not three and self.state is not None:                    # what was found here is used on the cluster, too
            s.beam = tuple(self.state.centres.mean(0))
            s.basis = tuple(map(tuple, self.state.basis))
        return jb.make_config(name, fr.crystal, fr.zone, fr.gx, self.m_t.value, mo, fo, runs, search=search, cleanup=self.h_clean.value,
                              data=dict(files=[dict(upload_id=u, path=p) for u, p in self.sources]) if raw else None,
                              extraction=s if raw else None, intensities=None if raw else "intensities.npz", slurm=sl,
                              extraction3d=self.settings3d() if three else None,
                              frame=self.inten.meta.get("frame") if self.inten is not None and not raw else None,
                              nomad=dict(api=self._cluster_api(), upload_id=self._target(),
                                         folder=f"{self._jobs_folder()}/{name}"))

    def _cluster_api(self):
        """API address of the NOMAD of the results as the cluster must use it.  Inside NOMAD the dashboard reaches the
        API at an address inside the server (e.g. http://localhost:8000/api/v1), which the cluster cannot reach: then
        the public address of this NOMAD (as the browser sees it, or FITLARBED_NOMAD_PUBLIC_API)."""
        from urllib.parse import urlsplit
        url = self.client().url.rstrip("/")
        env = os.environ.get("FITLARBED_NOMAD_PUBLIC_API", "").rstrip("/")
        cl = getattr(getattr(self, "source", None), "client", None)
        pub = (getattr(cl, "public_url", None) or "").rstrip("/")
        if pub.startswith("http://") and getattr(self, "secure", False):          # page loaded through https: the
            pub = "https://" + pub[len("http://"):]                               # proxy did not say so
        if pub and cl is not None and str(cl.url).rstrip("/") == url:
            return pub                                                         # "this NOMAD"
        host = (urlsplit(url).hostname or "").lower()
        internal = host in ("localhost", "127.0.0.1", "::1") or host.startswith(("127.", "10.", "192.168.")) or \
            "." not in host
        if internal:
            if env or pub:
                return env or pub
            self.log(f"warning: the cluster may not reach {url} (an address of this computer or network); if the job "
                     "cannot connect, set FITLARBED_NOMAD_PUBLIC_API to the public API address of this NOMAD")
        return url

    def _stage(self):
        c = self.job_config()
        d = os.path.join(self.work_dir, "jobs", c["name"])
        jb.export(d, c, self.inten if c["intensities"] else None)
        cl = self.client()
        if not cl.token:
            raise ValueError("a NOMAD login or app token is needed to store the job (tab 1)")
        self.staged = jb.stage(d, c, cl.url, cl.token, host=self.h_host.value.strip() or "hpc",
                               progress=lambda a, b: self.task_hpc.progress(a / b, "storing the job in NOMAD"), log=self.log,
                               job_token=self.h_token.value, cluster_url=c["nomad"]["api"])
        self.cfg = c
        self.h_cmd.value, self.h_cmd.layout.display = self.staged["command"], ""
        self.r_job.value = c["name"]
        self._readme_job(c)
        self._say(self.s_stage, f"stored in {self._jobs_folder()}/{c['name']} ({self.staged['files']} files). The cluster uses "
                                f"{self.staged['token_kind']}, valid " + (
                                    "until the date set in NOMAD" if self.staged["token_days"] is None else
                                    f"for {self.staged['token_days']:.0f} days"))

    def _login(self):
        """The SSH session of the HPC block (logs in if needed)."""
        self.cluster = self.hpc.login()
        return self.cluster

    def _submit(self):
        if self.staged is None or self.cfg["name"] != self.h_name.value.strip():
            raise ValueError("store the job in NOMAD first (button 1)")
        c = self._login()
        lines = []

        def line(t):
            lines.append(t)
            self.h_out.value = "\n".join(lines[-200:])
            self.task_hpc.progress(min(.95, .1 + len(lines) / 60), t[:80])
        c.start(self.staged["script"], self.cfg["name"], line, self.task_hpc.stop)
        self._say(self.s_ssh, f"submitted on {c.host}; the results appear in tab 5")

    def _status(self):
        self.h_out.value = self._login().status(self.h_name.value.strip())
        self._say(self.s_ssh, "updated " + time.strftime("%H:%M:%S"))

    def _cancel(self):
        self._say(self.s_ssh, self._login().cancel(self.h_name.value.strip()) or "no jobs to cancel")

    def _clean(self):
        c = self._login()
        self.task_hpc.progress(.3, "comparing the results with those in NOMAD")
        self.h_out.value = out = c.clean(self.h_name.value.strip())
        last = out.strip().splitlines()[-1] if out.strip() else "no answer"
        self._say(self.s_ssh, last, "nothing was deleted" not in last)

    def _logout(self):
        self.hpc.logout()
        self.cluster = None

    # ================================================================== 5 results
    def _tab_results(self):
        self.r_job = W.Combobox(description="job", style=S, layout=_lay("420px"), ensure_option=False)
        self.s_res, self.i_res, self.r_table = W.HTML(), self._image(), W.HTML()
        self.pv5 = PotentialView(self._show, self._image())
        self.r_save = W.HTML()
        return W.VBox([W.HTML("Results of cluster jobs in the NOMAD project of tab 1. The fit with the lowest misfit is "
                              "shown; no reference structure is needed for this choice."),
                       W.HBox([self.r_job, self._button("find jobs", self._jobs, self.s_res, task=self.task_res, icon="list", width="130px"),
                               self._button("show / refresh", self._results, self.s_res, task=self.task_res, icon="refresh", style="primary",
                                            width="160px")]), self.s_res, self.i_res, self.r_table, self.pv5.box])

    def _jobs(self):
        j = [n for n, f, _ in self.client().listdir(self._target(), self._jobs_folder()) if not f]
        self.r_job.options = j
        if j and not self.r_job.value:
            self.r_job.value = j[-1]
        self._say(self.s_res, f"{len(j)} job(s)")

    def _potential_of_job(self, cl, up, base, s):
        """3D view of the best fit of a job (structure_factors.csv; frame and crystal from summary.json, or from tab 1
        for reports of older versions)."""
        import csv
        with open(cl.download(up, base + "/structure_factors.csv", self.work_dir), newline="") as h:
            rows = list(csv.DictReader(h))
        hkl = np.array([[int(r["h"]), int(r["k"]), int(r["l"])] for r in rows])
        u = np.array([float(r["Re_U"]) + 1j * float(r["Im_U"]) for r in rows])
        um = np.array([float(r["Re_U_structure"]) + 1j * float(r["Im_U_structure"]) for r in rows])
        if s.get("frame") and s.get("crystal"):
            fr = cr.Frame.from_dict(cr.Crystal.from_dict(s["crystal"]), s["frame"])
        else:
            fr = self.frame()
        self.pv5.set(u, hkl, fr, float(s.get("energy_eV", 2e5)), um)

    def _results(self):
        cl, up, name = self.client(), self._target(), self.r_job.value.strip()
        if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
            raise ValueError("choose a job")
        base = f"{self._jobs_folder()}/{name}/results"
        rows, final = [], False
        try:
            top = {n for n, f, _ in cl.listdir(up, base)}
        except NomadError:
            top = set()
        if "summary.json" in top:
            p = cl.download(up, base + "/summary.json", self.work_dir)
            with open(p) as h:
                s = json.load(h)
            rows, final = [dict(r, name=r["run"]) for r in s["runs"]], True
            with open(cl.download(up, base + "/report.png", self.work_dir), "rb") as h:
                self.i_res.value = h.read()
            self.i_res.layout.display = ""
            try:
                self._potential_of_job(cl, up, base, s)
            except Exception as e:  # noqa: BLE001
                self.log(f"3D view of the potential: {e}")
        elif "runs" in top:
            for n, f, _ in cl.listdir(up, base + "/runs"):
                if not f:
                    try:
                        with open(cl.download(up, f"{base}/runs/{n}/status.json", self.work_dir)) as h:
                            rows.append(dict(json.load(h), name=n))
                    except NomadError:
                        pass
        if not rows:
            self._say(self.s_res, "intensities extracted, fits not reported yet" if "intensities.npz" in top else
                      "no results yet")
            return
        rows.sort(key=lambda r: r["chi2"])
        cells = "".join("<tr>" + "".join(f"<td style='padding:2px 12px'>{html.escape(str(x))}</td>" for x in (
            r["name"], f"{r['epoch'] if 'epoch' in r else r['epochs']}", f"{r['chi2']:.3f}", f"{100 * r['R']:.1f} %",
            f"{r['thickness'] / 10:.1f} nm", f"{r.get('cc_model', r.get('cc', 0)):.3f}")) + "</tr>" for r in rows)
        self.r_table.value = ("<table><tr><th>start</th><th>epochs</th><th>misfit</th><th>R</th><th>thickness</th>"
                              f"<th>correlation with model</th></tr>{cells}</table>")
        self._say(self.s_res, f"{len(rows)} fits, " + (f"report complete; structure factors: {base}/structure_factors.csv"
                                                      if final else "still running"))

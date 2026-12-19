# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Clickable map of the beam tilts: shows which pattern is selected, or all of them, and selects one by a click."""
from __future__ import annotations

import numpy as np

try:
    import ipyvue
    import traitlets
except ImportError:                                                            # Jupyter without solara: number field only
    ipyvue = None

BLUE, MARK = "#257de0", "#d6246e"

TEMPLATE = """
<template>
  <div style="width: 320px; font-family: sans-serif">
    <svg ref="s" viewBox="0 0 320 320" width="320" height="320" style="cursor: crosshair; touch-action: none; user-select: none"
         @pointerdown="down" @pointermove="move" @pointerup="up" @pointerleave="over = -1">
      <rect x="44" y="8" width="268" height="268" fill="white" stroke="#333" stroke-width="1"></rect>
      <g v-for="t in xt" :key="'x' + t.v"><line :x1="t.p" :x2="t.p" y1="276" y2="280" stroke="#333"></line>
        <text :x="t.p" y="292" text-anchor="middle" font-size="10.5" fill="#333">{{ t.v }}</text></g>
      <g v-for="t in yt" :key="'y' + t.v"><line :y1="t.p" :y2="t.p" x1="40" x2="44" stroke="#333"></line>
        <text x="37" :y="t.p + 3.5" text-anchor="end" font-size="10.5" fill="#333">{{ t.v }}</text></g>
      <text x="178" y="310" text-anchor="middle" font-size="11.5" fill="#333">beam tilt x (mrad)</text>
      <text transform="translate(11,142) rotate(-90)" text-anchor="middle" font-size="11.5" fill="#333">beam tilt y (mrad)</text>
      <path :d="dots" :stroke="whole ? mark : blue" :stroke-width="2 * r" stroke-linecap="round" fill="none"></path>
      <circle v-if="over >= 0 && pts[over]" :cx="pts[over][0]" :cy="pts[over][1]" :r="r + 3" fill="none" stroke="#333"></circle>
      <g v-if="!whole && pts[sel]">
        <circle :cx="pts[sel][0]" :cy="pts[sel][1]" :r="r + 5" fill="none" :stroke="mark" stroke-width="1.5"></circle>
        <circle :cx="pts[sel][0]" :cy="pts[sel][1]" :r="r + 2" :fill="mark" stroke="white" stroke-width="0.8"></circle>
      </g>
    </svg>
    <div style="font-size: 12px; color: #555; padding-left: 44px; min-height: 18px">{{ note }}</div>
  </div>
</template>
<script>
module.exports = {
  data: function () { return { over: -1, drag: false } },
  computed: {
    dots: function () { return this.pts.map(function (p) { return "M" + p[0] + " " + p[1] + "h0" }).join("") },
    note: function () {
      var i = this.over >= 0 ? this.over : (this.whole ? -1 : this.sel)
      if (i < 0 || !this.tilts[i]) { return this.pts.length + " patterns; click on one to select it" }
      return "pattern " + i + ": " + this.tilts[i][0].toFixed(1) + ", " + this.tilts[i][1].toFixed(1) + " mrad"
    }
  },
  methods: {
    near: function (e) {
      var b = this.$refs.s.getBoundingClientRect(), k = 320 / b.width
      var x = (e.clientX - b.left) * k, y = (e.clientY - b.top) * k, best = -1, d = 1e9
      for (var i = 0; i < this.pts.length; i++) {
        var q = Math.pow(this.pts[i][0] - x, 2) + Math.pow(this.pts[i][1] - y, 2)
        if (q < d) { d = q; best = i }
      }
      return d < 900 ? best : -1
    },
    down: function (e) { this.drag = true; this.over = this.near(e) },
    move: function (e) { this.over = this.near(e) },
    up: function (e) {
      var i = this.near(e)
      if (this.drag && i >= 0) { this.picked = [i, this.picked[1] + 1] }
      this.drag = false
    }
  }
}
</script>
"""


def _ticks(lo, hi, n=5):
    raw = (hi - lo) / n
    e = 10.0 ** np.floor(np.log10(raw))
    step = e * min((1, 2, 5, 10), key=lambda f: abs(f * e - raw))
    return np.arange(np.ceil(lo / step), np.floor(hi / step) + 1) * step


if ipyvue is not None:
    class TiltMap(ipyvue.VueTemplate):
        template = traitlets.Unicode(TEMPLATE).tag(sync=True)
        tilts = traitlets.List().tag(sync=True)                                # mrad
        pts = traitlets.List().tag(sync=True)                                  # places in the drawing
        xt, yt = traitlets.List().tag(sync=True), traitlets.List().tag(sync=True)
        r = traitlets.Float(2.0).tag(sync=True)
        sel = traitlets.Int(0).tag(sync=True)
        whole = traitlets.Bool(True).tag(sync=True)
        picked = traitlets.List([-1, 0]).tag(sync=True)                        # written by a click: [pattern, counter]
        blue, mark = traitlets.Unicode(BLUE).tag(sync=True), traitlets.Unicode(MARK).tag(sync=True)

        def set_tilts(self, t):
            t = np.atleast_2d(np.asarray(t, float))
            mid, half = (t.max(0) + t.min(0)) / 2, max(float(np.ptp(t, axis=0).max()) * .54, 1e-3)
            px = lambda x: 44 + 268 * (x - mid[0] + half) / (2 * half)
            py = lambda y: 276 - 268 * (y - mid[1] + half) / (2 * half)
            lab = lambda v: f"{v:g}".replace("-", "−")
            with self.hold_sync():
                self.tilts = t.round(2).tolist()
                self.pts = np.c_[px(t[:, 0]), py(t[:, 1])].round(1).tolist()
                self.xt = [dict(v=lab(v), p=round(float(px(v)), 1)) for v in _ticks(mid[0] - half, mid[0] + half)]
                self.yt = [dict(v=lab(v), p=round(float(py(v)), 1)) for v in _ticks(mid[1] - half, mid[1] + half)]
                self.r = float(np.clip(268 / np.sqrt(len(t)) * .28, 1.2, 5))
else:
    TiltMap = None

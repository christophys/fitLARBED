"""Figure docs/results.png from the fits of examples/ (paths of the original runs)."""
import json

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from fitlarbed import crystal as cr

G, M = "/home/claude/work2/ga/", "/home/claude/work2/mgo/v2_"
B, O, K = "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": K,
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.labelcolor": "#666666"})
f, ax = plt.subplots(1, 3, figsize=(14.5, 4.5), layout="constrained")
T, n = [300, 1800, 3600, 7200], {300: "", 1800: "", 3600: "B_", 7200: "B_"}
R = lambda t, m, k: 100 * json.load(open(f"{G}{n[t]}{t}_{m}_static_0_0.json"))["shells"][k]["R"]
truth = cr.ga2o3()
x = np.arange(4)
for a, k, sh in ((ax[0], 2, "0.5–0.7"), (ax[1], 3, "0.7–1.0")):
    st = []
    for t in T:
        z = np.load(f"{G}{n[t]}{t}_weak_static_0_0.npz")
        g = np.linalg.norm(truth.g(z["hkl"]), axis=1)
        lo, hi = map(float, sh.split("–"))
        m = (g > lo) & (g <= hi)
        u = truth.scaled(t / 273).ug(z["hkl"], 2e5)
        st.append(100 * abs(z["u_start"] - u)[m].sum() / abs(u)[m].sum())
    top = 120
    a.plot(x, np.minimum(st, top * .97), "s:", color=K, ms=7, label="start (static crystal)")
    for i, v in enumerate(st):
        if v > top:
            a.annotate(f"{v:.0f} %", (i, top * .97), xytext=(0, -20), textcoords="offset points", ha="center", color="#666666")
    a.plot(x, [R(t, "old", k) for t in T], "D-", color=O, lw=2, ms=8, mec="w", label="strong beams only (|g| ≤ 0.8)")
    a.plot(x, [R(t, "weak", k) for t in T], "o-", color=B, lw=2, ms=9, mec="w", label="strong + weak beams (|g| ≤ 1.6)")
    a.set(xticks=x, xticklabels=T, xlabel="vibration amplitude, as at temperature (K)", ylim=(0, top), ylabel="error of U (%)")
    a.set_title(f"β-Ga₂O₃, {sh} 1/Å", loc="left", fontweight="bold")
    a.grid(axis="y", color="#efefef")
ax[0].legend(frameon=False, fontsize=9, loc="upper left")
a, c = ax[2], cr.mgo()
for s, col, mk in ((0, B, "o"), (1, O, "D")):
    z = np.load(f"{M}pert_{s}.npz")
    q = np.linalg.norm(c.g(z["hkl"]), axis=1) < 3
    th = z["u_model"].real[q] * 1e3
    if s == 0:
        a.plot([1, 80], [1, 80], color=K, lw=1)
        s0 = np.random.default_rng(0).uniform(.6, 1.4, len(z["hkl"]))[q]
        a.loglog(th, th * s0, "x", color=K, ms=6, label="start: theory ± 40 % at random")
    a.loglog(th, z["u_aligned"].real[q] * 1e3, mk, color=col, ms=7 if s == 0 else 5, mec="w", label=f"fit from start {s + 1}")
a.set(xlabel="|U| of neutral atoms (10⁻³ 1/Å²)", ylabel="U from the measured data (10⁻³ 1/Å²)", xlim=(1.2, 80), ylim=(1, 100))
a.set_xticks([2, 5, 10, 20, 50], ["2", "5", "10", "20", "50"])
a.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
a.minorticks_off()
a.set_title("MgO nanocubes, |g| < 3 1/Å", loc="left", fontweight="bold")
a.legend(frameon=False, fontsize=9)
f.savefig("docs/results.png", dpi=130)

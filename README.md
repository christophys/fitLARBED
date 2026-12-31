# fitLARBED

Structure factors from large-angle rocking-beam electron diffraction (LARBED): from raw patterns to
background-subtracted Bragg intensities to a dynamical refinement with strong and weak beams — in a dashboard (Jupyter,
stand-alone or inside NOMAD), on your computer or on a SLURM GPU cluster that pulls its data from NOMAD.

**User manual for beginners:** [PDF](docs/fitLARBED_User_Manual.pdf) (opens in the browser) · [PowerPoint](docs/fitLARBED_User_Manual.pptx)

![Results](docs/results.png)

The method goes back to G. Kornilov's [larbed-ann](https://git.physik.hu-berlin.de/kornilog/larbed-ann); structure factors agree with it to 5·10⁻⁷, and simulated or experimental data sets can be exchanged through the arrays of intensities.

## Quick start

    pip install -e ".[web,simulate,dev]"
    solara run webapp/solara_app.py            # dashboard in the browser
    pytest                                     # about one minute

In Jupyter: `from fitlarbed.app import App; App().ui`

Tab 1 starts with the **data source panel** shared by all NOMAD dashboards of the distribution (`emingest.datasource` from [EMingest](https://github.com/christophys/EMingest)): data from a NOMAD project (by default the NOMAD the dashboard runs in; any other NOMAD with an API token, which is also used for uploading results) at the top, and files from your computer below (drag and drop, any size, optionally stored in a folder of the NOMAD project), with collapsible explanations. The results block (where the results go: the NOMAD and project of tab 1, or another NOMAD or project; folder, base name, file naming convention, README.md, authors) is also shared by the dashboards (`emingest.target`); settings entered there are remembered in the browser (never tokens). The cluster block (SLURM over SSH, or a Galaxy server such as usegalaxy.eu) is the shared `emingest.hpc`; servers and their SLURM settings are remembered in the browser (never passwords).

The NOMAD address in tab 1 is that of HU Berlin by default (inside NOMAD: that NOMAD); the environment variable `FITLARBED_NOMAD_API` sets another one. Work on the
data, storing and running cluster jobs, and showing results can run at the same time. Tab 3 explains all buttons and parameters in a collapsible block below its settings.

| Tab | What it does |
|---|---|
| 1 Data | opens the `.nxs` files of one scan from a NOMAD project (read on demand) or from disk; crystal and zone axis |
| 2 Intensities | lattice (one zone axis, 3D, or thin film), lens distortion, spot shape, intensities; loads intensities stored in NOMAD; particle shape from the streaks |
| 3 Model and fit | beam selection with the Ewald sphere from the side and from above, beam or layer model, test fits with one or many starts, comparison with the measured LARBED maps |
| 4 GPU cluster | stores the job in NOMAD and submits it with address, user name and password, or with a command |
| 5 Results | reads progress and results of the cluster jobs from NOMAD |

**Parameter sets** (box above the tabs): all settings of tabs 1–5 can be saved under a name and loaded again, for yourself or for all users of the dashboard (like the metadata templates of EMingest), or downloaded and loaded as a YAML file. NOMAD address, project, tokens, passwords and selected files are never stored. Sets are kept in `FITLARBED_SETTINGS_DIR`, in a NOMAD Oasis under `.volumes/fs/fitlarbed/parameter-sets`, otherwise in `~/.local/share/fitlarbed/parameter-sets`.

**Start thickness from the rocking curves** (tab 3, `FitOptions(thickness_from_data=True)`): the fit starts from the thickness of the unweighted kinematic rocking-curve fit (grid 20–2000 Å) instead of the entered thickness, so no thickness has to be known.

![Dashboard](docs/dashboard_fit.png)

## Method

**Intensities** (`extract.py`, `pipeline.py`). Sum in an aperture minus a plane fitted to the surrounding ring; the tails
of all spots, known from the mean spot shape, are removed before the ring is evaluated.
*Small crystals:* the spot is convolved with the shape transform. Its core belongs to the Bragg intensity, and the sum over
it is the intensity averaged over the projected thickness (Parseval), so the model uses a thickness histogram. The
streaks along the face normals are excluded from the background ring (`facets`).

**Tilt calibration.** Bragg bands of all reflections are fitted to the maps: this gives the 2 × 2 map from microscope tilts
to the crystal frame, and the time lag between images and recorded tilts in a serpentine scan.

**Weak beams** (`model.py`). Strong beams are coupled exactly. Weak beams enter as Bethe potentials, and their own
intensities are computed, too, so measured weak reflections contribute to the fit. After A. Wang & M. De Graef,
*Ultramicroscopy* **160**, 35 (2016), eqs. 17–21. β-Ga₂O₃ [010], 200 kV, 385 Å, error of the intensities (|g| < 0.3 /
0.3–0.7 / 0.7–1.0 1/Å) against 353 coupled beams, over the 253 tilts of the simulated scan (`docs/beam_selection.py`):

| beams | mean number strong + weak | error |
|---|---|---|
| strong only, \|g\| ≤ 0.8 | 37 + 0 | 42 / 58 / 61 % |
| strong only, \|g\| ≤ 1.0 | 67 + 0 | 30 / 40 / 51 % |
| \|g\| ≤ 1.6, c_s = 10, c_w = 60 (used for the fits below) | 42 + 150 | 13 / 15 / 19 % |
| \|g\| ≤ 1.8, c_s = 40, c_w = 100 (for GPUs) | 165 + 137 | 2 / 2 / 3 % |

Beams are selected by the distance from the Ewald sphere |s|, by |s|/λ|U|, or by their **measured intensity** in the pattern
(median with the four neighbouring tilts; clipped spots count as strong; reflections that were not measured follow |s|). Tab 3 shows
the choice, for one pattern or the whole scan (after the display of QEDA; here MgO):

![Ewald sphere and beam selection](docs/ewald.png)

Within 15 mrad of the zone axis the errors are about twice as large or more, up to 35 % with c_s = 10 and 12 % with c_s = 40.

**Three-dimensional lattices** (`lattice3d.py`, `pipeline3d.py`). For large cells along the beam or tilted crystals, the
reflections belong to several Laue zones. With descan a spot keeps its place, and the tilt at which it lights up gives the third
coordinate. *Crystal mode:* all peaks become a 3D point cloud, the known cell is fitted to it (orientation, camera length,
distortion, tilt map), and close spots are separated by a joint profile fit. *Film mode:* the reflections along one rod leave
the film as one beam; their amplitudes are added, twins share the structure factors, and the orientation follows from the
intensities along the rods.

![KNbO: peaks of all patterns](docs/lattice3d.png)

**Beam convergence.** The intensities are averaged over the illumination cone (four directions); the semi-angle is fitted.

**Kinematic weights** (option `kinematic_weight`). After G. Kornilov: at the beginning, intensities count with 1/C₂, the
inverse of the largest second-order (multiple-scattering) coefficient; the weights then slide to equal ones.

**Particle shape** (`shape.py`). Streaks of the mean spot along the face normals, 1/(2π²Lq²) of its intensity per unit of q
and side, give the mean particle width L, which can be compared with the fitted thickness.

**Uneven specimens.** If the beam moves over the specimen during the scan, crystal tilt, thickness, twin share and bending inside
the beam can be smooth maps over the beam tilt (bicubic splines; `ModelOptions.field`, tab 3 *Uneven specimen*). Check them with
tilts withheld from the fit.

**Layer model** (`layers.py`). For films of layered crystals: the wave is propagated layer by layer with all rods (h k), so that twins
and stacking faults of any kind can be included. With the known structure, the maps of the uneven specimen are fitted, then all
stackings of up to 10 layers are calculated and the ones that explain the data are chosen (matching pursuit, shares ≥ 0). Every start
then uses this film. Equivalent structure factors are kept equal.

**Many starts** (`search.py`). Independent of each other, or as a **particle swarm**: in the first 60 % of the epochs each start
alternates gradient steps with moves towards its own best point and the best of three others. Variants of one solution (other origin,
all signs reversed, inverted structure) are brought together for this, and in the last 40 % the best solutions are refined in all their variants.
On a cluster the fits exchange their best points through the job folder. A start from the known structure never takes part.

**Phases from three-beam interference** (`triplet.py`, start *phases from three-beam interference*, `start="triplet"`).
A start for the beam model that combines the scattering-path expansion of Koch, Ultramicroscopy 247, 113701 (2023) with the
phase search of Hopkins et al., bioRxiv 2026.12.21.775898 (Sspence):
1. thickness and |U_g| from the kinematic rocking curves |c1|²|U_g|² (one regression per disc for each trial thickness,
   weighted with 1/C2);
2. for every compared intensity the strongest paths 0 → h → g, with the coefficient 2 c1* c2 of the triplet
   U_g* U_(g−h) U_h (c1 = T exp[0, x_g], c2 = T² exp[0, x_h, x_g], divided differences of the exponential);
3. calibration against the full model: Bloch-wave intensities for random phase sets and their inverses are regressed on the
   path sums, I_j = b_j + a_j x_j. b_j carries no phase information; r_j² (how well three beams describe this intensity, the
   counterpart of comparing C2 with C1) weights the intensity;
4. score Q = Σ_j f_j a_j x_j(φ) = Re Σ_t W_t exp(iΦ_t): the residuals from the baseline, with one multiplier per disc profiled
   out, projected onto the predicted interference;
5. simulated annealing (heat bath, 64 sets at once, the most strongly coupled quarter of the reflections first), ranking by
   max_λ≤1 (2λQ − λ²H);
6. the best set is refined with the full model.

Synthetic β-Ga2O3 [010] (197 tilts within 40 mrad, 3 % noise, 291 complex U_g fitted, the origin shifted so that the phases
are not 0 or π; misfit of the true structure 0.9):

| thickness | start | misfit after 450 epochs | correlation with the truth |
|---|---|---|---|
| 20 Å | three-beam triplets | 1.07 | 0.77 |
| 20 Å | random phases (same magnitudes and thickness) | 1.56 | 0.30 |
| 40 Å | three-beam triplets | 4.25 | 0.43 |
| 40 Å | random phases | 5.59 | 0.22 |

After 150 epochs at 40 Å, four triplet starts reached misfits 5.70–5.97 and four random starts 7.26–8.02. The kinematic step
found the thickness within 5 % and the stronger half of |U_g| within 7 %. The limit is physical: in a real structure the
second-order paths add up coherently (|ψ2|/|ψ1| ≈ 0.7 at 15 Å, 1–2 at 40 Å for Ga2O3), so three beams describe the
intensities at random phases well (r² ≈ 0.8 at 20 Å, 0.65 at 40 Å, 0.13 at 160 Å) but the true structure less and less. For
MgO, where all strong triplets are zero, the score points the wrong way already at 8 Å. Use the start for thin specimens and
light atoms, and always with several starts.

**Re-linearisation** (`triplet.relinearise`, experimental). Around the current solution the same paths, calibrated with small
random changes of all phases, predict the change of the misfit well (80 % of it for changes of 0.1–0.6 rad), but the phase
sets annealed on this surrogate (moves of about 1 rad) raised the full misfit; at 40 Å no jump was kept in 5 cycles. Changing
single phases in steps of 45° with the full model did not lower the misfit either: the fits that stay above the true misfit
need many phases to change together.

**Potential flipping** (`flipping.py`; tab 3 *potential flipping every … epochs*, `FitOptions.flip_every`). Charge flipping
(Oszlányi & Sütő, Acta Cryst. A64, 123 (2008)) applied to the potential: every few epochs the fitted U_g give V(r) on a grid
of the unit cell (3D, so reflections of higher Laue zones take part); with a floating constant (the unknown mean inner
potential, F(0) of charge flipping) the part below δ = k σ(V) changes its sign, and the Fourier coefficients of the flipped
map are combined with the fitted ones like two measurements, x ← (D x_fit + τ x_flip)/(D + τ). D is the curvature of the
misfit for each structure factor (diagonal of the Gauss-Newton matrix, from random projections of the residual), τ = weight ×
median(D). What the data fix firmly — the low orders — stays; what they hardly see — the high orders and weak couplings
(D falls by 10⁶ from |g| < 0.3 to |g| > 2 Å⁻¹ for Ga2O3 [010]) — takes the value of the flipped potential. Each step runs
20 cycles flip → combine with the fitted values as anchor (phase extension, section 9 of the paper); after `flip_until`
(60 %) of the epochs the data alone decide. The implementation of G. Kornilov (larbed-ann, option `ChargeFlip`) flipped the
real part of the zero-order potential below a fraction of its maximum and replaced all U_g after every epoch; here the data
decide per reflection how much is replaced, and absorption is left to the fit.

Synthetic Ga2O3 [010] as above, 450 epochs, flipping every 10 epochs with k = 1, weight 1:

| thickness | start | without flipping: misfit / correlation | with flipping | high orders (1.4–2 / 2–3 Å⁻¹) without → with |
|---|---|---|---|---|
| 20 Å | three-beam triplets | 1.076 / 0.76 | **1.018 / 0.89** | 0.62 / 0.36 → 0.83 / 0.68 |
| 20 Å | random phases | 1.61 / 0.26 | 1.55 / 0.38 | 0.30 / 0.24 → 0.33 / 0.34 |
| 40 Å | three-beam triplets | 4.28 / 0.44 | **3.60 / 0.64** | 0.36 / −0.48 → 0.61 / 0.47 |
| 40 Å | random phases | 5.64 / 0.21 | 5.49 / 0.24 | 0.24 / 0.11 → 0.19 / 0.12 |

(misfit of the true structure 0.92 at 20 Å.) Weight 3 was worse (4.41), k = 0.6 a little worse (3.65). With the true |U_g|
alone, 300 cycles of plain charge flipping from random phases reach correlations of 0.73–0.89 (k = 0.6); with the 54
reflections below 1 Å⁻¹ known, flipping extends to 1–1.4 Å⁻¹ with correlation 0.88 (k = 1). Flipping does not correct
wrong low orders: these are fixed by the data, and a wrong start stays wrong there — combine it with good starts.

**Starts and random subsets of tilts.** The default start (*three-beam phases, further starts random*, `start="triplet_first"`)
gives the first start (seed 0) three-beam phases and all further starts — independent or in the particle swarm, also the
runs of a cluster job — random phases; with twins or rods the first start is random as well. `FitOptions.subset < 1` fits a
random fraction of the tilts, drawn anew every `subset_every` epochs and different for every start; the misfit used to
compare starts is always that of all tilts. Tests, 300 epochs, flipping every 10 epochs (misfit / correlation, time on one
CPU core):

| | synthetic Ga2O3, 40 Å (true structure 0.86) | abTEM Ga2O3 300 K, 385 Å (fit from the true structure 2.56) |
|---|---|---|
| one start (three-beam), all tilts | 4.08 / 0.60, 7 min | 8.16 / 0.66, 8 min |
| one start, random halves of the tilts | 4.15 / 0.61, 4 min | 11.34 / 0.40, 7 min |
| swarm of 6 (1 three-beam + 5 random), all tilts | 4.35 / 0.51, 36 min | 7.74 / 0.57, 53 min |
| swarm of 6, random halves | 4.46 / 0.51, 22 min | 9.53 / 0.38, 39 min |

None reached the misfit of the true structure. In each swarm four particles ended in the same solution and two higher up
(12.8 and 19.0). Halves of the tilts halve the time and gave the same result for the synthetic data, a worse one for the
abTEM data.

**Restarts in the swarm.** A particle whose structure factors correlate by more than 0.95 (best origin and variant) with
the best point of a better particle has collapsed into that solution: it starts again with random phases (magnitudes
kept), moves on its own for 20 epochs, at most 3 times, and only during the swarm phase (the first 60 % of the epochs;
afterwards the particles refine the best solutions and their variants on purpose). Tests (6 particles, 300 epochs,
flipping): synthetic Ga2O3 40 Å, 8 restarts, best 4.35 (as without restarts), the others now in three different
solutions (4.54, 7.47 and 7.51, 13.70 and 13.72); abTEM 300 K, 7 restarts, best 7.73 (7.74 without). The restarted
particles found other local minima, none better than that of the three-beam start.

**Weights.** Tab 3, whole pattern, *weights of the fit*: the weight of every compared intensity, 1/(σ² + (rel·I)² +
(floor·max)²) times the kinematic and excitation weights, in the layout of the discs (`Fit.weights_on_data`).

**Misfit and weights after G. Kornilov.** `loss="poisson"`: the Poisson deviance 2 W [βI_P − I_E + I_E log(I_E/(βI_P))]
(the log-likelihood of Kornilov's larbed-ann, offset so that a perfect fit gives 0), β = ΣW I_E / ΣW I_P (Kornilov's
β = ΣI_E/ΣI_P when W is uniform), W = (1/max_h C2)/max(…) with `kinematic_fixed` (else 1). With `loss="squares"` (default),
`kinematic_fixed` multiplies the variance weights 1/(σ² + (rel·I)² + floor²) by the 1/C2 weights in all epochs (combined
weighting); `kinematic_weight` lets them slide to uniform instead. C2 = T² exp[0, Tb_h, Tb_g] is Kornilov's C²_{n,j,m}
for b_m = 0 (identical expressions). The optimiser is Adam with warm-up and cosine decay. Tests (one three-beam start,
flipping, 300 epochs; misfit judged by weighted squares / correlation with the truth):

| | synthetic Ga2O3, 40 Å | abTEM Ga2O3 300 K, 385 Å |
|---|---|---|
| squares, variance weights | 4.08 / 0.60 | 8.16 / 0.66 |
| squares, variance × 1/C2 weights | **3.74 / 0.69** | 8.43 / **0.67** |
| Poisson, 1/C2 weights (Kornilov) | 5.78 / 0.65 | 12.40 / 0.49 |
| Poisson, uniform weights | 4.50 / 0.70 | 14.62 / 0.37 |

**Default: variance × 1/C2 weights** (`kinematic_fixed=True`, tab 3 *1/C2 weights in all epochs* ticked). Three seeds
of the three-beam start (flipping every 10 epochs, 300 epochs; misfit judged by variance-weighted squares / correlation):

| | seed | variance weights | variance × 1/C2 |
|---|---|---|---|
| synthetic Ga2O3, 40 Å | 0, 1, 2 | 4.08 / 0.60, 3.61 / 0.67, 3.73 / 0.67 | 3.74 / 0.69, 3.68 / 0.68, 3.70 / 0.69 |
| abTEM Ga2O3 300 K, 385 Å | 0, 1, 2 | 8.16 / 0.66, 11.96 / 0.38, 11.87 / 0.34 | 8.43 / 0.67, 8.84 / 0.51, **3.37 / 0.93** |

With seed 2 on the abTEM data the fit found the structure: correlation 1.00, 1.00, 1.00, 0.99, 0.96 in the shells up to
1.4 Å⁻¹ (0.65 and 0.36 above, where no intensities were measured), all Ga and O columns in place; the fit started from the
true structure reaches 2.56. The synthetic 40 Å data were not solved by any seed (wrong lowest orders).

**Thickness of the three-beam start** from the kinematic rocking curves: one thickness and one amplitude per reflection
fitted to the single intensities with |s_g| < 0.03 Å⁻¹, unweighted (neither the fit's weights nor 1/C2, which favour the
tails broadened by dynamical and diffuse scattering); error from a bootstrap over the reflections. abTEM Ga2O3 385 Å:
429 ± 18 Å (300 K), 440 ± 18 Å (1800 K); single reflections 210–465 Å. At the edge of the trial range (0.25–3 times the
entered thickness) the entered thickness is used.

**Starts:** first three-beam phases, second phases within ±0.01 rad of zero (`start="near_zero"`), further ones random.

**Only significantly measured beams** (selection "data", i_strong = i_weak = 0.003, s_strong = s_weak = 0: the
reflections measured with at least 0.3 % of the strongest diffracted intensity in or next to a pattern, no weak and no
unmeasured beams; 11 beams per pattern (5–44), 119 structure factors), abTEM Ga2O3 385 Å, 600 epochs, variance × 1/C2
weights, flipping every 10 epochs (misfit / correlation; the fit from the true structure in brackets):

| start | 300 K (32.32 / 0.89) | 1800 K (23.66 / 0.88) |
|---|---|---|
| three-beam | 34.80 / 0.57 | **23.37 / 0.87** |
| phases near 0 | **32.61 / 0.90** | 25.62 / 0.76 |
| random (seed 2) | 33.92 / 0.63 | 25.99 / 0.65 |
| 10 more random starts | 1 of 10 solved (32.61 / 0.91) | 3 of 10 solved (23.37–23.53 / 0.87–0.88) |

Every solved start has the misfit of the fit from the true structure, every failed one a higher misfit: with several
starts the lowest misfit picks the solution. Without flipping no start was solved (even the fit from the true structure
drifts in the higher orders, correlation 0.58 / 0.57). One fit takes about 30 s on one core.

**Fit** (`fit.py`). Parameters: U_g (relative to the magnitude expected from the composition, with a weak prior of that
size), absorption, thickness or its histogram, tilt map, tilt of single frames, intensity scale. Only the propagated vector
is computed, not the matrix exponential; CPUs use a small C kernel, GPUs torch.

**L1 regularisation** (`potential.py`, option `l1`). Adds λ · mean |V(r) − median V| / σ to the misfit: the L1 norm of the
potential at 2048 quasi-random points of the unit cell (σ: rms potential expected from the envelope of |U|; the median stands for
the unknown mean inner potential). It favours sharp peaks on a flat background; for MgO with the same |U|, atoms give 0.6 of the
value of random signs. As every L1 term it also shrinks what the data do not demand. **L-curve** (tab 3, `potential.l_curve`):
every weight is fitted for the same number of epochs from the same state; misfit against L1 on log axes; the weight at the
corner (largest Menger curvature, both axes scaled to equal range) is taken, and the fit keeps that solution. Cluster jobs use the
weight entered in tab 3. Synthetic MgO with 5 % noise: corner at λ = 3, correlation with the true structure 0.9986 → 0.9993.

**Potential in 3D** (`potential.py`; tabs 3 and 5). If the reflections reach beyond the zero-order Laue zone: the potential on a
grid of the unit cell (FFT), an iso-surface (marching cubes), and projections along any direction turned by tilt x and tilt y
from the zone axis, by the Fourier slice theorem for a slab of thickness t: V̄(ρ) = Σ U_g sinc(g·n t) exp(2πi g·ρ). Sliders
in 0.1° steps with arrows; the structure model with the same reflections shows which features come from missing reflections
alone. The projection in the report uses the same formula along the zone axis with the fitted thickness (before, reflections of
higher Laue zones were wrongly projected onto the plane).

**Discs and the whole pattern** (`discs.py`; tabs 2 and 3). LARBED discs can be shown at the measured tilts or interpolated on a
finer grid (Clough-Tocher, C¹; grid points farther than 1.2 tilt steps from the next tilt are left empty). *Draw the whole pattern*
places every disc at λg, with the tilts of the crystal frame (as refined by the fit: tilt map, offset, tilt of single frames, local
tilt), so that Bragg lines run normal to g; the discs are magnified to 0.94 of the shortest spot distance, and the figure states both
scales (disc diameter in mrad of beam tilt, λ|g| of two neighbouring spots). Linear or logarithmic, min and max adjustable, measured or
simulated (one intensity scale for all patterns); download as PNG with 300 dpi or PDF.

## Tests so far

**β-Ga₂O₃, simulated** (`simulate.py`, `examples/ga2o3_fit.py`): abTEM frozen phonons, tilted crystal, 6 nm supercell
(600 × 600 pixels), 253 tilts, 1 phonon configuration per tilt (2 at 7200 K). Temperatures only scale the vibration
amplitudes. Error of U_g when all reflections above 0.5 1/Å are **withheld** from the fit:

| start | shell (1/Å) | 1800 K | 3600 K | 7200 K |
|---|---|---|---|---|
| static values | 0.5–0.7 | 6 % | 9 % | 9 % |
| zero above 0.5 | 0.5–0.7 | (not converged) | 12 % | 11 % |
| static values | 0.7–1.0 | 13 % | 22 % | 59 % |
| zero above 0.5 | 0.7–1.0 | (not converged) | 33 % | 61 % |

**MgO nanocubes, measured** (`examples/mgo_fit.py`; NOMAD project fKhXBFooQNmN54BtAVYMZg): the 14 files are one scan of
1961 tilts. Findings: the images lag exactly one frame behind the recorded tilts; the tilt scale is 3–11 % smaller than
nominal, depending on direction; the illuminated thickness is mostly about 170 nm. From starts disturbed by ± 40 % the fit
returns to neutral-atom structure factors within 1–8 % up to 2 1/Å and 14 % for 2–3 1/Å (R = 25 %).

The streaks of the spots give a lateral width of 43–50 nm (33–113 nm), less than the thickness along the beam.

![MgO: particle shape](docs/particle_shape.png)

**Convergence and random starts** (β-Ga₂O₃ simulation, 1800 K): the fitted cone is 0.84 mrad (true: 0.81). With kinematic
weights 2 of 5 random-phase starts approach the true structure within 120 epochs, with equal weights none of 5; one continued
to 300 epochs reaches the accuracy of the start from the known structure.

![Random starts and convergence](docs/convergence_and_weights.png)

**K₂Nb₁₄O₃₆, measured** (`examples/knbo_fit.py`; NOMAD project _K5C0N-2T3qGu66J5qonkQ): indexed in 3D without hints; Friedel
pairs agree within 7–21 %. The refinement from cell and composition alone is not converged (withheld tilts: R = 64 %).

**Bi₂Se₃ film, measured** (`examples/bi2se3_fit.py`; NOMAD project xIocFzVpS36t0x4NHSDZtg): twinned 60 : 40 film with a fold
under the beam. The places of the maxima on the rods show that the true beam tilts are 19 % (x) and 4 % (y) larger than recorded;
the dashboard now corrects this by itself. The layer model
(`examples/bi2se3_layers.py`) finds twins with **stacking faults**: parts of the film are stacked A B A B instead of A B C A B C, which
explains maxima at l = 0 of the {1 0} rods that are forbidden in either twin.

![Bi2Se3: measured and layer model](docs/bi2se3_layers_fit.png)

![Bi2Se3: stacking](docs/bi2se3_stacks.png)

| film, start: known structure | R, bulk U fixed | R, U refined | deviation of U from the known ones |
|---|---|---|---|
| one orientation | 38 % | 30 % | 56 % |
| twins side by side | 31 % | 23 % | 44 % |
| twins and stacking faults | 27 % | 21 % | 31 % |

(R of tilts withheld from the fit; from the study that led to the layer model. The example gives 21.0 % for the withheld tilts.)
The film is bent inside the beam by about 20 mrad (rms) and about 7 layers thick (mean 66 Å):

![Bi2Se3: maps](docs/bi2se3_maps.png)

**Absorption** (start: known structure, 60 epochs, same film; R of the withheld tilts):

| absorption | real U: misfit / R | complex U: misfit / R | deviation of real U from the known ones, 0.5 < \|g\| < 0.9 |
|---|---|---|---|
| none | 1.324 / 21.0 % | 1.292 / 20.8 % | 41 % |
| proportional, U′ = κ U | 1.314 / 21.0 % | 1.286 / 20.8 % | 37 % |
| free, one U′ per reflection | 1.221 / 20.4 % | 1.205 / 20.1 % | 45 % |

The fitted κ = 0.13 agrees with thermal diffuse scattering calculated for the known structure (Einstein model, mean 0.15). With one U′ per
reflection the strongest come close to the calculated ones (correlation of all within reach 0.61), the weak ones do not. Absorption
therefore improves this fit only a little; it is not what limits it.

Eight starts with random phases, 40 epochs each, the stacking taken from the known structure:

| | lowest misfit | correlation of all eight with the known structure (best variant) |
|---|---|---|
| independent | 1.409 | 0.53 – 0.93 |
| particle swarm | 1.382 | 0.81 – 0.94 |
| for comparison: start from the known structure, 60 epochs | 1.324 | 0.975 |

All signs reversed gives a clearly higher misfit. The two inversion centres (origin in or between the layers) are **not** told apart safely:
the solution with the lowest misfit of the swarm has the origin in the wrong one (correlation 0.84); the right one, next in the list, has 0.94.

![Bi2Se3: rods](docs/rods.png)

**Limits.** Random starts did not converge for Ga₂O₃ at 7200 K. A poor solution has a clearly higher misfit for Ga₂O₃ and MgO, but
only a slightly higher one for Bi₂Se₃. The layer model takes the stacking from the known structure. Phonon correlations and counting noise are not part of the simulation. Nothing has run on a real cluster or
GPU yet.

## NeXus files

`nexus.write_larbed` writes scans in the layout of the EMingest files, `nexus.from_simulation` converts simulated scans, and
`nexus.add_sum` adds the sum of all patterns as default view to an existing file.

## GPU cluster

1. Tab 4, *store the job in NOMAD*: settings and code go to `hpc_jobs/<job>/` of the project.
2. *Log in and submit*: the dashboard opens an SSH session to the login node. At the first contact it shows the fingerprint
   of the host key; nothing is sent before you confirm it. The password is used for the login only, it is neither stored nor
   logged, and it is refused on pages without https. One-time codes are supported. Alternatively, run the displayed command
   on your computer (ssh key).
3. The cluster pulls job and raw data through the NOMAD REST API (in chunks, resumable), extracts the intensities and runs
   one fit per GPU as a SLURM array; progress and results are pushed to `hpc_jobs/<job>/results/`.
   With several starts as a particle swarm, the fits inform each other while they run at the same time.
   `./submit.sh` in `~/fitlarbed_jobs/<job>` continues after a crash or time limit.

**Space on the cluster.** With *free the space on the cluster afterwards* (tab 4, on by default), the last step of the job reads every
result file back from NOMAD and compares it with the one on the cluster, byte by byte; a file that is missing or different is sent
again. Only if all fits are finished and all files are identical, these are deleted on the cluster: raw data, intensities, fits with their
checkpoints, report. Settings, scripts, code and logs stay, as do raw data that another job has not extracted yet. Otherwise
nothing is deleted, and the log of the report says why. For a job that is already finished (also one of an older version), use *delete
data of the job* in tab 4. A finished job is not computed again unless its settings change. The Python environment (several
GB, `~/venvs/fitlarbed` by default) stays for the next job; delete it by hand if you do not need it any more.

The start script makes the Python environment on the cluster once. It needs Python 3.10 to 3.13; if the cluster has none, Python 3.12 is
installed in `~/fitlarbed_jobs/_python` (with `uv`, from PyPI and GitHub). An older environment at the same place is moved aside, not deleted.

The cluster uses a NOMAD token with limited lifetime: a new personal access token for uploads only (NOMAD ≥ 1.4.3), else a new
app token, else the token entered in tab 1 if that one may not create others. You can also enter one in tab 4 (NOMAD profile menu
> Settings > Tokens, scopes uploads:read and uploads:write). It is never stored in NOMAD, but it is part of the displayed command,
so do not pass that on.

## NOMAD plugin

Add `fitlarbed[nomad]` to the plugins of the NOMAD installation; the dashboard appears as *LARBED structure factors* and
uses the NOMAD login. Settings (environment of the app process): `FITLARBED_SSH_HOST` (suggested login node),
`FITLARBED_SSH_ALLOWED` (hosts the dashboard may connect to; recommended), `FITLARBED_SSH_HOSTKEYS`
(`host:22=SHA256:…`), `FITLARBED_NOMAD_API`, `FITLARBED_DASHBOARD_URL`.

## Licence

BSD-3-Clause. NOMAD transfer and dashboard proxy from [fit4DSTEM](https://github.com/christophys/fit4DSTEM). Scattering
factors: I. Lobato & D. Van Dyck, *Acta Cryst.* A**70**, 636 (2014).

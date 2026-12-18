# fitLARBED

Structure factors from large-angle rocking-beam electron diffraction (LARBED): from raw patterns to
background-subtracted Bragg intensities to a dynamical refinement with strong and weak beams — in a dashboard (Jupyter,
stand-alone or inside NOMAD), on your computer or on a SLURM GPU cluster that pulls its data from NOMAD.

![Results](docs/results.png)

The method goes back to G. Kornilov's [larbed-ann](https://git.physik.hu-berlin.de/kornilog/larbed-ann). This is a new
implementation, not a copy of that code; structure factors agree with it to 5·10⁻⁷, and simulated or experimental data
sets can be exchanged through the arrays of intensities.

## Quick start

    pip install -e ".[web,simulate,dev]"
    solara run webapp/solara_app.py            # dashboard in the browser
    pytest                                     # about one minute

In Jupyter: `from fitlarbed.app import App; App().ui`

| Tab | What it does |
|---|---|
| 1 Data | opens the `.nxs` files of one scan from a NOMAD project (read on demand) or from disk; crystal and zone axis |
| 2 Intensities | finds the direct beam, lattice, lens distortion and spot shape; integrates every reflection |
| 3 Model and fit | beam selection, thickness, test fits, comparison with the measured LARBED maps |
| 4 GPU cluster | stores the job in NOMAD and submits it with address, user name and password, or with a command |
| 5 Results | reads progress and results of the cluster jobs from NOMAD |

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

Within 15 mrad of the zone axis the errors are about twice as large or more, up to 35 % with c_s = 10 and 12 % with c_s = 40.

**Fit** (`fit.py`). Parameters: U_g (relative to the magnitude expected from the composition, with a weak prior of that
size), absorption, thickness or its histogram, tilt map, tilt of single frames, intensity scale. Only the propagated vector
is computed, not the matrix exponential; CPUs use a small C kernel, GPUs torch.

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

**Limits.** Random-phase starts did not converge for MgO (4 starts) nor for hot Ga₂O₃ with the large basis (2 starts); their
misfit is clearly higher, so they are recognised without a reference. Use many starts on the cluster, or a known structure.
Phonon correlations and counting noise are not part of the simulation. Nothing has run on a real cluster or GPU yet.

## GPU cluster

1. Tab 4, *store the job in NOMAD*: settings and code go to `hpc_jobs/<job>/` of the project.
2. *Log in and submit*: the dashboard opens an SSH session to the login node. At the first contact it shows the fingerprint
   of the host key; nothing is sent before you confirm it. The password is used for the login only, it is neither stored nor
   logged, and it is refused on pages without https. One-time codes are supported. Alternatively, run the displayed command
   on your computer (ssh key).
3. The cluster pulls job and raw data through the NOMAD REST API (in chunks, resumable), extracts the intensities and runs
   one fit per GPU as a SLURM array; progress and results are pushed to `hpc_jobs/<job>/results/`.
   `./submit.sh` in `~/fitlarbed_jobs/<job>` continues after a crash or time limit.

The cluster uses a NOMAD app token with limited lifetime. It is never stored in NOMAD, but it is part of the displayed
command, so do not pass that on.

## NOMAD plugin

Add `fitlarbed[nomad]` to the plugins of the NOMAD installation; the dashboard appears as *LARBED structure factors* and
uses the NOMAD login. Settings (environment of the app process): `FITLARBED_SSH_HOST` (suggested login node),
`FITLARBED_SSH_ALLOWED` (hosts the dashboard may connect to; recommended), `FITLARBED_SSH_HOSTKEYS`
(`host:22=SHA256:…`), `FITLARBED_NOMAD_API`, `FITLARBED_DASHBOARD_URL`.

## Licence

BSD-3-Clause. NOMAD transfer and dashboard proxy from [fit4DSTEM](https://github.com/christophys/fit4DSTEM). Scattering
factors: I. Lobato & D. Van Dyck, *Acta Cryst.* A**70**, 636 (2014).

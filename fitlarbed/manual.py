# SPDX-License-Identifier: BSD-3-Clause
# Copyright (c) 2026 Christoph T. Koch
"""Instructions shown in the dashboard."""


def _table(rows):
    c = "style='padding:3px 14px 3px 0;vertical-align:top;line-height:1.45'"
    return "<table>" + "".join(f"<tr><td {c}><b>{a}</b></td><td {c}>{b}</td></tr>" for a, b in rows) + "</table>"


def _part(title, rows, text=""):
    return f"<h4 style='margin:14px 0 4px 0'>{title}</h4>{text}{_table(rows)}"


TAB3 = "<div style='max-width:1100px;line-height:1.45'>" + _part("In short", [
    ("1", "Extract or load the intensities in tab 2, and choose the crystal in tab 1."),
    ("2", "Press <i>show the Ewald sphere</i> and choose the beams: the strong ones should carry most of the measured "
          "intensity, the weak ones most of the rest."),
    ("3", "Press <i>count beams</i>. More than about 100 strong beams are slow without a GPU."),
    ("4", "Beam model: press <i>scan thickness</i> for a start value. Then <i>fit here</i> with the start <i>known "
          "structure</i> and 20 to 50 epochs. If R does not become small, the film, the thickness or the beams are wrong, "
          "and random starts will not help."),
    ("5", "Try random phases with several starts; long runs belong on the cluster (tab 4). Cluster jobs use the settings "
          "of this tab."),
]) + _part("Buttons", [
    ("show the Ewald sphere", "Draws the beams that the present settings select. Afterwards the drawing follows every change."),
    ("count beams", "Mean number of strong and weak beams, number of unknown structure factors and of measured intensities."),
    ("scan thickness", "R of the known structure for single thicknesses from 4 to 200 nm; puts the best one into "
                       "<i>thickness</i>. Beam model only."),
    ("fit here", "Starts a new fit on this computer. Saved as <code>fit.npz</code> in the results folder."),
    ("continue", "Goes on with the present fit (of several starts: the best one) for another number of <i>epochs</i>. Settings "
                 "changed in between are not used, except <i>epochs</i> and the <i>L1 weight</i>."),
    ("discs", "<i>measured tilts</i>: one dot per pattern. <i>interpolated, smooth</i>: the same values on a finer grid "
              "(Clough-Tocher), with the tilts refined by the fit if there is one."),
    ("draw the whole pattern", "Every disc at the place of its reflection g, smooth, with the scale of the disc (mrad of beam "
                               "tilt) and the distance λ|g| of two spots; linear or logarithmic, min and max adjustable; measured "
                               "or simulated by the fit. Download as PNG (300 dpi) or PDF; also saved in the results folder."),
    ("Potential in 3D", "Appears after a fit whose reflections reach beyond the zero-order Laue zone: iso-surface and projection of "
                        "the potential, seen along a direction turned from the zone axis by <i>tilt x</i> and <i>tilt y</i> (arrows: "
                        "0.1°). The projection keeps every U<sub>g</sub> with sinc(g·n × slab). Tab 5 shows the same for the best fit "
                        "of a job."),
    ("stop", "Next to the progress bar. The result so far is kept and shown. Jobs and results have their own bars and run at "
             "the same time."),
]) + _part("Which beams take part", [
    ("model", "<i>beams</i>: Bloch equation for a flat crystal. <i>layer by layer</i>: films of layered crystals such as Bi₂Se₃, "
              "with twins and stacking faults; needs the lattice <i>3D, thin film</i> in tab 2."),
    ("beams up to |g|", "Reflections beyond this length are left out (1/Å)."),
    ("select beams by", "<i>coupling, or |s| in 3D</i>: the usual choice. <i>distance |s|</i>: distance of the reflection from "
                        "the Ewald sphere. <i>coupling</i>: |s|/(λ|U|), so that reflections with a large possible structure "
                        "factor are kept further away from the sphere. <i>measured intensity</i>: what is strong in the data; "
                        "reflections that were not measured follow |s|, and in 3D only reflections within the weak limit of |s| count."),
    ("strong, weak", "Limits of the chosen criterion. <b>Strong</b> beams are coupled exactly; the time grows with the square to "
                     "the cube of their number. <b>Weak</b> beams enter as a perturbation, at little cost. A larger limit for |s| and "
                     "|s|/λ|U| means more beams, a larger limit for the intensity means fewer."),
    ("show, pattern number, map", "The beams of one pattern, or all that are selected anywhere in the scan. Click on a tilt in the map to "
                                  "select its pattern. Pink: what is shown, all tilts for the whole scan. The highlighted tilt is also the "
                                  "one for which the Ewald sphere is drawn."),
    ("direction of the cut", "Direction in the pattern of the side view. The arrows turn it by 1°. <i>along the shortest "
                             "reflections</i> chooses it automatically."),
    ("the drawing", "Solid line: Ewald sphere; dotted: at both ends of the scan; shaded: where a reflection counts as strong (blue) "
                    "or weak (orange). The height is stretched. From above, the circle is where s = 0. Below: the measured strength "
                    "of the beams, and the share of the intensity in each group."),
]) + _part("Layer model", [
    ("stacking", "<i>perfect</i>: undisturbed crystal, both twins side by side. <i>with stacking faults</i>: every layer may sit in any "
                 "of the other lateral positions. <i>any</i>: layers may also be rotated by 180°; much slower."),
    ("layers at most", "Thickest stack that is tried with faults; 0 = automatic (10, or 7 with rotated layers)."),
    ("equal U for equivalent reflections", "One value for all reflections that the symmetry of the crystal makes equal. Far "
                                           "fewer unknowns. Switch it off if the film may have a lower symmetry."),
], "<p>The film (maps, stacking) is found first, with the known structure. All starts share it.</p>") + _part("Start and search", [
    ("start", "<i>random phases</i>: magnitudes from the data, random phases (random signs for real U). <i>zero phases</i>: the same with "
              "phases zero. <i>known structure</i>: values of the crystal in tab 1, a test of model and film. <i>known, disturbed</i>: "
              "every value changed by up to 40 %. <i>fully random</i>: magnitudes from the composition only. <i>phases from three-beam interference</i>: thickness and magnitudes "
              "from the kinematic rocking curves, phases from the three-beam paths of every intensity, calibrated against the full model "
              "and annealed (Koch 2023; Hopkins et al. 2026). Better than random phases for thin specimens; beam model only."),
    ("potential flipping", "Every so many epochs (0: off) the potential of the fitted U_g is flipped below k sigma (charge "
                           "flipping of Oszlanyi & Suto), and the structure factors the data hardly fix -- mostly the high "
                           "orders -- take the values of the flipped potential; those the data fix keep theirs. Active during "
                           "the first 60 % of the epochs. Try every 10 epochs, k = 1, best together with the three-beam start."),
    ("start thickness from the rocking curves", "The thickness is estimated from the data before the fit (20 - 2000 Å): "
                                                "kinematic rocking curves, one thickness for all reflections, unweighted; "
                                                "the entered thickness is then not used."),
    ("parameter sets", "Above the tabs: save all settings under a name, for yourself or for all users of this NOMAD, "
                       "load or delete them, or save them as a file and load it again. Never stored: NOMAD address, "
                       "project, tokens, passwords, cluster account."),
    ("fraction of the tilts fitted", "Below 1: each start fits a random subset of the tilts, drawn anew every few "
                                     "epochs (faster); the starts are compared on all tilts."),
    ("number of starts", "Each has other random numbers. With the start 'three-beam phases, then phases near 0, then "
                         "random' the first start has three-beam phases, the second phases within +-0.01 rad of zero, "
                         "all others random phases."),
    ("several starts", "<i>independent</i>: separate fits; the one with the lowest misfit is shown. <i>particle swarm</i>: for the "
                       "first 60 % of the epochs every start is drawn again and again towards its own best point and towards the "
                       "best of three others; then they refine the best solutions and their variants (other origin, reversed "
                       "signs). Starts that collapse onto a better one begin again with random phases."),
    ("epochs", "One epoch uses every pattern once (large scans with the layer model: a part of them, in turns)."),
    ("step", "Change of U per step, relative to the expected |U|. 0.02 is usual. Smaller if the misfit jumps."),
    ("kinematic weights until", "Share of the epochs (0 to 1) in which intensities with little multiple scattering count more (after "
                                "G. Kornilov, 1/C₂); helps fits that start from random phases. Try 0.5. While the weights change, the misfit may rise; "
                                "compare only its final values. 0 = off."),
    ("compare |g| ≤", "Only reflections up to this length are compared with the data; 0 = all."),
    ("L1 weight (sharp peaks)", "Weight of the L1 norm of the potential in real space; favours sharp atoms on a flat background "
                                "and suppresses noise in the potential: it adds the mean absolute deviation of the potential from its median, "
                                "relative to the rms potential expected from |U|, to the misfit, and so shrinks what the "
                                "data do not demand. 0 = off. Find it with <i>L-curve</i>; it is also used by cluster jobs."),
    ("L-curve", "<i>weights</i>: at least three values ≥ 0. Every weight is fitted for <i>epochs per weight</i> from the present "
                "fit (or from a new fit without L1), all from the same state; the plot shows misfit against L1, the corner "
                "(largest curvature) is marked, its weight is entered above (for <i>continue</i> and for the cluster) and its "
                "solution kept. Fit first until the misfit levels off, then run the L-curve."),
]) + _part("Crystal and beam", [
    ("thickness", "Start value in Å."),
    ("thickness histogram", "Several thicknesses in Å whose shares are fitted, for uneven crystals; empty = one thickness."),
    ("twin domains", "Second orientation beside the first one; their shares are fitted (beam model)."),
    ("weak-beam potentials", "Three forms of the perturbation; <i>symmetric</i> is the default and conserves the number of electrons."),
    ("absorption", "Loss into inelastic and thermal diffuse scattering. <i>none</i>; <i>proportional</i>: the same ratio U′/U for all "
                   "reflections, one unknown, the start value is 0; <i>free</i>: a U′ of its own for every reflection, which doubles the "
                   "number of unknowns."),
    ("convergence", "Semi-angle of the illumination in mrad; 0 = parallel beam, otherwise four times slower. Refined if "
                    "<i>refine the convergence angle</i> is ticked."),
    ("inversion centre at the origin", "Off: complex U, magnitude and phase are free. On: real U, only the sign is open, half the "
                                       "unknowns; correct only if the structure has an inversion centre at the origin. The note below it "
                                       "says whether the chosen crystal has one."),
]) + _part("Comparison with the data", [
    ("intensity scale", "<i>one per pattern</i> if the beam current or the illuminated area changes; <i>one for all</i> for thin films and "
                        "whenever the thickness is to be found from the intensities."),
    ("relative error, error floor", "Assumed errors: a share of each intensity, and a share of the largest one. They decide how much "
                                    "strong and weak reflections count. A larger floor gives weak reflections less weight."),
    ("tilt error/frame", "Expected random error of the tilt of each pattern (mrad). If > 0, every tilt is refined. 0 = off."),
    ("constant background", "One constant per reflection for diffuse intensity that the extraction has left."),
]) + _part("Uneven specimen", [
    ("local crystal tilt, thickness, twin share, bending", "These become smooth maps over the beam tilt. For specimens over which the "
                                                           "beam moves during the scan (wrinkles, folds); they are splines, fitted "
                                                           "together with the structure factors."),
    ("step of the maps", "Distance of their support points in mrad. Smaller = finer maps, more unknowns."),
    ("bent in the beam", "The orientation varies inside the illuminated area: start value as a vector (x y) in mrad (rms), for "
                         "example <code>15 0</code>. Needed for <i>local bending</i>. About seven times slower."),
]) + _part("Reading the result", [
    ("misfit (chi²)", "Mean squared deviation in units of the assumed error. Compare it only between fits with the same data and error "
                      "settings."),
    ("R", "Sum of the deviations divided by the sum of the measured intensities."),
    ("correlation with the structure model", "Comparison with the crystal of tab 1, for tests only. The fit does not use it (except for "
                                             "the start <i>known structure</i> and the film of the layer model)."),
    ("caution", "A low R does not prove that the structure factors are right. Compare several starts: only what they have in common is "
                "determined by the data."),
]) + "</div>"

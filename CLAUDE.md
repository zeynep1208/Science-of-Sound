# SOFAR whale project: instructions for Claude Code

## Goal
One script, `model/model.py`, that in a single run writes every figure, table and check for our
report to `outputs/`. Course 4DC20 Science of Sound and Music (TU/e), group 10.1, "Can whales talk across
an ocean?", IEEE report of at most 5 pages. This is a physics modelling project: one clear Python script,
no disk cache, no extra tooling.

Research question: How do vessel type and distance from the listening whale affect the communication range of
North Atlantic whale species, when sound propagation is modelled with the depth-dependent wave equation
(the SOFAR channel)?
- SQ1 How does the depth-dependent sound speed c(z) shape propagation from a whale calling near the surface?
  Figures: ssp, mode_shapes, tl_field, tl_vs_range
- SQ2 How do frequency, listening depth and water depth change the transmission loss and the range?
  Figures: tl_vs_frequency, depth_effect
- SQ3 How far can each species communicate without a ship, and how much does each vessel type reduce that range
  as a function of ship distance? Figures: spectra_overlap, received_vs_range, range_per_species,
  range_vs_distance, reduction_heatmap
- SQ4 How sensitive are the results to the main assumptions (detection threshold, sea state, seabed)?
  Figure: sensitivity
- Tables: results.csv (scenarios, 3519 m only), sweep.csv, no_effect_distance.csv, sensitivity.csv. Plus run_log.txt.

## Where the project stands
- `model/model.py` uses the SOFAR model: normal modes of the Helmholtz equation with the Munk c(z) (section 4.2).
  This follows the supervisor's direction (18 Dec): a wave equation with c(z) in which frequency is a parameter.
  It is the only model main() runs, at one water depth (3519 m). depth_effect covers water depth, for the blue whale only.
- `propagation = "uniform"` (spherical to cylindrical spreading plus Thorp) is still selectable, and
  RUN_SOLVER_CHECK (default False) still checks it with the radial Helmholtz solver. No comparison figures or tables.
- `model/model_linear.py` is the frozen previous version (uniform model). Never edit it.
- `docs/wave_model_reference.py` is the tested reference of the SOFAR model. model.py differs from it on purpose in
  two ways: no disk cache (only the in-memory lru_cache), and lapack_driver="stemr" in solve_modes.
- There is no ray tracer.

## Run and check
- Run from the project root: `python model/model.py` (about 1.5 to 2.5 minutes; run_log.txt gives the time per step).
- After every change, run it and show me the CHECK lines that the script prints. Expected with the current inputs
  (SOFAR model, 3519 m, detection threshold 5 dB), within 0.01 or the printed precision:
  - SOFAR model at 25 Hz: 38 trapped modes, 15 touch neither surface nor seabed (WKB 15.51); axis to axis TL at
    100 km 84.35 dB, extra loss 100 to 1000 km 13.02 dB; 30 m to 30 m TL at 1, 10, 100 km: 73.8, 85.8, 110.5 dB
  - No ship, noise_db: blue 88.31, fin 86.50, sei 88.95, minke 91.80, humpback 96.43, right whale 92.60
  - No ship, range_km: blue 42.57, fin 10.70, sei 0.45, minke 2.67, humpback 1.16, right whale 5.36
  - Blue whale, container ship at 1 km: noise_db 98.07, range_km 14.32, reduction 66.37 %
  - Scenario table: 150 rows, 0 NaN (other than ship_distance_km for "none"), 0 zero ranges, 0 lower-limit rows
  - Sweep: 2160 rows, 0 NaN. Blue whale no-effect distance (95 %): cruise 10.04, container 22.67, tankers 13.18,
    bulk 10.04, fishing 1.00 (start of the sweep, so 1 km or less), offshore 5.10 km
  - Sensitivity, blue whale range_km: DT 0 / 5 / 10 dB 63.85 / 42.57 / 25.81; sea state 0 and 6: 42.57, 41.76
  - Seabed attenuation 0.2 / 0.5 / 1.0 dB per wavelength, range_km: blue 98.85 / 63.04 / 42.57,
    fin 15.45 / 13.02 / 10.70, sei 0.45 for all three
  - Depth effect, blue whale: listener at 30/100/200/300/500 m: 42.6/58.1/49.6/47.4/44.8 km;
    water depth 3000/3500/4000/4500/5000/5500 m: TL at 500 km 163.7/144.2/143.7/130.9/122.3/117.1 dB,
    range 41.5/42.0/41.5/41.0/40.7/42.3 km
  - Only with RUN_SOLVER_CHECK = True: solver vs uniform at 25 Hz, all differences below 0.01 dB
- If a check changes and I did not ask for a change in physics or inputs, stop and tell me.
- When I change inputs on purpose, tell me which checks moved and update the expected values here.
- Quote numbers from the actual output. Never estimate or round them from memory.

## Rules
- Never run git commands that change the repository (add, commit, tag, push, branch, checkout, reset, stash). I commit myself. Read-only git (status, diff, log, show) is fine. When a change is done, tell me what changed and suggest a commit message.
- Everything stays in `model/model.py`. No extra modules, notebooks or config files, and no cache files on disk.
- All inputs sit in one block at the top, marked INPUTS. Do not change input values unless I ask.
- Every input value has a comment with its source, or the word ASSUMPTION or PLACEHOLDER.
- Never invent data, sources or citations. If something is missing, add a TODO comment and tell me.
- Output goes only to `outputs/<RUN_NAME>/` (`figures`, `tables` and run_log.txt), with fixed file
  names, so runs with different inputs do not overwrite each other. Never edit outputs by hand.
- Do not edit `data/`, `docs/`, `other/` or `model/model_linear.py`. `other/` holds old versions for reading only: do not run them.
- Keep `propagation = "sofar"` as the default. Keep "uniform" working as an option.
- Units: distances in m inside the code, km in tables and plots; frequency in Hz;
  levels in dB re 1 uPa, spectra in dB re 1 uPa^2/Hz, source levels at 1 m; detection threshold is an SNR in dB.
- Plots use PLOT_STYLE and the colour constants, axis labels with units, saved as PNG and PDF. No plt.show() unless SHOW is True.
- Before a large change (a new model part, restructuring, anything over about 50 lines), show a plan and wait.

## Physics to keep in mind (do not re-derive, ask if unsure)
- Munk profile: c(z) = c_axis [1 + eps (eta - 1 + exp(-eta))], eta = 2 (z - z_axis) / B,
  z_axis = 1300 m, B = 1300 m, c_axis = 1500 m/s, eps = 0.00737.
- Sound speeds: c(0) = 1548.5, c(30) = 1545.4, c(3519) = 1527.1, c(5000) = 1551.9 m/s.
  At 3519 m the bottom limits trapping, so no ray from a source at 6-30 m stays clear of the boundaries.
  At 5000 m a ray from 30 m can be trapped (it turns back near 4600 m).
- SOFAR model: depth eigenproblem (p = 0 at the surface, fluid sediment below) gives k_n and phi_n(z); TL is the
  incoherent mode sum, with Thorp absorption and sediment loss as Im(k_n). Near the source the image solution
  (direct path + surface reflection) is used where it gives less loss. It matters below about 1 km for whale and ship depths.
- The low modes sit around the axis and have almost no amplitude at 6-30 m. Whale calls and ship noise travel in the
  steeper modes that touch the seabed, so the seabed attenuation matters.
- Water depth changes the loss at 500 km strongly, but hardly the blue whale range (about 41-42 km).
- Ships are modelled at 6 m depth. The SOFAR model includes the surface reflection, so ship levels must be monopole source levels.

## Known gaps: do not fix these silently
Open input decisions (also listed in run_log.txt; do not change them unless asked):
1. Seabed attenuation 1.0 dB per wavelength is assumed. It is the largest effect in km for the blue whale (98.85 to
   42.57 km for 0.2 to 1.0); for the fin whale the detection threshold matters more. Bottom sound speed 1600 m/s
   and density 1.7 are assumed too.
2. detection_threshold = 5 dB has no source (an earlier version used 0).
3. Ship spectra must be monopole source levels and have no source yet. Most species values have no source either.
4. Blue whale band 15-40 Hz is used, the song in the source is 15-19 Hz.
5. Ambient noise: the Wenz curves are a deep-water value, used here at 10-30 m.

Model limits:
6. Modes are computed at 6 frequencies per octave and TL is interpolated in between, so small bumps in
   tl_vs_frequency are not physical. With 48 per octave the no-ship range is 42.30 km (blue) and 10.43 km (fin).
7. Above 500 Hz the geometric part keeps its 500 Hz value and only Thorp absorption grows (humpback band goes to 3000 Hz).
8. In tl_field with the source on the axis, the image solution is visible as fringes out to tens of km.
9. The seabed attenuation is varied only for species with f_max <= 100 Hz (run time).
10. Ship spectra are silent (minus infinity) outside each ship's f_min-f_max band.
11. Ranges are limited to the grid RANGES (10 m to about 3162 km, steps of 0.64 %). Longer ranges are lower limits.
12. `helmholtz_solver` only validates the uniform model: it works at one fixed depth and cannot show channel trapping.
    Do not start m = 1 at 1 m (use `helmholtz_hybrid`). Frequencies above SOLVER_MAX_FREQ raise a ValueError.
13. `data/sources.md` does not exist yet, so parameter sources are only in the comments of the INPUTS block.

## Reference
- `docs/wave_model_reference.py`: reference implementation of the SOFAR model.

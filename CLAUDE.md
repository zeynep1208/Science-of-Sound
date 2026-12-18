# SOFAR whale project: instructions for Claude Code

## Goal
One script, `model/model.py`, that in a single run writes every figure, table and check for our
report to `outputs/`. Course 4DC20 Science of Sound and Music, IEEE report of at most 5 pages.

Research question: how much does noise from a single passing ship reduce the communication range
of whale calls in the North Atlantic, and how does the SOFAR channel (depth-dependent sound speed)
change this compared with a uniform ocean? Six whale species, six ship types, ship distances 1-200 km,
two water depths (3519 m, and 5000 m as a placeholder).

## Where the project stands
- `model/model.py` is our teammate's version: uniform model (spherical to cylindrical spreading at
  r0 = 1 km plus Thorp absorption), Wenz-style ambient noise, a placeholder "weighted" SOFAR function,
  and a radial Helmholtz ODE solver that nothing calls. There is NO ray tracer and NO wave model.
- Supervisor feedback (18 Dec): the real SOFAR effect needs a wave equation with a depth-dependent
  sound speed c(z), solved so that frequency is a parameter. The final report must compare it with the
  uniform model and discuss when the uniform model is valid. The current `transmission_loss_sofar`
  idea (weights by distance to the axis) is not physics and will be replaced.
- Planned next: a normal-mode model (depth eigenproblem plus mode sum) as a third propagation option,
  "wave". Do not start it unless asked. Ray tracing is only a cross-check, if time.

## Run and check
- Run from the project root: `python model/model.py` (about 1-3 minutes with the solver check, 10-14 s with
  RUN_SOLVER_CHECK = False).
- After every change, run it and show me the CHECK lines that the script prints. Expected with the
  current inputs (uniform model, detection threshold 5 dB):
  - Uniform TL at 25 Hz: 40.00 dB at 100 m, 60.00 at 1 km, 70.03 at 10 km, 80.31 at 100 km
  - No ship, 3519 m, range_km: blue 1379.02, fin 1056.85, sei 4.01, minke 6.48, humpback 0.84, right whale 16.46
  - No ship, noise_db: blue 88.31, fin 86.50, sei 88.95, minke 91.80, humpback 96.43, right whale 92.60
  - Blue whale, container ship at 1 km: noise_db 121.98, range_km 1.59, reduction 99.88 %
  - Scenario table for one depth: 150 rows, 0 NaN (other than ship_distance_km for "none"), 0 zero ranges, 0 lower-limit rows
  - Solver vs uniform at 25 Hz (1 m to 100 km): max difference at 30 m, at 1300 m, and the difference between
    the two depths are all below 0.01 dB (currently 0.0001 dB each). If one is larger, tell me; do not tune anything.
- If a check changes and I did not ask for a change in physics or inputs, stop and tell me.
- When I change inputs on purpose, tell me which checks moved and update the expected values here.
- Quote numbers from the actual output. Never estimate or round them from memory.

## Rules
- Never run git commands that change the repository (add, commit, tag, push, branch, checkout, reset, stash). I commit myself. Read-only git (status, diff, log, show) is fine. When a change is done, tell me what changed and suggest a commit message.
- Everything stays in `model/model.py`. No extra modules, notebooks or config files.
- All inputs sit in one block at the top, marked INPUTS. Do not change input values unless I ask.
- Every input value has a comment with its source, or the word ASSUMPTION or PLACEHOLDER.
- Never invent data, sources or citations. If something is missing, add a TODO comment and tell me.
- Output goes only to `outputs/<RUN_NAME>/figures` and `outputs/<RUN_NAME>/tables`, with fixed file
  names, so runs with different inputs do not overwrite each other. Never edit outputs by hand.
- Do not edit `data/`, `docs/` or `other/`. `other/` holds old versions for reading only: do not run them.
- Keep `propagation = "uniform"` as the default and keep it working as the comparison model.
- Units: distances in m inside the code, km in tables and plots; frequency in Hz;
  levels in dB re 1 uPa, spectra in dB re 1 uPa^2/Hz, source levels at 1 m; detection threshold is an SNR in dB.
- Plots use PLOT_STYLE and the colour constants, axis labels with units, saved as PNG and PDF. No plt.show() unless SHOW is True.
- Before a large change (a new model part, restructuring, anything over about 50 lines), show a plan and wait.

## Physics to keep in mind (do not re-derive, ask if unsure)
- Munk profile: c(z) = c_axis [1 + eps (eta - 1 + exp(-eta))], eta = 2 (z - z_axis) / B,
  z_axis = 1300 m, B = 1300 m, c_axis = 1500 m/s, eps = 0.00737.
- Sound speeds: c(0) = 1548.5, c(30) = 1545.4, c(3519) = 1527.1, c(5000) = 1551.9 m/s.
  At 3519 m the bottom limits trapping, so no ray from a source at 6-30 m stays clear of the boundaries.
  At 5000 m a ray from 30 m can be trapped (it turns back near 4600 m). Results depend strongly on water
  depth, and the 5000 m value has no source.
- Thorp absorption at 25 Hz is about 0.003 dB/km, so the uniform model is almost frequency independent for baleen calls.
- The uniform model gives very long ranges for low-frequency calls (blue whale 1379 km). This is a property
  of the model (cylindrical spreading from 1 km, almost no absorption), not a bug. Do not "fix" it.
- Ships are modelled at 6 m depth. At 20 Hz that is under a tenth of a wavelength, so surface-image
  cancellation matters in reality; the uniform model ignores it.

## Known issues: do not fix these silently
1. Fixed: propagation = "sofar" no longer gives a NameError. It now calls `transmission_loss_weighted`,
   which is still only a placeholder (see 2). Values other than "uniform" or "sofar" raise a ValueError.
2. `transmission_loss_weighted` is a placeholder without a source. It is not a SOFAR model.
3. `helmholtz_solver` is a validation tool for the uniform model, not a SOFAR model. It solves
   p'' + (m/r) p' + k^2 p = 0 at one fixed depth. Depth enters through k only, so it reproduces spherical or
   cylindrical spreading plus absorption and cannot show channel trapping. `helmholtz_hybrid` runs it as
   spherical from 1 m to r0, then cylindrical from r0, because the m = 1 start condition is inaccurate at
   small k*r (do not start m = 1 at 1 m). It is slow, so frequencies above SOLVER_MAX_FREQ (200 Hz) raise a
   ValueError. RUN_SOLVER_CHECK = False skips the check; an older solver_vs_uniform figure then stays in place.
4. detection_threshold = 5 dB: the source is not confirmed (an earlier version used 0).
5. Placeholders: OCEAN_DEEP water depth 5000 m; most species and ship values have no source yet
   (see `data/sources.md`).
6. Ship spectra are silent (minus infinity) outside each ship's f_min-f_max band.
7. Ranges are limited to the grid RANGES (10 m to about 3162 km). Longer ranges are lower limits.

## Reference
- Parameter values and their sources: @data/sources.md
- Course requirements and the project brief are in `docs/`.

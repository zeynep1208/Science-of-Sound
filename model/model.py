"""
Ship noise vs. whale communication in the North Atlantic

Assumptions:
- Range-independent ocean: flat seabed and one sound speed profile, Munk's c(z)
- Transmission loss from the depth-dependent wave equation, solved with normal modes (SOFAR model, section 4.2),
  with Thorp absorption in the water and a fluid sediment below it
- Ship = point source at propeller depth; calling and listening whale both at the calling depth of the species
- Interference between modes is averaged out (incoherent mode sum), no ray tracing
- The old uniform model (spherical -> cylindrical spreading + Thorp) can still be selected with propagation = "uniform"
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import textwrap
import time
from functools import lru_cache
from scipy.integrate import solve_ivp
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eigh_tridiagonal

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import pandas as pd


# -----------------------------------------------------------------------
# 1. Data structures (the input values are in the INPUTS block below)
@dataclass
class Species:
    name: str
    nickname: str
    f_min: float             # Hz, communication band
    f_max: float             # Hz
    source_level: float      # dB re 1 uPa @ 1 m
    calling_depth: float     # m
    max_depth: float         # m
    detection_threshold: float = 0.0   # dB, SNR needed to hear the call


@dataclass
class ShipClass:
    name: str
    f_min: float             # Hz
    f_max: float             # Hz
    spectral_level: float    # dB re 1 uPa^2/Hz @ 1 m, at f_ref
    f_ref: float = 100.0     # Hz
    rolloff: float = -20.0   # dB/decade above f_ref
    depth: float = 6.0       # m, depth of the ship's noise source (propeller)


@dataclass(frozen=True)
class OceanParams:
    sofar_axis_depth: float = 1000.0   # m
    water_depth: float = 4000.0        # m
    sea_state: int = 3
    shipping_activity: float = 0.5     # 0..1
    transition_range: float = 1000.0   # m, spherical -> cylindrical
    c_axis: float = 1500.0             # m/s, sound of speed at SOFAR axis (Munk)
    scale_depth: float = 1300.0        # m, Munk scale depth B (NOT the axis depth)
    propagation: str = "sofar"         # "sofar" (normal modes, c(z)) or "uniform" (spreading + Thorp, comparison)
    bottom_sound_speed: float = 1600.0 # m/s, sediment below the water
    bottom_density: float = 1.7        # relative to water
    bottom_attenuation: float = 1.0    # dB per wavelength in the sediment


# ======================================================================
# INPUTS (edit here before each run)
# ======================================================================
RUN_NAME = "baseline"     # results go to outputs/<RUN_NAME>/; use a new name to keep the results of earlier runs
SHOW = False              # True: also open the figures in windows

# Whale species            (name, nickname, f_min (Hz), f_max (Hz), SL (dB re 1 uPa @ 1 m), call depth (m), max depth (m), DT (SNR in dB))
# PLACEHOLDER values, TODO: add a source for each. The source of detection_threshold = 5 dB is not confirmed.
SPECIES: list[Species] = [
    Species(name="Balaenoptera musculus",       nickname= "Blue whale",                 f_min=15,   f_max=40,   source_level=189, calling_depth=30, max_depth=500, detection_threshold=5),
    Species(name="Balaenoptera physalus",       nickname= "Fin whale",                  f_min=15,   f_max=30,   source_level=185, calling_depth=20, max_depth=470, detection_threshold=5),
    Species(name="Balaenoptera borealis",       nickname= "Sei Whale",                  f_min=30,   f_max=80,   source_level=160, calling_depth=15, max_depth=300, detection_threshold=5),
    Species(name="Balaenoptera acutorostrata",  nickname= "Minke Whale",                f_min=50,   f_max=400,  source_level=165, calling_depth=20, max_depth=250, detection_threshold=5),
    Species(name="Megaptera novaeangliae",      nickname= "Humpback Whale",             f_min=80,   f_max=3000, source_level=160, calling_depth=20, max_depth=616, detection_threshold=5),
    Species(name="Eubalaena glacialis",         nickname= "North Atlantic Right Whale", f_min=50,   f_max=510,  source_level=170, calling_depth=10, max_depth=300, detection_threshold=5),]

# Ship types               (name, f_min (Hz), f_max (Hz), spectral level (dB re 1 uPa^2/Hz @ 1 m, at f_ref), f_ref (Hz), rolloff (dB/decade))
# PLACEHOLDER values, TODO: add a source for each. Source depth is the ShipClass default (6 m, ASSUMPTION); add depth=... to change it per ship.
SHIPS: list[ShipClass] = [
    ShipClass(name="Cruise ship",                    f_min=20,  f_max=10000,  spectral_level=162,  f_ref=63,  rolloff=-22),
    ShipClass(name="Container ship",                 f_min=10,  f_max=20000,  spectral_level=168,  f_ref=50,  rolloff=-20),
    ShipClass(name="Tankers",                        f_min=10,  f_max=10000,  spectral_level=164,  f_ref=50,  rolloff=-21),
    ShipClass(name="Bulk carriers",                  f_min=15,  f_max=10000,  spectral_level=162,  f_ref=60,  rolloff=-20),
    ShipClass(name="Fishing vessels",                f_min=50,  f_max=20000,  spectral_level=146,  f_ref=125, rolloff=-18),
    ShipClass(name="Offshore and Research vessels",  f_min=20,  f_max=50000,  spectral_level=158,  f_ref=100, rolloff=-19),]

# Ocean                    (c_axis, scale_depth and propagation are the OceanParams defaults)
OCEAN = OceanParams(
    sofar_axis_depth=1300,     # m, TODO: source
    water_depth=3519,          # m, TODO: source
    sea_state= 3,              # ASSUMPTION
    shipping_activity= 0.5,    # 0..1, ASSUMPTION
    transition_range=1000,     # m, spherical -> cylindrical, ASSUMPTION (uniform model only)
    propagation="sofar",       # main model: normal modes with the Munk c(z)
    bottom_sound_speed=1600,   # m/s, ASSUMPTION: silt, about 1.05 x water sound speed (typical value; check against a source)
    bottom_density=1.7,        # relative to water, ASSUMPTION: silt
    bottom_attenuation=1.0,    # dB per wavelength, ASSUMPTION: silt
)
OCEAN_UNIFORM = replace(OCEAN, propagation="uniform")   # old model (independent of depth), not used by main()

# Wave model (normal modes) numerics, ASSUMPTION
WAVE_MAX_FREQ = 500.0             # Hz; above this the geometric part keeps its 500 Hz value and only Thorp absorption grows
WAVE_MIN_FREQ = 10.0              # Hz; below this the 10 Hz value is used
WAVE_FREQS_PER_OCTAVE = 6         # frequencies at which modes are computed; TL is interpolated in between
WAVE_POINTS_PER_WAVELENGTH = 10   # depth grid step = (1500 m/s / f) / this
WAVE_SEDIMENT_WAVELENGTHS = 10    # thickness of the sediment layer in the model, in sediment wavelengths

# Scenario settings (what run_scenarios loops over), all ASSUMPTION
SHIP_DISTANCES = [1_000, 10_000, 50_000, 200_000]   # m
FREQUENCIES = np.logspace(0, 4.5, 500)              # Hz, 1 Hz .. ~30 kHz
RANGES = np.logspace(1, 6.5, 2000)                  # m, 10 m .. ~3000 km
SPECTRA_LISTENER_DEPTH = 30.0                       # m, listening whale in spectra_overlap
HEATMAP_DISTANCES = [1_000, 10_000]                 # m, ship distances in reduction_heatmap

# Ship distance sweep and example figure
SWEEP_DISTANCES = np.geomspace(1_000, 3_000_000, 60)   # m, ship-to-whale distance, ASSUMPTION
NO_EFFECT_PCT = 95             # % of the no-ship range, ASSUMPTION, arbitrary threshold (99 % is within one range-grid step of 0.64 %)
EXAMPLE_SHIP = "Container ship"                                     # ASSUMPTION, a name from SHIPS
EXAMPLE_SPECIES = ["Blue whale", "North Atlantic Right Whale"]      # ASSUMPTION, two nicknames from SPECIES

# Sensitivity of the no-ship range: one parameter is varied, the others keep their value above. All ASSUMPTION
SENS_DT = [0, 5, 10]                         # dB, detection threshold (SNR), same for all species
SENS_SEA_STATE = [0, 1, 2, 3, 4, 5, 6]
SENS_BOTTOM_ATT = [0.2, 0.5, 1.0]            # dB per wavelength, sediment attenuation
SENS_BOTTOM_FMAX = 100                       # Hz, vary the sediment attenuation only for species with f_max up to this (new modes are needed, slow at high f)

# Depth effect figure (one low-frequency species, so it stays fast), all ASSUMPTION
DEPTH_EFFECT_SPECIES = "Blue whale"                             # a nickname from SPECIES
DEPTH_EFFECT_LISTENERS = [30, 100, 200, 300, 500]               # m, listener depth
DEPTH_EFFECT_WATER = [3000, 3500, 4000, 4500, 5000, 5500]       # m, water depth
DEPTH_EFFECT_TL_FREQ = 25.0                                     # Hz
DEPTH_EFFECT_TL_RANGE = 500_000                                 # m

# Helmholtz solver check (validation of the old uniform model, adds about 1 to 3 minutes to a run)
RUN_SOLVER_CHECK = False       # True: run it and redraw solver_vs_uniform
SOLVER_CHECK_FREQS = [25.0]    # Hz, ASSUMPTION (inside the blue and fin whale call bands); the figure shows the first one
SOLVER_MAX_FREQ = 200.0        # Hz, ASSUMPTION: the solver is too slow above this

# END OF INPUTS
# ======================================================================

# Output folders, relative to this file, so the script can be started from anywhere
ROOT = Path(__file__).resolve().parent.parent
RUN_DIR = ROOT / "outputs" / RUN_NAME
FIG_DIR = RUN_DIR / "figures"
TABLE_DIR = RUN_DIR / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------
# 2. Ocean model
def sound_speed_profile(z, ocean):   # Munk's c(z), m/s
    # Using Munk's profile (defined in literature - from OALIB Acoustics)
    epsilon = 0.00737                                                   # Perturbation parameter
    z_bar = (2*(z-ocean.sofar_axis_depth))/ocean.scale_depth            # Scaled depth around the axis (scale depth B = 1300 m, NOT the axis depth)
    c_z = ocean.c_axis*(1+epsilon*(z_bar - 1 + np.exp(-z_bar)))         # The profile equation

    return c_z

    # Using linear profile
    # c(z) = c0 + g*z
    # c0 is c at z=0 (depends on water temperature)
    # g is the gradient, dc/dz

# ----------------------------------------------------------------------
# Helpers (levels in dB)
def integrate(y, x, axis=-1):         # trapezoid rule (works for numpy 1.x and 2.x)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    return trap(y, x, axis=axis)


def db_sum(*levels):                  # add levels in POWER, not in dB: 10*log10(sum(10^(L/10)))
    power = sum(10**(np.asarray(L, dtype=float)/10) for L in levels)
    with np.errstate(divide="ignore"):
        return 10*np.log10(power)


def band_level(spectrum_db, f, axis=-1):   # spectrum level (dB re 1 uPa^2/Hz) -> band level (dB re 1 uPa) over f
    with np.errstate(divide="ignore"):
        return 10*np.log10(integrate(10**(np.asarray(spectrum_db, dtype=float)/10), f, axis=axis))


def band_frequencies(species, n=200):      # frequency grid over the call band (log spaced)
    return np.logspace(np.log10(species.f_min), np.log10(species.f_max), n)


def thorp_absorption(f):                   # Thorp absorption, dB/km, f in Hz
    fk = np.asarray(f, dtype=float)/1000
    return 0.11*fk**2/(1 + fk**2) + 44*fk**2/(4100 + fk**2) + 2.75e-4*fk**2 + 0.003


def transmission_loss(r, f, ocean, z_src=None, z_rcv=None):   # single entry point for all losses
    if ocean.propagation == "uniform":
        return transmission_loss_homogeneous(r, f, ocean)
    if ocean.propagation == "sofar":
        return transmission_loss_sofar(r, f, ocean, z_src, z_rcv)
    raise ValueError(f"propagation must be 'uniform' or 'sofar', not {ocean.propagation!r}")

# ----------------------------------------------------------------------
# 3. Source models
def whale_source(species, n=200):           # source level + call band
    # Returns f [Hz] and spectrum level [dB re 1 uPa^2/Hz @ 1 m]
    # Flat spectrum over the band, scaled so that integrating over the band gives the broadband source level
    f = band_frequencies(species, n)
    bandwidth = species.f_max - species.f_min
    spectrum = species.source_level - 10*np.log10(bandwidth) * np.ones_like(f)

    return f, spectrum


def ship_source(ship, f):                   # spectrum level per Hz, -inf outside band
    f = np.asarray(f, dtype=float)
    # Flat below f_ref, rolling off with 'rolloff' dB per decade above f_ref
    level = ship.spectral_level + ship.rolloff * np.log10(np.maximum(f, ship.f_ref)/ship.f_ref)
    in_band = (f >= ship.f_min) & (f <= ship.f_max)

    return np.where(in_band, level, -np.inf)

# ----------------------------------------------------------------------
# 4. Propagation
#
# Constant c  ->  Helmholtz equation   p'' + k^2 p = 0,  k = w/c  (one number)
#                 -> only geometric spreading (spherical, then cylindrical by a guess at r0) + absorption.
#                 This is the uniform model below; section 4.1 checks it with a numerical solution.
# c depends on depth -> k(z) = w/c(z)   ->   laplacian(p) + (w/c(z))^2 p = 0
#                 -> sound bends towards low c (Snell's law) and can be trapped around the SOFAR axis.
#                 This is the SOFAR model in section 4.2, the one main() uses.
#
# Geometry: the axis is at 1300 m, the whales call at 10-30 m and the ships are at 6 m, so every source and
# receiver is far above the axis. Their sound is carried by the steeper modes, which also touch the seabed in
# 3519 m of water. Depths therefore matter: transmission_loss(r, f, ocean, z_src, z_rcv), all in m.
# r of shape (n, 1) and f of shape (1, m) give a result of shape (n, m).

def transmission_loss_homogeneous(r, f, ocean):  # spreading + Thorp absorption
    # Spreading
    r_not = ocean.transition_range
    spherical_loss = 20*np.log10(r)
    cylindrical_loss = 20*np.log10(r_not) + 10*np.log10(r/r_not)   # continues from the spherical loss at r_not

    geometrical_loss = np.where(r <= r_not, spherical_loss, cylindrical_loss)          # if statement (works with arrays) to see which geometry to use

    # Thorp
    alpha = thorp_absorption(f)          # dB/km

    total_loss = geometrical_loss + (r/1000 * alpha)                                   # spreading + Thorp's absorption

    return total_loss

# ----------------------------------------------------------------------
# 4.1 Helmholtz equation 

def wave_number(f, z, ocean): 
    """Complex wavenumber k [rad/m] at one depth z; the imaginary part is the Thorp absorption."""
    k = (2*np.pi*f)/sound_speed_profile(z, ocean)           # Real wavenumber k [rad/m] using depth-dependent sound speed c(z)
    k_complex = k + 1j*thorp_absorption(f)/8.686/1000       # Imaginary part adds Thorp absorption (converted from dB/km to Np/m)

    return k_complex


def ode_couple(r, s, f, z, ocean, m):
    """Right-hand side of p'' + (m/r) p' + k^2 p = 0 as a first-order system, at one fixed depth z."""
    # m = 2: spherical, m = 1: cylindrical 
    if m not in (1, 2):
        raise ValueError("m must be 2 (spherical) or 1 (cylindrical)")

    # Reduce 2nd-order ODE in r to a 1st-order system: s = [p, dp/dr]
    p, dp = s                                    
    k = wave_number(f, z, ocean)

    # nabla^2 of pressure + k^2 * pressure = 0
    # This translates then to: p'' + m/r*p' + k^2p = 0
    # So s' = - m/r*p' - k^2p
    return [dp, -m/r*dp - k**2*p]


def helmholtz_solver(r_final, f, z, ocean, m, r_zero=1.0, p_zero=1.0):
    """Solve the radial Helmholtz equation at ONE fixed depth z.

    Validation tool for the uniform model, NOT a SOFAR model: depth enters only through k = w/c(z), which is
    constant along r, so the result is spherical (m = 2) or cylindrical (m = 1) spreading plus absorption.
    It cannot show sound being trapped in the channel.
    For m = 1 the start slope is only accurate when k*r_zero >> 1, so do not start it at 1 m (see helmholtz_hybrid).
    """
    # Solves the radially reduced Helmholtz equation p'' + (m/r)p' + k^2 p = 0
    # where p is pressure and depends of (r,t) -> t is made constant

    # r_final is the final distance -> end of integration
    # m is "what geometry we are using"
    # r_zero is the initial distance -> start of integration
    # p_zero is the initial pressure at r0. Used as amplitude reference integrating to calculate TL later!!

    if r_zero <= 0 or r_final <= r_zero:
        raise ValueError("Is needed that 0 < r0 < rfinal to integrate.")
    
    # m = 2: spherical, m = 1: cylindrical 
    if m not in (1, 2):
        raise ValueError("m must be 2 (spherical) or 1 (cylindrical)")

    steps_r = np.geomspace(r_zero, r_final, 300)                       # Integration steps to create graph 

    dp_zero = (1j*wave_number(f, z, ocean) - (m/2)/r_zero) * p_zero    # First derivative with oscillation, absorption and geometry, scaled by p_zero
    y_zero = np.array([p_zero, dp_zero], dtype=complex)                # p_zero and dp_zero in a vector

    # Small tolerance for accuracy 
    solver = solve_ivp(lambda r, s: ode_couple(r, s, f, z, ocean, m), (r_zero, r_final), y_zero, t_eval=steps_r, rtol=1e-9, atol=1e-16)

    if not solver.success: 
        raise RuntimeError(solver.message)

    return solver.t, solver.y[0]


def helmholtz_hybrid(f, z, r_final, ocean):
    """Spherical, then cylindrical Helmholtz solution at one depth z. Returns r [m] and complex p (p = 1 at 1 m)."""
    # Stage 1: spherical (m = 2) from 1 m to r0 = transition_range.
    # Stage 2: cylindrical (m = 1) from r0 to r_final, with p continuous at r0. helmholtz_solver starts it with
    #          dp = (1j*k - 1/(2*r0))*p, which is accurate here because k*r0 is about 100 at 25 Hz (at 1 m it is only 0.1).
    if f > SOLVER_MAX_FREQ:
        raise ValueError(f"f = {f:g} Hz: the Helmholtz solver is too slow above SOLVER_MAX_FREQ = {SOLVER_MAX_FREQ:g} Hz")

    r0 = ocean.transition_range
    r_sph, p_sph = helmholtz_solver(r0, f, z, ocean, m=2)
    r_cyl, p_cyl = helmholtz_solver(r_final, f, z, ocean, m=1, r_zero=r0, p_zero=p_sph[-1])

    return np.concatenate([r_sph, r_cyl[1:]]), np.concatenate([p_sph, p_cyl[1:]])    # r0 is in both stages, keep it once


def solver_vs_uniform_check(ocean, depths=(30.0, 1300.0), r_final=100_000.0):    # validation: solver TL vs uniform TL, 1 m .. r_final
    # Returns one dict per frequency (empty list if RUN_SOLVER_CHECK is False); all TL and differences in dB
    if not RUN_SOLVER_CHECK:
        return []

    checks = []
    for f in SOLVER_CHECK_FREQS:
        tl_solver = {}
        for z in depths:
            r, p = helmholtz_hybrid(f, z, r_final, ocean)                      # same r for every depth
            tl_solver[z] = -20*np.log10(np.abs(p))
        tl_uniform = transmission_loss_homogeneous(r, f, ocean)
        checks.append(dict(f=f, r=r, tl_uniform=tl_uniform, tl_solver=tl_solver,
                           max_diff={z: np.max(np.abs(tl - tl_uniform)) for z, tl in tl_solver.items()},
                           depth_diff=np.max(np.abs(tl_solver[depths[0]] - tl_solver[depths[1]]))))
    return checks

# ----------------------------------------------------------------------
# 4.2 SOFAR model: normal modes of the depth-dependent wave equation
#
# Helmholtz equation with c = c(z), point source at depth z_s, cylindrical coordinates:
#     (1/r) d/dr(r dp/dr) + rho d/dz((1/rho) dp/dz) + (w/c(z))^2 p = -delta(r) delta(z - z_s) / (2 pi r)
# Separation p(r, z) = sum_n phi_n(z) R_n(r) gives
#   depth:  rho d/dz((1/rho) dphi_n/dz) + ((w/c(z))^2 - k_n^2) phi_n = 0      (eigenproblem: k_n, phi_n)
#   range:  R_n'' + (1/r) R_n' + k_n^2 R_n = 0                                (= ode_couple with m = 1, k = k_n)
# Boundaries: p = 0 at the sea surface; water over a fluid sediment (BOTTOM_*), with a pressure-release
# false bottom WAVE_SEDIMENT_WAVELENGTHS sediment wavelengths below the seabed. Only modes with phase speed
# w/k_n below the sediment sound speed are kept (trapped modes; steeper sound leaks into the seabed).
# Frequency enters through w = 2 pi f, so k_n, phi_n and the number of modes all depend on frequency.
#
# Loss: incoherent mode sum (interference between modes averaged out, suited to band levels):
#     TL = -10 log10( (2 pi / r) * sum_n phi_n(z_s)^2 phi_n(z_r)^2 exp(-2 Im(k_n) r) / Re(k_n) )      [dB re 1 m]
# Im(k_n) = attenuation by perturbation: (1/k_n) * integral of (w/c) alpha(z) phi_n^2 / rho dz,
#     alpha = Thorp absorption in the water, BOTTOM_ATTENUATION in the sediment (Np/m).
# Near the source the incoherent mode sum is not valid (the sound has not spread over depth yet), so the
# image solution (direct path + surface reflection, Lloyd's mirror) is used where it gives less loss.

def mode_ocean(ocean):                       # only the fields the modes depend on, so other changes (sea state, ...) reuse the modes
    return OceanParams(sofar_axis_depth=ocean.sofar_axis_depth, water_depth=ocean.water_depth, c_axis=ocean.c_axis,
                       scale_depth=ocean.scale_depth, bottom_sound_speed=ocean.bottom_sound_speed,
                       bottom_density=ocean.bottom_density, bottom_attenuation=ocean.bottom_attenuation)


def ocean_sound_speed(z, ocean):             # c(z) in the water, c_bottom below the seabed
    z = np.asarray(z, dtype=float)
    return np.where(z < ocean.water_depth, sound_speed_profile(np.minimum(z, ocean.water_depth), ocean), ocean.bottom_sound_speed)


def wave_frequencies():                      # frequencies at which the modes are computed, Hz
    n = int(round(np.log2(WAVE_MAX_FREQ/WAVE_MIN_FREQ)*WAVE_FREQS_PER_OCTAVE)) + 1
    return np.geomspace(WAVE_MIN_FREQ, WAVE_MAX_FREQ, n)


def mode_depths(ocean, *extra):              # depths (m) at which mode shapes are stored: every source and receiver of a run
    depths = {s.depth for s in SHIPS} | {sp.calling_depth for sp in SPECIES} | {ocean.sofar_axis_depth, 25.0} | set(extra)
    return tuple(sorted(float(d) for d in depths))


@lru_cache(maxsize=None)
def normal_modes(f, ocean, depths):
    """Trapped modes at frequency f (Hz). Returns k_n (complex, rad/m) and phi_n at 'depths' (shape len(depths) x n_modes),
    normalised so that the integral of phi_n^2 / rho over depth is 1 (rho = 1 in water)."""
    return solve_modes(f, ocean, depths)


def solve_modes(f, ocean, depths):           # the eigenproblem itself (called by normal_modes)
    w = 2*np.pi*f
    dz = (1500.0/f)/WAVE_POINTS_PER_WAVELENGTH
    n_water = int(np.ceil(ocean.water_depth/dz))
    dz = ocean.water_depth/n_water                                           # seabed exactly on a grid point
    n_sed = int(np.ceil(WAVE_SEDIMENT_WAVELENGTHS*ocean.bottom_sound_speed/f/dz))
    z = np.arange(1, n_water + n_sed + 1)*dz                                 # p = 0 at z = 0 and at z = (N+1) dz
    z_half = (np.arange(z.size + 1) + 0.5)*dz                                # between grid points
    inv_rho = np.where(z_half < ocean.water_depth, 1.0, 1/ocean.bottom_density)
    above, below = inv_rho[:-1], inv_rho[1:]
    K2_above = (w/ocean_sound_speed(z - dz/2, ocean))**2
    K2_below = (w/ocean_sound_speed(z + dz/2, ocean))**2

    # Finite differences: A phi = k^2 B phi, made symmetric with psi = sqrt(B) phi -> one tridiagonal eigenproblem
    b = (above + below)/2
    diag = (-(above + below)/dz**2 + (above*K2_above + below*K2_below)/2)/b
    off = (inv_rho[1:-1]/dz**2)/np.sqrt(b[:-1]*b[1:])
    k2_cut = (w/ocean.bottom_sound_speed)**2                                 # trapped: phase speed < bottom sound speed
    k2, psi = eigh_tridiagonal(diag, off, select="v", select_range=(k2_cut, 1.0001*max(K2_above.max(), K2_below.max())), lapack_driver="stemr")
    phi = psi/np.sqrt(b)[:, None]/np.sqrt(dz)
    k_real = np.sqrt(k2)

    # Attenuation (perturbation theory), alpha in Np/m
    alpha = np.where(z < ocean.water_depth, thorp_absorption(f)/8686.0, ocean.bottom_attenuation*f/(8.686*ocean.bottom_sound_speed))
    k_im = ((b*(w/ocean_sound_speed(z, ocean))*alpha*dz) @ phi**2)/k_real

    z0, phi0 = np.concatenate([[0.0], z]), np.vstack([np.zeros(phi.shape[1]), phi])   # phi = 0 at the surface
    phi_at = np.array([[np.interp(d, z0, phi0[:, n]) for n in range(phi.shape[1])] for d in depths]).reshape(len(depths), -1)
    return k_real + 1j*k_im, phi_at


@lru_cache(maxsize=None)
def sofar_tl_row(f, z_src, z_rcv, ocean):    # incoherent mode-sum TL (dB) at one mode frequency, on the RANGES grid
    ocean = mode_ocean(ocean)
    depths = mode_depths(ocean, z_src, z_rcv)
    k, phi = normal_modes(f, ocean, depths)
    s, rcv = phi[depths.index(float(z_src))], phi[depths.index(float(z_rcv))]
    weight = (s**2*rcv**2/k.real)[None, :]*np.exp(-2*k.imag[None, :]*RANGES[:, None])
    return -10*np.log10(2*np.pi/RANGES*weight.sum(axis=1) + 1e-300)


def image_tl(r, f, z_src, z_rcv, ocean):     # direct path + surface reflection (Lloyd's mirror) + Thorp, dB
    k = 2*np.pi*f/sound_speed_profile(z_src, ocean)
    r1 = np.sqrt(r**2 + (z_src - z_rcv)**2)
    r2 = np.sqrt(r**2 + (z_src + z_rcv)**2)
    with np.errstate(divide="ignore"):
        return -20*np.log10(np.abs(np.exp(1j*k*r1)/r1 - np.exp(1j*k*r2)/r2)) + r/1000*thorp_absorption(f)


def transmission_loss_sofar(r, f, ocean, z_src, z_rcv):   # SOFAR model: normal modes with c(z); r in m, f in Hz, depths in m
    if z_src is None or z_rcv is None:
        raise ValueError("the SOFAR model needs a source and a receiver depth")
    r, f = np.broadcast_arrays(np.asarray(r, dtype=float), np.asarray(f, dtype=float))
    grid = wave_frequencies()
    f_mode = np.clip(f, grid[0], grid[-1])
    # Only the mode frequencies that bracket the requested ones are computed
    lo = max(np.searchsorted(grid, f_mode.min(), side="right") - 1, 0)
    hi = min(np.searchsorted(grid, f_mode.max(), side="left"), grid.size - 1)
    sub = grid[lo:hi + 1]
    table = np.array([sofar_tl_row(fg, float(z_src), float(z_rcv), ocean) for fg in sub])
    log_r = np.log10(np.clip(r, RANGES[0], RANGES[-1]))
    if sub.size == 1:
        tl_modes = np.interp(log_r, np.log10(RANGES), table[0])
    else:
        interp = RegularGridInterpolator((np.log10(sub), np.log10(RANGES)), table)
        tl_modes = interp(np.stack([np.log10(f_mode), log_r], axis=-1).reshape(-1, 2)).reshape(r.shape)
    tl_modes = tl_modes + (thorp_absorption(f) - thorp_absorption(f_mode))*r/1000   # outside the mode frequencies: only absorption changes

    return np.minimum(tl_modes, image_tl(r, f, z_src, z_rcv, ocean))           # near the source the image solution gives less loss


def tl_field(r, z, f, ocean, z_src):         # SOFAR model TL (dB) on a depth x range grid, shape (len(z), len(r)); modes solved once, at f itself
    k, phi = normal_modes(f, mode_ocean(ocean), (float(z_src),) + tuple(float(d) for d in z))
    travel = (phi[0]**2/k.real)[None, :]*np.exp(-2*k.imag[None, :]*r[:, None])      # ranges x modes
    tl_modes = -10*np.log10(2*np.pi/r[None, :]*(phi[1:]**2 @ travel.T) + 1e-300)
    return np.minimum(tl_modes, image_tl(r[None, :], f, z_src, z[:, None], ocean))


def check_sofar_model(ocean, f=25.0):        # numbers that show the mode solver is right, see CLAUDE.md
    w = 2*np.pi*f
    k, _ = normal_modes(f, mode_ocean(ocean), mode_depths(ocean))
    c_limit = min(sound_speed_profile(0.0, ocean), sound_speed_profile(ocean.water_depth, ocean))
    n_refracted = int(np.sum(w/k.real < c_limit))                             # modes that touch neither surface nor seabed
    z = np.linspace(0, ocean.water_depth, 200_001)
    wkb = integrate(np.sqrt(np.clip((w/sound_speed_profile(z, ocean))**2 - (w/c_limit)**2, 0, None)), z)/np.pi
    axis = ocean.sofar_axis_depth
    tl = lambda r, zs, zr: float(transmission_loss_sofar(r, f, ocean, zs, zr))
    return dict(f=f, n_modes=int(k.size), n_refracted=n_refracted, wkb=wkb, c_limit=c_limit,
                axis_100km=tl(100_000, axis, axis), axis_slope=tl(1_000_000, axis, axis) - tl(100_000, axis, axis),
                whale=[tl(r, 30.0, 30.0) for r in (1_000, 10_000, 100_000)])

# ----------------------------------------------------------------------
# 5. Ambient noise
SEA_STATE_TO_WIND = {0: 0.5, 1: 2.0, 2: 4.0, 3: 6.0, 4: 8.5, 5: 11.0, 6: 14.0}   # m/s, approximate (sea state 0..6)


def ambient_components(f, ocean):            # the 4 Wenz-style components, dB re 1 uPa^2/Hz
    # Empirical formulas (Coates / Lurton), f in kHz
    fk = np.asarray(f, dtype=float)/1000
    wind_speed = SEA_STATE_TO_WIND[ocean.sea_state]
    D = ocean.shipping_activity                                                       # 0 (light) .. 1 (heavy)

    return {                                                                          # Formalus from Coates/Lurton
        "turbulence": 17 - 30*np.log10(fk),                                           # dominant < 10 Hz
        "shipping":   40 + 20*(D - 0.5) + 26*np.log10(fk) - 60*np.log10(fk + 0.03),   # dominant 10 - 200 Hz (distant ships)
        "wind":       50 + 7.5*np.sqrt(wind_speed) + 20*np.log10(fk) - 40*np.log10(fk + 0.4),   # dominant 200 Hz - 50 kHz
        "thermal":    -15 + 20*np.log10(fk),                                          # dominant > 50 kHz
    }


def ambient_noise(f, ocean):                 # Wenz-style, no ship
    return db_sum(*ambient_components(f, ocean).values())


def noise_with_ship(f, ship, r, ocean, listener_depth=None):
    # Spectrum level at the receiver: ambient + ship at distance r (ship=None -> ambient only)
    # Integrating over the call band is done in noise_level_in_band (see metrics)
    amb = ambient_noise(f, ocean)
    if ship is None:
        return amb

    ship_received = ship_source(ship, f) - transmission_loss(r, f, ocean, z_src=ship.depth, z_rcv=listener_depth)
    return db_sum(amb, ship_received)


# ----------------------------------------------------------------------
# 6. Metrics
def noise_level_in_band(species, ocean, ship=None, r_ship=None):   # noise in the call band, dB re 1 uPa
    f = band_frequencies(species)
    return band_level(noise_with_ship(f, ship, r_ship, ocean, listener_depth=species.calling_depth), f)


def received_level(species, r, ocean, z_rcv=None):      # call level at distance r, dB re 1 uPa (band-integrated)
    # z_rcv: depth of the listening whale (m), by default the calling depth
    z_rcv = species.calling_depth if z_rcv is None else z_rcv
    f, spectrum = whale_source(species)
    r = np.atleast_1d(np.asarray(r, dtype=float))
    tl = transmission_loss(r[:, None], f[None, :], ocean, z_src=species.calling_depth, z_rcv=z_rcv)

    return band_level(spectrum[None, :] - tl, f, axis=-1)


def snr(species, r, noise, ocean):                 # SL - TL - NL (in call band, dB)
    return received_level(species, r, ocean) - noise


def communication_range(species, noise, ocean, ranges=RANGES, mode="contiguous"):   # largest r with SNR >= threshold
    # mode "contiguous": the range up to where SNR FIRST drops below the threshold (safe choice when TL is not monotonic, e.g. SOFAR)
    # mode "max":        the largest range where SNR is above the threshold anywhere
    # If the call is still heard at the end of 'ranges', the last range is returned (so it is a lower limit)
    return range_from_snr(snr(species, ranges, noise, ocean), species.detection_threshold, ranges, mode)


def range_from_snr(snr_db, threshold, ranges=RANGES, mode="contiguous"):   # the range search of communication_range, for an SNR that is already known
    ok = snr_db >= threshold
    if not ok[0]:
        return 0.0
    if mode == "max":
        return ranges[ok][-1]

    failing = np.flatnonzero(~ok)
    if failing.size == 0:
        return ranges[-1]

    return ranges[failing[0] - 1]


def range_reduction(range_clean, range_ship):      # % loss with ship
    if range_clean <= 0:
        return np.nan

    return 100*(1 - range_ship/range_clean)


# ----------------------------------------------------------------------
# 7. Scenarios
def run_scenarios(species_list=None, ships=None, distances=None, ocean=None):    # species x ship type x distance (x depth) -> DataFrame
    species_list = SPECIES if species_list is None else species_list
    ships = SHIPS if ships is None else ships
    distances = SHIP_DISTANCES if distances is None else distances
    ocean = OCEAN if ocean is None else ocean

    rows = []
    for sp in species_list:
        # Baseline: ambient noise only
        noise_clean = noise_level_in_band(sp, ocean)
        range_clean = communication_range(sp, noise_clean, ocean)
        rows.append(dict(species=sp.name, ship="none", ship_distance_km=np.nan,
                         noise_db=noise_clean, range_km=range_clean/1000, reduction_pct=0.0,
                         range_is_lower_limit=range_clean >= RANGES[-1]))

        # With a ship
        for ship in ships:
            for d in distances:
                noise = noise_level_in_band(sp, ocean, ship, d)
                range_ship = communication_range(sp, noise, ocean)
                rows.append(dict(species=sp.name, ship=ship.name, ship_distance_km=d/1000,
                                 noise_db=noise, range_km=range_ship/1000,
                                 reduction_pct=range_reduction(range_clean, range_ship),
                                 range_is_lower_limit=range_ship >= RANGES[-1]))

    return pd.DataFrame(rows)


def run_sweep(ocean=None):                   # species x ship type x SWEEP_DISTANCES -> DataFrame
    ocean = OCEAN if ocean is None else ocean

    rows = []
    for sp in SPECIES:
        call = received_level(sp, RANGES, ocean)                               # does not depend on the ship, so compute it once
        range_clean = range_from_snr(call - noise_level_in_band(sp, ocean), sp.detection_threshold)
        for ship in SHIPS:
            for d in SWEEP_DISTANCES:
                noise = noise_level_in_band(sp, ocean, ship, d)
                range_ship = range_from_snr(call - noise, sp.detection_threshold)
                rows.append(dict(species=sp.name, ship=ship.name, ship_distance_km=d/1000, noise_db=noise, range_km=range_ship/1000,
                                 range_pct=100*range_ship/range_clean if range_clean > 0 else np.nan))

    return pd.DataFrame(rows)


def no_effect_table(sweep):                  # smallest ship distance with range_pct >= NO_EFFECT_PCT, per species and ship type
    rows = []
    for (species, ship), sub in sweep.groupby(["species", "ship"], sort=False):
        reached = sub[sub.range_pct >= NO_EFFECT_PCT]
        rows.append(dict(species=species, ship=ship, no_effect_distance_km=reached.ship_distance_km.min(),    # NaN if not reached
                         range_pct_at_max_distance=sub.loc[sub.ship_distance_km.idxmax(), "range_pct"]))

    return pd.DataFrame(rows)


def run_sensitivity(ocean=None):             # no-ship range for variations of one parameter at a time -> DataFrame
    ocean = OCEAN if ocean is None else ocean
    variants = ([("detection_threshold_db", v, [replace(sp, detection_threshold=v) for sp in SPECIES], ocean) for v in SENS_DT]
                + [("sea_state", v, SPECIES, replace(ocean, sea_state=v)) for v in SENS_SEA_STATE]
                + [("bottom_attenuation_db_per_wavelength", v, [sp for sp in SPECIES if sp.f_max <= SENS_BOTTOM_FMAX],
                    replace(ocean, bottom_attenuation=v)) for v in SENS_BOTTOM_ATT])

    rows = []
    for parameter, value, species_list, oc in variants:
        for sp in species_list:
            noise = noise_level_in_band(sp, oc)
            r = communication_range(sp, noise, oc)
            rows.append(dict(parameter=parameter, value=value, species=sp.name, noise_db=noise, range_km=r/1000,
                             range_is_lower_limit=r >= RANGES[-1]))

    return pd.DataFrame(rows)


def run_depth_effect(ocean=None):            # DEPTH_EFFECT_SPECIES without a ship -> two DataFrames: vs listener depth, vs water depth
    ocean = OCEAN if ocean is None else ocean
    sp = next(s for s in SPECIES if s.nickname == DEPTH_EFFECT_SPECIES)
    noise = noise_level_in_band(sp, ocean)                                     # the ambient noise model does not depend on depth

    def clean_range_km(oc, z_rcv):
        return range_from_snr(received_level(sp, RANGES, oc, z_rcv) - noise, sp.detection_threshold)/1000

    listener = pd.DataFrame([dict(listener_depth_m=z, range_km=clean_range_km(ocean, z)) for z in DEPTH_EFFECT_LISTENERS])
    rows = []
    for depth in DEPTH_EFFECT_WATER:
        oc = replace(ocean, water_depth=float(depth))
        tl = transmission_loss(DEPTH_EFFECT_TL_RANGE, DEPTH_EFFECT_TL_FREQ, oc, z_src=sp.calling_depth, z_rcv=sp.calling_depth)
        rows.append(dict(water_depth_m=depth, tl_db=float(tl), range_km=clean_range_km(oc, sp.calling_depth)))
    return listener, pd.DataFrame(rows)

# ----------------------------------------------------------------------
# 8. Plots
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"            # text, secondary text, gridlines, axes
SHIP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # fixed order: one colour per ship in SHIPS
SPECIES_COLORS = SHIP_COLORS                                                 # same hex values, fixed order: one colour per species in SPECIES
SHIP_STYLES = ["-", "-", "-", (0, (4, 3)), "-", "-", "-"]                     # bulk carriers dashed: they coincide with the cruise ship at 20-60 Hz
LABEL_BOX = dict(boxstyle="square,pad=0.1", facecolor="white", edgecolor="none")   # keeps gridlines out of the text
DISTANCE_COLORS = ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3"]                # one hue, closer ship = darker
HEAT_COLORS = ["#f2f7fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]         # sequential, same hue as DISTANCE_COLORS, more = darker
BAND_COLOR = "#9c9c9c"                                                       # neutral, so call bands don't look like a ship

PLOT_STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
}


def model_label(ocean):     # propagation model, for the plot titles
    if ocean.propagation == "uniform":
        return "uniform model, independent of water depth"
    return f"SOFAR model (normal modes), water depth {ocean.water_depth:g} m"


def plot_ssp_with_depths(ocean=None, species_list=None, ships=None):     # sound speed, SOFAR axis, whale and ship depths
    ocean = OCEAN if ocean is None else ocean
    species_list = SPECIES if species_list is None else species_list
    ships = SHIPS if ships is None else ships

    # Group species by calling depth, so several whales at the same depth share one label
    by_depth = {}
    for sp in species_list:
        by_depth.setdefault(sp.calling_depth, []).append(sp.nickname)
    ship_depths = sorted({ship.depth for ship in ships})
    zoom = 2*max(list(by_depth) + ship_depths)                                 # depth of the zoomed panel

    with plt.rc_context(PLOT_STYLE):
        fig, (ax_full, ax_top) = plt.subplots(1, 2, figsize=(11, 5.5), gridspec_kw=dict(width_ratios=[1, 1.3]))

        # Left: the whole water column
        z = np.linspace(0, ocean.water_depth, 500)
        ax_full.plot(sound_speed_profile(z, ocean), z, color=INK, lw=2)
        ax_full.axhline(ocean.sofar_axis_depth, color=INK_2, ls="--", lw=1)
        ax_full.annotate(f"SOFAR axis ({ocean.sofar_axis_depth:g} m)", (1, ocean.sofar_axis_depth), xycoords=("axes fraction", "data"),
                         xytext=(-4, -4), textcoords="offset points", ha="right", va="top", color=INK_2)
        ax_full.axhspan(0, zoom, color=GRID, lw=0)
        ax_full.annotate(f"top {zoom:g} m, enlarged on the right", (0, zoom), xycoords=("axes fraction", "data"),
                         xytext=(4, -4), textcoords="offset points", ha="left", va="top", color=INK_2)
        ax_full.set_ylim(ocean.water_depth, 0)
        ax_full.set(title=f"Munk sound speed profile, water depth {ocean.water_depth:g} m", xlabel="Sound speed (m/s)", ylabel="Depth (m)")

        # Right: the top of the column, where the whales call and the ships make noise
        z = np.linspace(0, zoom, 200)
        ax_top.plot(sound_speed_profile(z, ocean), z, color=INK, lw=2)
        for depth, names in sorted(by_depth.items()):
            c = sound_speed_profile(depth, ocean)
            ax_top.plot(c, depth, "o", ms=8, color=INK, mec="white", mew=2, zorder=3)
            ax_top.annotate(f"{depth:g} m: " + ", ".join(names), (c, depth), xytext=(10, 0), textcoords="offset points",
                            va="center", color=INK, bbox=LABEL_BOX)
        for depth in ship_depths:
            c = sound_speed_profile(depth, ocean)
            ax_top.plot(c, depth, "v", ms=9, color=INK_2, mec="white", mew=2, zorder=3)
            ax_top.annotate(f"{depth:g} m: ship propeller", (c, depth), xytext=(10, 0), textcoords="offset points",
                            va="center", color=INK_2, bbox=LABEL_BOX)
        c_top = sound_speed_profile(z, ocean)
        ax_top.set_xlim(c_top.min() - 0.05*np.ptp(c_top), c_top.max() + 1.6*np.ptp(c_top))   # room for the labels on the right
        ax_top.set_ylim(zoom, 0)
        ax_top.set(title=f"Top {zoom:g} m: whale calling depths and ship noise depth", xlabel="Sound speed (m/s)", ylabel="Depth (m)")

        fig.tight_layout()
    return fig


def plot_spectra_overlap(ocean=None, species_list=None, ships=None, r_ship=10_000, listener_depth=SPECTRA_LISTENER_DEPTH):   # call bands vs ship vs ambient (log f)
    # Ship spectra are drawn as RECEIVED at r_ship (m), so they can be compared with the ambient noise at the whale
    ocean = OCEAN if ocean is None else ocean
    species_list = SPECIES if species_list is None else species_list
    ships = SHIPS if ships is None else ships
    f = FREQUENCIES

    with plt.rc_context(PLOT_STYLE):
        fig, (ax, ax_band) = plt.subplots(2, 1, sharex=True, figsize=(11, 7.5), gridspec_kw=dict(height_ratios=[2.2, 1]))

        for ship, color, style in zip(ships, SHIP_COLORS, SHIP_STYLES):
            received = ship_source(ship, f) - transmission_loss(r_ship, f, ocean, z_src=ship.depth, z_rcv=listener_depth)
            ax.plot(f, np.where(np.isfinite(received), received, np.nan), color=color, ls=style, lw=1.8, label=ship.name)
        ambient = ambient_noise(f, ocean)
        ax.plot(f, ambient, color=INK, lw=2.5, label="Ambient noise (no ship)")
        ax.set_ylim(bottom=np.min(ambient) - 15)                                # ship curves far below the ambient noise don't matter
        ax.set(title=f"Ship noise received at {r_ship/1000:g} km and {listener_depth:g} m depth vs. ambient noise (sea state {ocean.sea_state})\n{model_label(ocean)}",
               xlabel="Frequency (Hz)", ylabel="Spectrum level (dB re 1 µPa²/Hz)")
        ax.tick_params(labelbottom=True)                                        # shared x axis: show the numbers on both panels
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), labelcolor=INK)

        # Call bands, one row per species, lowest band on top
        order = sorted(species_list, key=lambda sp: (sp.f_min, sp.f_max))
        y = np.arange(len(order))
        ax_band.barh(y, [sp.f_max - sp.f_min for sp in order], left=[sp.f_min for sp in order], height=0.6, color=BAND_COLOR)
        ax_band.set_yticks(y, [sp.nickname for sp in order])
        ax_band.set_ylim(len(order) - 0.5, -0.5)
        ax_band.grid(axis="y", visible=False)
        ax_band.set_axisbelow(True)                                             # gridlines behind the bars
        ax_band.set(title="Call bands", xscale="log", xlabel="Frequency (Hz)", ylabel="Species", xlim=(f[0], f[-1]))

        fig.tight_layout()
    return fig


def plot_range_per_species(results=None, ocean=None):    # range with vs. without ship, one panel per ship type
    ocean = OCEAN if ocean is None else ocean
    results = run_scenarios(ocean=ocean) if results is None else results
    nicknames = {sp.name: sp.nickname for sp in SPECIES}
    species = list(dict.fromkeys(results.species))                             # keep table order
    ships = [s for s in dict.fromkeys(results.ship) if s != "none"]
    distances = sorted(results.ship_distance_km.dropna().unique())
    baseline = results[results.ship == "none"].set_index("species").range_km[species]
    y = np.arange(len(species))
    grid_end = RANGES[-1]/1000
    limited = results.range_is_lower_limit.any()                               # only then show the end of the range grid

    with plt.rc_context(PLOT_STYLE):
        ncols = 3
        nrows = int(np.ceil(len(ships)/ncols))
        fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False,
                                 figsize=(5.2*ncols, 0.4*len(species)*nrows + 2.5))

        for ax, ship in zip(axes.flat, ships):
            sub = results[results.ship == ship]
            # Hairline from the shortest range with this ship to the range without a ship
            shortest = sub.groupby("species").range_km.min()[species]
            ax.hlines(y, shortest, baseline, color=AXIS, lw=1, zorder=1)
            # Small vertical offset per distance, so equal ranges don't hide each other
            offsets = np.linspace(-0.27, 0.27, len(distances))
            for d, color, dy in zip(distances, DISTANCE_COLORS, offsets):
                r = sub[sub.ship_distance_km == d].set_index("species").range_km[species]
                ax.scatter(r, y + dy, s=36, color=color, edgecolors="white", linewidths=1.5, zorder=3, label=f"Ship at {d:g} km")
            ax.scatter(baseline, y, s=70, facecolors="none", edgecolors=INK, linewidths=1.5, zorder=4, label="No ship")
            if limited:
                ax.axvline(grid_end, color=INK_2, ls=":", lw=1, zorder=0)
            ax.set_title(ship)
            ax.grid(axis="y", visible=False)

        for ax in axes.flat[len(ships):]:                                       # empty panels
            ax.set_visible(False)

        ax = axes[0, 0]
        ax.set_xscale("log")
        ax.set_yticks(y, [nicknames.get(s, s) for s in species])
        ax.set_ylim(len(species) - 0.5, -0.5)
        for a in axes.flat[:len(ships)]:                                        # every panel gets its own numbers and labels
            a.tick_params(labelleft=True, labelbottom=True)
            a.set(xlabel="Communication range (km)", ylabel="Species")

        handles, labels = ax.get_legend_handles_labels()
        fig.suptitle(f"Communication range with and without a ship, {model_label(ocean)}", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(handles), labelcolor=INK)
        if limited:
            fig.text(0.01, 0.005, f"Dotted line: end of the range grid ({grid_end:,.0f} km). A range there is a lower limit.",
                     color=INK_2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    return fig


def plot_mode_shapes(ocean=None, f=25.0, n_show=4):    # c(z) next to the first n_show mode shapes at f (Hz)
    ocean = OCEAN if ocean is None else ocean
    z = np.linspace(0, ocean.water_depth, 600)
    k, phi = normal_modes(f, mode_ocean(ocean), tuple(float(d) for d in z))
    order = np.argsort(-k.real)[:n_show]                                       # mode 1 = largest k_n = lowest phase speed
    marks = [(SHIPS[0].depth, "ship"), (30.0, "whale")]                        # m

    with plt.rc_context(PLOT_STYLE):
        fig, (ax_c, ax) = plt.subplots(1, 2, sharey=True, figsize=(11, 5.8), gridspec_kw=dict(width_ratios=[1, 2]))
        ax_c.plot(sound_speed_profile(z, ocean), z, color=INK, lw=2)
        ax_c.set(title="Sound speed c(z)", xlabel="Sound speed (m/s)", ylabel="Depth (m)", ylim=(ocean.water_depth, 0))

        scale = 0.42/np.abs(phi[:, order]).max()                               # widest mode fills 0.42 of the spacing
        for i, n in enumerate(order, start=1):
            shape = phi[:, n]*np.sign(phi[np.argmax(np.abs(phi[:, n])), n])     # the sign of a mode is arbitrary: largest peak to the right
            ax.axvline(i, color=AXIS, lw=0.8, zorder=1)
            ax.plot(i + scale*shape, z, color=SHIP_COLORS[0], lw=2, zorder=3)
            ax.annotate(f"phase speed\n{2*np.pi*f/k[n].real:.1f} m/s", (i, 0.03), xycoords=("data", "axes fraction"), ha="center", va="bottom",
                        color=INK_2, bbox=LABEL_BOX, zorder=4)
        ax.set(title=f"First {n_show} of {k.size} trapped modes at {f:g} Hz", xlabel="Mode number n (curve: amplitude of mode n, same scale for all)",
               ylabel="Depth (m)", xlim=(0.4, n_show + 0.6), xticks=range(1, n_show + 1))
        ax.grid(axis="x", visible=False)
        ax.tick_params(labelleft=True)

        for a in (ax_c, ax):
            a.axhline(ocean.sofar_axis_depth, color=INK_2, ls="--", lw=1, zorder=2)
            for depth, _ in marks:
                a.axhline(depth, color=SHIP_COLORS[1], lw=0.9, zorder=2)
        ax_c.annotate(f"SOFAR axis ({ocean.sofar_axis_depth:g} m)", (1, ocean.sofar_axis_depth), xycoords=("axes fraction", "data"),
                      xytext=(-4, -4), textcoords="offset points", ha="right", va="top", color=INK_2)
        ax_c.annotate("Orange lines:\n" + "\n".join(f"{depth:g} m ({name})" for depth, name in marks), (1, marks[-1][0]),
                      xycoords=("axes fraction", "data"), xytext=(-4, -28), textcoords="offset points", ha="right", va="top", color=INK_2)
        fig.suptitle(f"Mode shapes, {model_label(ocean)}", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.tight_layout()
    return fig


def plot_tl_field(ocean=None, f=25.0, whale_depth=30.0, r_end=200_000):    # TL over range and depth, source near the surface and on the axis
    ocean = OCEAN if ocean is None else ocean
    r = np.linspace(r_end/1000, r_end, 500)                                    # m
    z = np.linspace(2, ocean.water_depth, 350)                                 # m
    cmap = LinearSegmentedColormap.from_list("tl", HEAT_COLORS[::-1])          # less loss = more sound = darker

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(2, 1, sharex=True, figsize=(10, 7.2), layout="constrained")
        for ax, z_src, name in zip(axes, (whale_depth, ocean.sofar_axis_depth), ("near the surface", "on the SOFAR axis")):
            image = ax.pcolormesh(r/1000, z, tl_field(r, z, f, ocean, z_src), cmap=cmap, vmin=60, vmax=140, shading="nearest", rasterized=True)
            ax.axhline(ocean.sofar_axis_depth, color=INK, ls="--", lw=1)
            ax.annotate("SOFAR axis", (1, ocean.sofar_axis_depth), xycoords=("axes fraction", "data"), xytext=(-5, 4),
                        textcoords="offset points", ha="right", va="bottom", color=INK, bbox=LABEL_BOX)
            ax.plot(0, z_src, "o", ms=9, color=SHIP_COLORS[1], mec="white", mew=1.5, clip_on=False, zorder=5)
            ax.grid(False)
            ax.tick_params(labelbottom=True)
            ax.set(title=f"Source {name}, {z_src:g} m (orange dot)", xlabel="Range (km)", ylabel="Depth (m)",
                   xlim=(0, r_end/1000), ylim=(ocean.water_depth, 0))
        bar = fig.colorbar(image, ax=axes, label="Transmission loss (dB re 1 m)", extend="both", pad=0.02)
        bar.ax.invert_yaxis()                                                  # less loss at the top
        bar.outline.set_visible(False)
        fig.suptitle(f"Transmission loss at {f:g} Hz, {model_label(ocean)}", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
    return fig


def plot_tl_vs_range(ocean=None, frequencies=(25, 50, 100), depth=30.0):    # TL vs range, source and receiver at 'depth' (m), plus axis to axis
    ocean = OCEAN if ocean is None else ocean
    axis = ocean.sofar_axis_depth
    r = np.logspace(1, 6, 500)                                                 # m, 10 m .. 1000 km

    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        for f, color in zip(frequencies, SHIP_COLORS):
            ax.plot(r/1000, transmission_loss(r, f, ocean, z_src=depth, z_rcv=depth), color=color, lw=2, label=f"{f:g} Hz, {depth:g} m to {depth:g} m")
        ax.plot(r/1000, transmission_loss(r, frequencies[0], ocean, z_src=axis, z_rcv=axis), color=SHIP_COLORS[0], lw=2, ls="--",
                label=f"{frequencies[0]:g} Hz, axis to axis ({axis:g} m)")
        ax.set(xscale="log", xlim=(r[0]/1000, r[-1]/1000), ylim=(20, 180), xlabel="Range (km)", ylabel="Transmission loss (dB re 1 m)",
               title=f"Transmission loss vs. range\n{model_label(ocean)}")
        ax.invert_yaxis()                                                      # more loss = lower, as usual for TL plots
        ax.legend(loc="upper right", labelcolor=INK, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
        fig.tight_layout()
    return fig


def plot_tl_vs_frequency(ocean=None, distances=(10_000, 50_000), whale_depth=30.0):    # TL vs frequency for a whale call and for ship noise
    ocean = OCEAN if ocean is None else ocean
    f = np.geomspace(15, 100, 200)                                             # Hz
    ship_depth = SHIPS[0].depth
    paths = [("Whale", whale_depth, SHIP_COLORS[0]), ("Ship", ship_depth, SHIP_COLORS[1])]

    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(9.5, 5))
        for d, style in zip(distances, ("-", "--")):
            for name, z_src, color in paths:
                ax.plot(f, transmission_loss(d, f, ocean, z_src=z_src, z_rcv=whale_depth), color=color, ls=style, lw=2,
                        label=f"{name} {z_src:g} m to whale {whale_depth:g} m, {d/1000:g} km")
        ticks = [15, 20, 30, 40, 50, 70, 100]
        ax.set(xscale="log", xlim=(f[0], f[-1]), xlabel="Frequency (Hz)", ylabel="Transmission loss (dB re 1 m)",
               title=f"Transmission loss vs. frequency\n{model_label(ocean)}")
        ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
        ax.set_xticks([], minor=True)
        ax.invert_yaxis()                                                      # more loss = lower
        ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), labelcolor=INK)
        fig.tight_layout()
    return fig


def plot_depth_effect(listener, water, ocean=None):    # tables of run_depth_effect: (a) listener depth, (b) water depth
    ocean = OCEAN if ocean is None else ocean
    sp = next(s for s in SPECIES if s.nickname == DEPTH_EFFECT_SPECIES)
    style = dict(color=SHIP_COLORS[0], lw=2, marker="o", ms=7, mec="white", mew=1.2)
    model = "SOFAR model (normal modes)" if ocean.propagation == "sofar" else model_label(ocean)    # the water depth is in the panels

    with plt.rc_context(PLOT_STYLE):
        fig, (ax_a, ax_tl, ax_r) = plt.subplots(1, 3, figsize=(13, 4.6))
        ax_a.plot(listener.listener_depth_m, listener.range_km, **style)
        ax_a.set(title=f"(a) Range vs. listener depth\nwater depth {ocean.water_depth:g} m", xlabel="Listener depth (m)", ylabel="No-ship communication range (km)")
        ax_tl.plot(water.water_depth_m, water.tl_db, **style)
        ax_tl.set(title=f"(b) Loss at {DEPTH_EFFECT_TL_RANGE/1000:g} km, {DEPTH_EFFECT_TL_FREQ:g} Hz\n{sp.calling_depth:g} m to {sp.calling_depth:g} m",
                  xlabel="Water depth (m)", ylabel="Transmission loss (dB re 1 m)")
        ax_tl.invert_yaxis()                                                   # more loss = lower
        ax_r.plot(water.water_depth_m, water.range_km, **style)
        ax_r.set(title=f"(b) Range vs. water depth\nlistener at {sp.calling_depth:g} m", xlabel="Water depth (m)", ylabel="No-ship communication range (km)")
        for ax in (ax_a, ax_r):
            ax.set_ylim(0, 1.15*max(listener.range_km.max(), water.range_km.max()))    # same scale, so the two effects can be compared
        fig.suptitle(f"Effect of depth, {sp.nickname.lower()} without a ship, {model}", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.tight_layout()
    return fig


def plot_solver_vs_uniform(check):           # check: one entry of solver_vs_uniform_check
    r_km = check["r"]/1000

    with plt.rc_context(PLOT_STYLE):
        fig, (ax, ax_diff) = plt.subplots(2, 1, sharex=True, figsize=(8, 7), gridspec_kw=dict(height_ratios=[2, 1]))
        ax.plot(r_km, check["tl_uniform"], color=INK, lw=1.5, label="Uniform model")
        ax_diff.axhline(0, color=INK, lw=1)
        # Open circles and crosses at alternating ranges, so the two depths don't hide each other
        for i, ((z, tl), marker, color) in enumerate(zip(check["tl_solver"].items(), ("o", "x"), SHIP_COLORS)):
            style = dict(color=color, marker=marker, ls="none", mfc="none")
            ax.plot(r_km, tl, ms=6, mew=1.5, markevery=(12*i, 24), label=f"Solver, {z:g} m", **style)
            ax_diff.plot(r_km, tl - check["tl_uniform"], ms=(6.5, 2.5)[i], mew=0.9, **style)   # no line: the points are too far apart to follow the oscillation
        ax.set(xscale="log", xlabel="Range (km)", ylabel="Transmission loss (dB re 1 m)",
               title=f"Helmholtz solver (constant sound speed) vs uniform model\n{check['f']:g} Hz")
        ax.invert_yaxis()
        ax.tick_params(labelbottom=True)
        ax.legend(loc="upper right", labelcolor=INK, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
        ax_diff.set(title="Difference", xlabel="Range (km)", ylabel="Solver - uniform (dB)")
        ax_diff.ticklabel_format(axis="y", style="sci", scilimits=(-2, 3), useMathText=True)
        fig.tight_layout()
    return fig


def plot_range_vs_distance(sweep, no_effect, ocean=None):    # range (% of no-ship range) vs ship distance, one panel per species
    ocean = OCEAN if ocean is None else ocean
    d_min, d_max = sweep.ship_distance_km.min(), sweep.ship_distance_km.max()
    d_twice = 2*no_effect.no_effect_distance_km.max()                          # x axis: up to twice the largest no-effect distance ...
    if d_twice < d_max:                                                        # (False if it is NaN)
        step = 10**np.floor(np.log10(d_twice))
        d_max = step*np.round(d_twice/step)                                    # ... rounded to one digit

    with plt.rc_context(PLOT_STYLE):
        ncols = 3
        nrows = int(np.ceil(len(SPECIES)/ncols))
        fig, axes = plt.subplots(nrows, ncols, sharex=True, sharey=True, squeeze=False, figsize=(12, 3*nrows + 1.2))
        for ax, sp in zip(axes.flat, SPECIES):
            ax.axhline(100, color=INK, ls=":", lw=1.2, zorder=3, label="No ship (100 %)")   # on top: some ship lines are exactly 100 %
            for ship, color, style in zip(SHIPS, SHIP_COLORS, SHIP_STYLES):
                sub = sweep[(sweep.species == sp.name) & (sweep.ship == ship.name)]
                ax.plot(sub.ship_distance_km, sub.range_pct, color=color, ls=style, lw=1.8, label=ship.name)
            ax.set(title=sp.nickname, xscale="log", xlim=(d_min, d_max), ylim=(0, 105),
                   xlabel="Ship distance (km)", ylabel="Range (% of no-ship range)")
            ax.tick_params(labelleft=True, labelbottom=True)
        for ax in axes.flat[len(SPECIES):]:                                     # empty panels
            ax.set_visible(False)

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(f"Communication range vs. ship distance, {d_min:g}-{d_max:g} km, {model_label(ocean)}",
                     x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=len(handles), labelcolor=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_received_vs_range(ocean=None, ship_distances=(1_000, 10_000, 100_000)):    # call level vs range, with the level needed to hear it
    ocean = OCEAN if ocean is None else ocean
    ship = next(s for s in SHIPS if s.name == EXAMPLE_SHIP)
    r_end = RANGES[-1] if ocean.propagation == "uniform" else 300_000          # m, end of the x axis
    shown = RANGES <= r_end

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(EXAMPLE_SPECIES), squeeze=False, figsize=(12, 5.6))
        for ax, nickname in zip(axes.flat, EXAMPLE_SPECIES):
            sp = next(s for s in SPECIES if s.nickname == nickname)
            call = received_level(sp, RANGES, ocean)
            ax.plot(RANGES[shown]/1000, call[shown], color=SHIP_COLORS[1], lw=2.2, label="Received call level")

            cases = [("No ship", INK, noise_level_in_band(sp, ocean))]
            cases += [(f"{ship.name} at {d/1000:g} km", color, noise_level_in_band(sp, ocean, ship, d))
                      for d, color in zip(ship_distances, DISTANCE_COLORS)]
            spacing = 0.09*np.ptp(call[shown])                                  # dB, smallest distance between two labels
            y_label = np.inf
            for name, color, noise in sorted(cases, key=lambda case: -case[2]):    # from the highest to the lowest line
                needed = noise + sp.detection_threshold
                r = communication_range(sp, noise, ocean)
                ax.axhline(needed, color=color, lw=1.4, ls="--" if name == "No ship" else "-", zorder=2.5 if name == "No ship" else 2,
                           label=f"Noise + detection threshold: {name[0].lower() + name[1:]}")
                y_label = min(needed, y_label - spacing)
                ax.annotate(f"{name}:\nrange {r/1000:.3g} km" if r < 1e6 else f"{name}:\nrange {r/1000:.0f} km", (1, needed),
                            xycoords=("axes fraction", "data"), xytext=(1.04, y_label), textcoords=("axes fraction", "data"),
                            ha="left", va="center", color=color, fontsize=8, linespacing=0.95,
                            arrowprops=dict(arrowstyle="-", color=color, lw=0.8, shrinkA=0, shrinkB=0, relpos=(0, 0.5)))    # right of the axes, clear of the curve
                if r > 0:
                    ax.plot(r/1000, needed, "o", ms=8, mfc="white", mec=color, mew=1.8, zorder=4)
            ax.set(title=nickname, xscale="log", xlim=(RANGES[0]/1000, r_end/1000), xlabel="Range (km)", ylabel="Level in the call band (dB re 1 µPa)")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(f"Received call level vs. range, {model_label(ocean)}", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=3, labelcolor=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.86))
    return fig


def plot_reduction_heatmap(results, ocean=None):    # % range reduction, species x ship type, one panel per ship distance in 'results'
    ocean = OCEAN if ocean is None else ocean
    with_ship = results[results.ship != "none"]
    distances = sorted(with_ship.ship_distance_km.unique())
    cmap = LinearSegmentedColormap.from_list("reduction", HEAT_COLORS)

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(distances), sharey=True, squeeze=False, figsize=(12, 4.6), layout="constrained")
        for ax, d in zip(axes.flat, distances):
            table = with_ship[with_ship.ship_distance_km == d].pivot(index="species", columns="ship", values="reduction_pct")
            table = table.loc[[sp.name for sp in SPECIES], [ship.name for ship in SHIPS]]
            image = ax.imshow(table, cmap=cmap, vmin=0, vmax=100, aspect="auto")
            for (i, j), value in np.ndenumerate(table.to_numpy()):
                ax.text(j, i, f"{value:.1f}", ha="center", va="center", color="white" if value > 50 else INK)
            ax.set_xticks(range(len(SHIPS)), [textwrap.fill(ship.name, 12) for ship in SHIPS])
            ax.set_yticks(range(len(SPECIES)), [sp.nickname for sp in SPECIES])
            ax.tick_params(length=0)
            ax.grid(False)
            ax.spines[:].set_visible(False)
            ax.set(title=f"Ship at {d:g} km", xlabel="Ship type")
        axes[0, 0].set_ylabel("Species")
        bar = fig.colorbar(image, ax=axes, label="Range reduction (%)", pad=0.02)
        bar.outline.set_visible(False)
        fig.suptitle(f"Reduction of the communication range by a ship (%), {model_label(ocean)}", x=0.01, ha="left",
                     fontweight="bold", color=INK, fontsize=11)
    return fig


def plot_sensitivity(sensitivity, ocean=None):    # no-ship range vs detection threshold, sea state and sediment attenuation
    ocean = OCEAN if ocean is None else ocean
    # parameter in the table, x label, baseline value(s)
    panels = [("detection_threshold_db", "Detection threshold (SNR, dB)", {sp.detection_threshold for sp in SPECIES}),
              ("sea_state", "Sea state", {ocean.sea_state}),
              ("bottom_attenuation_db_per_wavelength", "Seabed attenuation (dB per wavelength)", {ocean.bottom_attenuation})]

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 5.2))
        for ax, (parameter, label, baselines) in zip(axes, panels):
            for k, value in enumerate(baselines):
                ax.axvline(value, color=INK_2, ls=":", lw=1.2, label="Baseline value" if k == 0 else None)
            for sp, color in zip(SPECIES, SPECIES_COLORS):
                sub = sensitivity[(sensitivity.parameter == parameter) & (sensitivity.species == sp.name)]
                if sub.empty:                                                  # sediment attenuation: low-frequency species only
                    continue
                x = sub.value
                limit = sub.range_is_lower_limit.to_numpy(dtype=bool)
                ax.plot(x, sub.range_km, color=color, lw=1.8, marker="o", ms=5, markevery=list(np.flatnonzero(~limit)), label=sp.nickname)
                ax.plot(x[limit], sub.range_km[limit], ls="none", marker="o", ms=10, mfc="none", mec=color, mew=1.8, zorder=4)
            ax.set(title=label.split(" (")[0], xlabel=label, ylabel="No-ship communication range (km)", yscale="log")
            ax.tick_params(labelleft=True)
        axes[1].set_xticks(SENS_SEA_STATE)
        axes[2].set_xlim(left=0)

        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle(f"Sensitivity of the no-ship communication range, {model_label(ocean)}", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.945), ncol=len(handles), labelcolor=INK)
        note = (f"Seabed attenuation is varied only for species that call up to {SENS_BOTTOM_FMAX:g} Hz ("
                + ", ".join(sp.nickname for sp in SPECIES if sp.f_max <= SENS_BOTTOM_FMAX) + "), to keep the run fast.")
        if sensitivity.range_is_lower_limit.any():
            note += f" Hollow marker: lower limit, the call is still heard at the end of the range grid ({RANGES[-1]/1000:,.0f} km)."
        fig.text(0.01, 0.01, note, color=INK_2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    return fig


def save_figure(fig, name):                  # PNG and PDF into FIG_DIR
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    fig.savefig(FIG_DIR / f"{name}.pdf")


# ----------------------------------------------------------------------
# 9. Run log and checks
def check_lines(results, ocean, sofar, solver_checks):   # key numbers of the scenario table and the mode solver, to compare with CLAUDE.md
    lines = [f"CHECK (water depth {ocean.water_depth:g} m, propagation {ocean.propagation})",
             f"SOFAR model at {sofar['f']:g} Hz:",
             f"  trapped modes {sofar['n_modes']}, of which {sofar['n_refracted']} touch neither surface nor seabed (WKB estimate {sofar['wkb']:.2f})",
             f"  axis to axis: TL at 100 km {sofar['axis_100km']:.2f} dB, extra loss 100 -> 1000 km {sofar['axis_slope']:.2f} dB",
             "  30 m to 30 m: TL at 1, 10, 100 km = " + ", ".join(f"{tl:.1f}" for tl in sofar["whale"]) + " dB"]

    lines.append("No ship:")
    nicknames = {sp.name: sp.nickname for sp in SPECIES}
    for row in results[results.ship == "none"].itertuples():
        lines.append(f"  {nicknames.get(row.species, row.species):<27} noise_db {row.noise_db:6.2f}   range_km {row.range_km:8.2f}")

    lines.append("Blue whale, container ship at 1 km:")
    case = results[(results.species == "Balaenoptera musculus") & (results.ship == "Container ship") & (results.ship_distance_km == 1)]
    for row in case.itertuples():
        lines.append(f"  noise_db {row.noise_db:.2f}   range_km {row.range_km:.2f}   reduction {row.reduction_pct:.2f} %")
    if case.empty:
        lines.append("  not in the scenario table")

    # ship_distance_km is empty on purpose for ship = "none", so those cells are not counted
    nan_count = int(results.drop(columns="ship_distance_km").isna().sum().sum()
                    + results.loc[results.ship != "none", "ship_distance_km"].isna().sum())
    lines += ["Scenario table:",
              f"  rows {len(results)}, NaN {nan_count} (other than ship_distance_km for 'none'), "
              f"zero ranges {int((results.range_km == 0).sum())}, lower-limit rows {int(results.range_is_lower_limit.sum())}"]

    for check in solver_checks:
        (z1, d1), (z2, d2) = check["max_diff"].items()
        lines.append(f"Solver vs uniform at {check['f']:g} Hz: max difference at {z1:g} m = {d1:.4f} dB, at {z2:g} m = {d2:.4f} dB; "
                     f"difference between the two depths = {check['depth_diff']:.4f} dB")
        if not max(d1, d2, check["depth_diff"]) < 0.01:
            lines.append("  WARNING: expected below 0.01 dB")
    if not solver_checks:
        lines.append("Solver check: skipped (RUN_SOLVER_CHECK = False)")
    return lines


def sweep_check_lines(sweep, no_effect, sensitivity, listener, water):    # key numbers of the sweep, the sensitivity table and the depth effect
    blue = "Balaenoptera musculus"
    d_min, d_max = sweep.ship_distance_km.min(), sweep.ship_distance_km.max()
    lines = [f"Distance sweep: rows {len(sweep)}, NaN {int(sweep.isna().sum().sum())}",
             f"Blue whale, smallest ship distance with range >= {NO_EFFECT_PCT:g} % of the no-ship range:"]
    for row in no_effect[no_effect.species == blue].itertuples():
        distance = f"not reached within {d_max:g} km" if np.isnan(row.no_effect_distance_km) else f"{row.no_effect_distance_km:.2f} km"
        if row.no_effect_distance_km == d_min:
            distance += f" (start of the sweep, so {d_min:g} km or less)"
        lines.append(f"  {row.ship:<30} {distance}")

    lines.append("Sensitivity, no-ship range_km:")
    nicknames = {sp.name: sp.nickname for sp in SPECIES}
    for parameter, label in (("detection_threshold_db", "DT (dB)"), ("sea_state", "sea state"),
                             ("bottom_attenuation_db_per_wavelength", "seabed attenuation (dB/wavelength)")):
        table = sensitivity[sensitivity.parameter == parameter]
        for species in table.species.unique() if parameter.startswith("bottom") else [blue]:
            sub = table[table.species == species]
            if parameter == "sea_state":                                       # only the extremes
                sub = sub[sub.value.isin([min(SENS_SEA_STATE), max(SENS_SEA_STATE)])]
            lines.append(f"  {nicknames[species]}, {label}: " + ", ".join(f"{v:g} -> {r:.2f}" for v, r in zip(sub.value, sub.range_km)))

    lines += [f"Depth effect, {DEPTH_EFFECT_SPECIES.lower()} without a ship:",
              "  range_km vs listener depth: " + ", ".join(f"{z:g} m -> {r:.1f}" for z, r in zip(listener.listener_depth_m, listener.range_km)),
              f"  TL (dB) at {DEPTH_EFFECT_TL_RANGE/1000:g} km vs water depth: " + ", ".join(f"{z:g} m -> {tl:.1f}" for z, tl in zip(water.water_depth_m, water.tl_db)),
              "  range_km vs water depth: " + ", ".join(f"{z:g} m -> {r:.1f}" for z, r in zip(water.water_depth_m, water.range_km))]
    return lines


def open_decision_lines(sensitivity):        # inputs the team still has to decide on or find a source for
    def ranges(species, parameter):
        return sensitivity[(sensitivity.species == species) & (sensitivity.parameter == parameter)]

    att = ranges("Balaenoptera musculus", "bottom_attenuation_db_per_wavelength")
    change = [f"{name} {np.ptp(ranges(species, 'bottom_attenuation_db_per_wavelength').range_km):.1f} km by seabed attenuation, "
              f"{np.ptp(ranges(species, 'detection_threshold_db').range_km):.1f} km by detection threshold"
              for name, species in (("blue whale", "Balaenoptera musculus"), ("fin whale", "Balaenoptera physalus"))]
    return ["INPUT DECISIONS OPEN",
            f"1. Seabed attenuation: {OCEAN.bottom_attenuation:g} dB per wavelength is assumed. Blue whale no-ship range "
            + " / ".join(f"{r:.2f}" for r in att.range_km) + " km for " + " / ".join(f"{v:g}" for v in att.value) + " dB per wavelength.",
            "   Largest minus smallest range over the tested values: " + "; ".join(change) + ".",
            f"   The other seabed values are assumed too: sound speed {OCEAN.bottom_sound_speed:g} m/s, density {OCEAN.bottom_density:g} x water.",
            "2. Detection threshold 5 dB has no source.",
            "3. Ship spectra must be monopole source levels (the model already includes the surface reflection) and have no source yet.",
            "4. Blue whale band: 15-40 Hz is used, the song in the source is 15-19 Hz.",
            "5. Ambient noise: the Wenz curves are a deep-water value, used here at 10-30 m depth."]


def settings_lines(ocean):
    lines = ["SETTINGS", f"RUN_NAME: {RUN_NAME}", "Detection thresholds (SNR, dB): "
             + ", ".join(f"{sp.nickname} {sp.detection_threshold:g}" for sp in SPECIES),
             "Ship distances (km): " + ", ".join(f"{d/1000:g}" for d in SHIP_DISTANCES) + "; heatmap: " + ", ".join(f"{d/1000:g}" for d in HEATMAP_DISTANCES),
             f"Solver check: {RUN_SOLVER_CHECK}, frequencies (Hz): " + ", ".join(f"{f:g}" for f in SOLVER_CHECK_FREQS),
             f"Sweep: {len(SWEEP_DISTANCES)} ship distances, {SWEEP_DISTANCES[0]/1000:g}-{SWEEP_DISTANCES[-1]/1000:g} km, NO_EFFECT_PCT {NO_EFFECT_PCT:g}",
             f"Sensitivity: DT {SENS_DT} dB, sea state {SENS_SEA_STATE}, seabed attenuation {SENS_BOTTOM_ATT} dB per wavelength (species up to {SENS_BOTTOM_FMAX:g} Hz)",
             f"Modes: {wave_frequencies().size} frequencies, {WAVE_MIN_FREQ:g}-{WAVE_MAX_FREQ:g} Hz, {WAVE_POINTS_PER_WAVELENGTH} points per wavelength, "
             f"sediment layer {WAVE_SEDIMENT_WAVELENGTHS} wavelengths"]
    lines += [f"Ocean: water depth {ocean.water_depth:g} m, propagation {ocean.propagation}, SOFAR axis {ocean.sofar_axis_depth:g} m, "
              f"sea state {ocean.sea_state}, shipping activity {ocean.shipping_activity:g}",
              f"Seabed: sound speed {ocean.bottom_sound_speed:g} m/s, density {ocean.bottom_density:g} x water, attenuation {ocean.bottom_attenuation:g} dB per wavelength"]
    return lines


# ----------------------------------------------------------------------
# Main
def main():
    start = last = time.perf_counter()
    steps = []                                                                 # run time per step

    def step_done(name):
        nonlocal last
        now = time.perf_counter()
        steps.append(f"  {name:<40} {now - last:6.1f} s")
        last = now

    # Normal modes at every mode frequency; all later steps in this water depth reuse them
    if OCEAN.propagation == "sofar":
        for f in wave_frequencies():
            normal_modes(f, mode_ocean(OCEAN), mode_depths(OCEAN))
    sofar = check_sofar_model(OCEAN)
    step_done("normal modes (all frequencies)")

    # SQ1: how c(z) shapes the propagation
    save_figure(plot_ssp_with_depths(OCEAN), "ssp")
    save_figure(plot_mode_shapes(OCEAN), "mode_shapes")
    save_figure(plot_tl_field(OCEAN), "tl_field")
    save_figure(plot_tl_vs_range(OCEAN), "tl_vs_range")
    step_done("SQ1 figures")

    # SQ2: frequency, listening depth and water depth
    save_figure(plot_tl_vs_frequency(OCEAN), "tl_vs_frequency")
    listener, water = run_depth_effect(OCEAN)
    save_figure(plot_depth_effect(listener, water, OCEAN), "depth_effect")
    step_done("SQ2 figures (depth effect: new modes)")

    # SQ3: communication range per species, with and without a ship
    results = run_scenarios(ocean=OCEAN)
    results.insert(0, "water_depth_m", OCEAN.water_depth)
    results.to_csv(TABLE_DIR / "results.csv", index=False)
    step_done("SQ3 scenarios")
    sweep = run_sweep(OCEAN)
    no_effect = no_effect_table(sweep)
    sweep.to_csv(TABLE_DIR / "sweep.csv", index=False)
    no_effect.to_csv(TABLE_DIR / "no_effect_distance.csv", index=False)
    step_done("SQ3 distance sweep")
    save_figure(plot_spectra_overlap(OCEAN), "spectra_overlap")
    save_figure(plot_received_vs_range(OCEAN), "received_vs_range")
    save_figure(plot_range_per_species(results, OCEAN), "range_per_species")
    save_figure(plot_range_vs_distance(sweep, no_effect, OCEAN), "range_vs_distance")
    save_figure(plot_reduction_heatmap(run_scenarios(distances=HEATMAP_DISTANCES, ocean=OCEAN), OCEAN), "reduction_heatmap")
    step_done("SQ3 figures")

    # SQ4: sensitivity to the assumptions
    sensitivity = run_sensitivity(OCEAN)
    sensitivity.to_csv(TABLE_DIR / "sensitivity.csv", index=False)
    save_figure(plot_sensitivity(sensitivity, OCEAN), "sensitivity")
    step_done("SQ4 sensitivity (seabed: new modes)")

    # Validation of the uniform model (slow, see RUN_SOLVER_CHECK)
    solver_checks = solver_vs_uniform_check(OCEAN)
    if solver_checks:
        save_figure(plot_solver_vs_uniform(solver_checks[0]), "solver_vs_uniform")
        step_done("Helmholtz solver check")

    checks = check_lines(results, OCEAN, sofar, solver_checks) + sweep_check_lines(sweep, no_effect, sensitivity, listener, water)
    run_time = [f"RUN TIME {time.perf_counter() - start:.1f} s"] + steps
    decisions = open_decision_lines(sensitivity)
    log = settings_lines(OCEAN) + [""] + checks + [""] + run_time + [""] + decisions
    (RUN_DIR / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(checks + [""] + run_time + [f"Output: {RUN_DIR}"]))

    if SHOW:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()

"""
Ship noise vs. whale communication in the North Atlantic -- model layout

Assumptions:
- Range-independent ocean, single sound speed profile
- TL = spherical -> cylindrical spreading + Thorp absorption
- Ship = point source at the surface, whale at its own depth
- No bathymetry, no multipath/ray tracing
"""
from __future__ import annotations
from dataclasses import dataclass, replace
from pathlib import Path
import textwrap
import time
from scipy.integrate import solve_ivp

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


@dataclass
class OceanParams:
    sofar_axis_depth: float = 1000.0   # m
    water_depth: float = 4000.0        # m
    sea_state: int = 3
    shipping_activity: float = 0.5     # 0..1
    transition_range: float = 1000.0   # m, spherical -> cylindrical
    c_axis: float = 1500.0             # m/s, sound of speed at SOFAR axis (Munk)
    scale_depth: float = 1300.0        # m, Munk scale depth B (NOT the axis depth)
    propagation: str = "uniform"       # "uniform" or "sofar"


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
    transition_range=1000,     # m, spherical -> cylindrical, ASSUMPTION
)
OCEAN_DEEP = replace(OCEAN, water_depth=5000.0)   # PLACEHOLDER deep-basin depth, source needed

# Scenario settings (what run_scenarios loops over), all ASSUMPTION
SHIP_DISTANCES = [1_000, 10_000, 50_000, 200_000]   # m
FREQUENCIES = np.logspace(0, 4.5, 500)              # Hz, 1 Hz .. ~30 kHz
RANGES = np.logspace(1, 6.5, 2000)                  # m, 10 m .. ~3000 km
DEPTHS = np.linspace(0, OCEAN.water_depth, 500)     # m, for the sound speed plot

# Ship distance sweep and example figure
SWEEP_DISTANCES = np.geomspace(1_000, 3_000_000, 60)   # m, ship-to-whale distance, ASSUMPTION
NO_EFFECT_PCT = 95             # % of the no-ship range, ASSUMPTION, arbitrary threshold (99 % is within one range-grid step of 0.64 %)
EXAMPLE_SHIP = "Container ship"                                     # ASSUMPTION, a name from SHIPS
EXAMPLE_SPECIES = ["Blue whale", "North Atlantic Right Whale"]      # ASSUMPTION, two nicknames from SPECIES

# Sensitivity of the no-ship range: one parameter is varied, the others keep their value above. All ASSUMPTION
SENS_DT = [0, 5, 10]                         # dB, detection threshold (SNR), same for all species
SENS_SEA_STATE = [0, 1, 2, 3, 4, 5, 6]
SENS_R0 = [100, 1_000, 10_000]               # m, spherical -> cylindrical

# Helmholtz solver check (validation of the uniform model, adds about 1 to 3 minutes to a run)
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


def sofar_axis_depth(latitude, z_ref=1200, lat_ref=30, slope=30, lat_max=65):     # depth of minimum sound speed
    # Linear approximation, only meant for the North Atlantic between lat_ref and lat_max (degrees N)
    # z_ref:  axis depth at lat_ref [m]  (~1200 m in the subtropical North Atlantic)
    # slope:  how many meters the axis gets shallower per degree latitude [m/deg]
    lat = np.clip(np.abs(latitude), lat_ref, lat_max)    # outside the range the linear approximation is not valid
    depth_value = z_ref - slope * (lat - lat_ref)

    return depth_value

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
    if ocean.propagation == "sofar":     # PLACEHOLDER: weighting without a source, not a real SOFAR model
        return transmission_loss_weighted(r, f, ocean, z_src, z_rcv)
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
# Why the homogeneous model isn't enough (tutor feedback)
# --------------------------------------------------------
# Constant c  ->  Helmholtz equation   p'' + k^2 p = 0,  k = w/c  (one number)
#                 -> only geometric spreading (spherical, then cylindrical by a guess at r0) + absorption.
# c depends on depth -> k(z) = w / c(z)   ->   laplacian(p) + (w / c(z))^2 p = 0
#                 -> sound bends towards low c (Snell's law) and gets TRAPPED around the SOFAR axis.
#                 Trapped sound spreads only horizontally (cylindrical, 1/sqrt(r) amplitude, 10*log10(r))
#                 starting close to the source, so it travels much further than 20*log10(r) predicts.
#
# Check geometry first
# ------------------------
# Whales in the species table call at 20-50 m. With the axis at 1000 m, such a source is NOT in the channel.
# The channel only helps when the axis is shallow (high latitude: sofar_axis_depth(60) = 300 m,
# sofar_axis_depth(65) = 150 m) or when the whale dives to the axis. So the latitude and the
# calling depth are part of the model, and the result can depend strongly on them.
#
# What has to change in the rest of the code then?
# ------------------------------------------
# - transmission_loss(r, f, ocean)  ->  transmission_loss(r, f, ocean, z_src, z_rcv)   (depths in m)
# - received_level(...):   call:        z_src = species.calling_depth, z_rcv = species.calling_depth (listener at same depth)
# - noise_with_ship(...):  ship noise:  z_src = ship depth (~5-10 m, add as ShipClass/OceanParams attribute),
#                                       z_rcv = species.calling_depth
# - keep the broadcast rule: r shape (n, 1), f shape (1, m)  ->  result shape (n, m)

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

def transmission_loss_weighted(r, f, ocean, z_src, z_rcv):  # transmission loss for sofar channel - c(z) dependency
    # Maybe change to Francois-Garrison? 
    r = np.array(r, dtype=float)
    f = np.array(f, dtype=float)

    z_axis = ocean.sofar_axis_depth   # PLACEHOLDER: the weighting below has no source; replace with a ray tracer
    src_range = abs(z_src-z_axis)
    rcv_range = abs(z_rcv-z_axis)

    # IF we want to do it with c(z) instead of depth: 
    # c_src = sound_speed_profile(z_src, ocean)  
    # c_rcv = sound_speed_profile(z_rcv, ocean)
    # c_axis = sound_speed_profile(z_axis, ocean)
    # src_range = abs(c_src-c_axis)
    # rcv_range = abs(c_rcv-c_axis)

    r_not = ocean.transition_range
    spherical_hom = 20*np.log10(r)
    cylindrical_hom = np.where(r <= r_not, spherical_hom, 20*np.log10(r_not) + 10*np.log10(r/r_not))
    weight_src = 1 / (1 + (src_range / ocean.scale_depth)**2)
    weight_rcv = 1 / (1 + (rcv_range / ocean.scale_depth)**2)
    mean_weight = (weight_src + weight_rcv)/2

    alpha = thorp_absorption(f)
    transmission = (mean_weight * cylindrical_hom + (1 - mean_weight) * spherical_hom) + (r/1000 * alpha)

    return transmission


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


def received_level(species, r, ocean):      # call level at distance r, dB re 1 uPa (band-integrated)
    f, spectrum = whale_source(species)
    r = np.atleast_1d(np.asarray(r, dtype=float))
    tl = transmission_loss(r[:, None], f[None, :], ocean, z_src=species.calling_depth, z_rcv=species.calling_depth)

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
                + [("transition_range_m", v, SPECIES, replace(ocean, transition_range=v)) for v in SENS_R0])

    rows = []
    for parameter, value, species_list, oc in variants:
        for sp in species_list:
            noise = noise_level_in_band(sp, oc)
            r = communication_range(sp, noise, oc)
            rows.append(dict(parameter=parameter, value=value, species=sp.name, noise_db=noise, range_km=r/1000,
                             range_is_lower_limit=r >= RANGES[-1]))

    return pd.DataFrame(rows)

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
    return f"{ocean.propagation} model (PLACEHOLDER)"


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


def plot_spectra_overlap(ocean=None, species_list=None, ships=None, r_ship=10_000, listener_depth=25.0):   # call bands vs ship vs ambient (log f)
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
        ax.set(title=f"Ship noise received at {r_ship/1000:g} km vs. ambient noise (sea state {ocean.sea_state})\n{model_label(ocean)}",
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
        fig.suptitle(f"Communication range with and without a ship ({model_label(ocean)})", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(handles), labelcolor=INK)
        fig.text(0.01, 0.005, f"Dotted line: end of the range grid ({grid_end:,.0f} km). A range there is a lower limit.",
                 color=INK_2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    return fig


def plot_tl_vs_range(ocean=None, frequencies=(25, 100, 400), depth=30.0):    # uniform-model TL vs range, source and receiver at 'depth' (m)
    ocean = replace(OCEAN if ocean is None else ocean, propagation="uniform")
    r = np.logspace(1, 6, 500)                                                 # m, 10 m .. 1000 km

    with plt.rc_context(PLOT_STYLE):
        fig, ax = plt.subplots(figsize=(8, 5))
        # The curves coincide at short range: thin lines on top of thick ones keep all of them visible
        for f, color, lw in zip(frequencies, SHIP_COLORS, np.linspace(6, 1.2, len(frequencies))):
            ax.plot(r/1000, transmission_loss(r, f, ocean, z_src=depth, z_rcv=depth), color=color, lw=lw, label=f"{f:g} Hz")
        ax.axvline(ocean.transition_range/1000, color=INK_2, ls=":", lw=1.2)
        ax.annotate(f"r0 = {ocean.transition_range/1000:g} km", (ocean.transition_range/1000, 0.03), xycoords=("data", "axes fraction"),
                    xytext=(5, 0), textcoords="offset points", color=INK_2)
        ax.set(xscale="log", xlim=(r[0]/1000, r[-1]/1000), xlabel="Range (km)", ylabel="Transmission loss (dB re 1 m)",
               title=f"Transmission loss, source and receiver at {depth:g} m\n{model_label(ocean)}")
        ax.invert_yaxis()                                                      # more loss = lower, as usual for TL plots
        ax.legend(loc="upper right", labelcolor=INK, frameon=True, facecolor="white", edgecolor="none", framealpha=1)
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


def plot_range_vs_distance(sweep, ocean=None):    # range (% of no-ship range) vs ship distance, one panel per species
    ocean = OCEAN if ocean is None else ocean
    d_min, d_max = sweep.ship_distance_km.min(), sweep.ship_distance_km.max()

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
        fig.suptitle(f"Communication range vs. ship distance, {d_min:g}-{d_max:g} km ({model_label(ocean)})",
                     x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.955), ncol=len(handles), labelcolor=INK)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
    return fig


def plot_received_vs_range(ocean=None, ship_distances=(1_000, 10_000, 100_000)):    # call level vs range, with the level needed to hear it
    ocean = OCEAN if ocean is None else ocean
    ship = next(s for s in SHIPS if s.name == EXAMPLE_SHIP)
    r_end = 3_000_000                                                          # m, end of the x axis

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, len(EXAMPLE_SPECIES), squeeze=False, figsize=(12, 5.6))
        for ax, nickname in zip(axes.flat, EXAMPLE_SPECIES):
            sp = next(s for s in SPECIES if s.nickname == nickname)
            call = received_level(sp, RANGES, ocean)
            ax.plot(RANGES/1000, call, color=SHIP_COLORS[1], lw=2.2, label="Received call level")

            cases = [("No ship", INK, noise_level_in_band(sp, ocean))]
            cases += [(f"{ship.name} at {d/1000:g} km", color, noise_level_in_band(sp, ocean, ship, d))
                      for d, color in zip(ship_distances, DISTANCE_COLORS)]
            for name, color, noise in cases:
                needed = noise + sp.detection_threshold
                r = communication_range(sp, noise, ocean)
                ax.axhline(needed, color=color, lw=1.4, label=f"Noise + detection threshold: {name[0].lower() + name[1:]}")
                ax.annotate(name, (1, needed), xycoords=("axes fraction", "data"), xytext=(4, 0), textcoords="offset points",
                            ha="left", va="center", color=color)                # right of the axes, clear of the curve
                if r > 0:
                    ax.plot(r/1000, needed, "o", ms=8, mfc="white", mec=color, mew=1.8, zorder=4)
                    ax.annotate(f"{r/1000:.3g} km" if r < 1e6 else f"{r/1000:.0f} km", (r/1000, needed), xytext=(-6, -6),
                                textcoords="offset points", ha="right", va="top", color=color, fontweight="bold", zorder=5)
            ax.set(title=nickname, xscale="log", xlim=(RANGES[0]/1000, r_end/1000), xlabel="Range (km)", ylabel="Level in the call band (dB re 1 µPa)")

        handles, labels = axes[0, 0].get_legend_handles_labels()
        fig.suptitle(f"Received call level vs. range ({model_label(ocean)})", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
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
        fig.suptitle(f"Reduction of the communication range by a ship, in % ({model_label(ocean)})", x=0.01, ha="left",
                     fontweight="bold", color=INK, fontsize=11)
    return fig


def plot_sensitivity(sensitivity, ocean=None):    # no-ship range vs detection threshold, sea state and r0
    ocean = OCEAN if ocean is None else ocean
    # parameter in the table, x label, scale to the plotted unit, baseline value(s)
    panels = [("detection_threshold_db", "Detection threshold (SNR, dB)", 1, {sp.detection_threshold for sp in SPECIES}),
              ("sea_state", "Sea state", 1, {ocean.sea_state}),
              ("transition_range_m", "Transition range r0 (km)", 1/1000, {ocean.transition_range})]

    with plt.rc_context(PLOT_STYLE):
        fig, axes = plt.subplots(1, 3, sharey=True, figsize=(12, 5.2))
        for ax, (parameter, label, scale, baselines) in zip(axes, panels):
            for k, value in enumerate(baselines):
                ax.axvline(value*scale, color=INK_2, ls=":", lw=1.2, label="Baseline value" if k == 0 else None)
            for sp, color in zip(SPECIES, SPECIES_COLORS):
                sub = sensitivity[(sensitivity.parameter == parameter) & (sensitivity.species == sp.name)]
                x = sub.value*scale
                limit = sub.range_is_lower_limit.to_numpy(dtype=bool)
                ax.plot(x, sub.range_km, color=color, lw=1.8, marker="o", ms=5, markevery=list(np.flatnonzero(~limit)), label=sp.nickname)
                ax.plot(x[limit], sub.range_km[limit], ls="none", marker="o", ms=10, mfc="none", mec=color, mew=1.8, zorder=4)
            ax.set(title=label.split(" (")[0], xlabel=label, ylabel="No-ship communication range (km)", yscale="log")
            ax.tick_params(labelleft=True)
        axes[1].set_xticks(SENS_SEA_STATE)
        axes[2].set_xscale("log")

        handles, labels = axes[0].get_legend_handles_labels()
        fig.suptitle(f"Sensitivity of the no-ship communication range ({model_label(ocean)})", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.005, 0.945), ncol=len(handles), labelcolor=INK)
        fig.text(0.01, 0.01, f"Hollow marker: the call is still heard at the end of the range grid ({RANGES[-1]/1000:,.0f} km), so the range is a lower limit.",
                 color=INK_2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.04, 1, 0.9))
    return fig


def save_figure(fig, name):                  # PNG and PDF into FIG_DIR
    fig.savefig(FIG_DIR / f"{name}.png", dpi=200)
    fig.savefig(FIG_DIR / f"{name}.pdf")


# ----------------------------------------------------------------------
# 9. Run log and checks
def check_lines(results, ocean, solver_checks):   # key numbers of one scenario table, to compare with CLAUDE.md
    lines = [f"CHECK (water depth {ocean.water_depth:g} m, propagation {ocean.propagation})", "Uniform TL at 25 Hz:"]
    for r in (100, 1_000, 10_000, 100_000):
        lines.append(f"  {r/1000:>5g} km: {transmission_loss_homogeneous(r, 25.0, ocean):6.2f} dB")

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


def sweep_check_lines(sweep, no_effect, sensitivity):    # key numbers of the distance sweep and the sensitivity table
    blue = "Balaenoptera musculus"
    d_max = sweep.ship_distance_km.max()
    lines = [f"Distance sweep: rows {len(sweep)}, NaN {int(sweep.isna().sum().sum())}",
             f"Blue whale, smallest ship distance with range >= {NO_EFFECT_PCT:g} % of the no-ship range:"]
    for row in no_effect[no_effect.species == blue].itertuples():
        distance = f"not reached within {d_max:g} km" if np.isnan(row.no_effect_distance_km) else f"{row.no_effect_distance_km:.2f} km"
        lines.append(f"  {row.ship:<30} {distance}   (range at {d_max:g} km: {row.range_pct_at_max_distance:.2f} %)")

    lines.append("Blue whale, no-ship range_km:")
    for parameter, values, label in (("detection_threshold_db", SENS_DT, "DT = {:g} dB"), ("sea_state", SENS_SEA_STATE, "sea state {:g}"),
                                     ("transition_range_m", SENS_R0, "r0 = {:g} m")):
        for value in (min(values), max(values)):
            row = sensitivity[(sensitivity.species == blue) & (sensitivity.parameter == parameter) & (sensitivity.value == value)].iloc[0]
            lines.append(f"  {label.format(value):<14} {row.range_km:8.2f}" + (" (lower limit, end of the range grid)" if row.range_is_lower_limit else ""))
    return lines


def settings_lines(oceans):
    lines = ["SETTINGS", f"RUN_NAME: {RUN_NAME}", "Detection thresholds (SNR, dB): "
             + ", ".join(f"{sp.nickname} {sp.detection_threshold:g}" for sp in SPECIES),
             "Ship distances (km): " + ", ".join(f"{d/1000:g}" for d in SHIP_DISTANCES),
             f"Solver check: {RUN_SOLVER_CHECK}, frequencies (Hz): " + ", ".join(f"{f:g}" for f in SOLVER_CHECK_FREQS),
             f"Sweep: {len(SWEEP_DISTANCES)} ship distances, {SWEEP_DISTANCES[0]/1000:g}-{SWEEP_DISTANCES[-1]/1000:g} km, NO_EFFECT_PCT {NO_EFFECT_PCT:g}",
             f"Sensitivity: DT {SENS_DT} dB, sea state {SENS_SEA_STATE}, r0 {SENS_R0} m"]
    for ocean in oceans:
        lines.append(f"Ocean: water depth {ocean.water_depth:g} m, propagation {ocean.propagation}, "
                     f"sea state {ocean.sea_state}, shipping activity {ocean.shipping_activity:g}")
    return lines


# ----------------------------------------------------------------------
# Main
def main():
    start = time.perf_counter()
    oceans = [OCEAN, OCEAN_DEEP]

    # One table with both water depths
    tables = [run_scenarios(ocean=ocean) for ocean in oceans]
    for ocean, table in zip(oceans, tables):
        table.insert(0, "water_depth_m", ocean.water_depth)
    pd.concat(tables, ignore_index=True).to_csv(TABLE_DIR / "results.csv", index=False)

    # Only the sound speed plot depends on the water depth, so the other figures are made once
    for ocean in oceans:
        save_figure(plot_ssp_with_depths(ocean), f"ssp_{ocean.water_depth:g}m")
    save_figure(plot_spectra_overlap(OCEAN), "spectra_overlap")
    save_figure(plot_range_per_species(tables[0], OCEAN), "range_per_species")
    save_figure(plot_tl_vs_range(OCEAN), "tl_vs_range")

    # Distance sweep, example levels, heatmap and sensitivity
    start_sweep = time.perf_counter()
    sweep = run_sweep(OCEAN)
    no_effect = no_effect_table(sweep)
    sensitivity = run_sensitivity(OCEAN)
    sweep.to_csv(TABLE_DIR / "sweep.csv", index=False)
    no_effect.to_csv(TABLE_DIR / "no_effect_distance.csv", index=False)
    sensitivity.to_csv(TABLE_DIR / "sensitivity.csv", index=False)
    save_figure(plot_range_vs_distance(sweep, OCEAN), "range_vs_distance")
    save_figure(plot_received_vs_range(OCEAN), "received_vs_range")
    save_figure(plot_reduction_heatmap(run_scenarios(distances=[10_000, 100_000], ocean=OCEAN), OCEAN), "reduction_heatmap")
    save_figure(plot_sensitivity(sensitivity, OCEAN), "sensitivity")
    sweep_time = time.perf_counter() - start_sweep

    # Validation of the uniform model (slow, see RUN_SOLVER_CHECK)
    solver_checks = solver_vs_uniform_check(OCEAN)
    if solver_checks:
        save_figure(plot_solver_vs_uniform(solver_checks[0]), "solver_vs_uniform")

    checks = check_lines(tables[0], OCEAN, solver_checks) + sweep_check_lines(sweep, no_effect, sensitivity)
    run_time = f"Run time: {time.perf_counter() - start:.1f} s (sweep, example levels, heatmap and sensitivity: {sweep_time:.1f} s)"
    log = settings_lines(oceans) + [run_time, ""] + checks
    (RUN_DIR / "run_log.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(checks + ["", run_time, f"Output: {RUN_DIR}"]))

    if SHOW:
        plt.show()
    plt.close("all")


if __name__ == "__main__":
    main()

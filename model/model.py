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
from scipy.integrate import solve_ivp

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# Output folders, relative to this file, so the script can be started from anywhere
ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = ROOT / "outputs" / "figures"
TABLE_DIR = ROOT / "outputs" / "tables"
FIG_DIR.mkdir(parents=True, exist_ok=True)
TABLE_DIR.mkdir(parents=True, exist_ok=True)


# -----------------------------------------------------------------------
# 1. Input Data

# Data structures
@dataclass
class Species:
    name: str
    nickname: str
    f_min: float             # Hz, communication band
    f_max: float             # Hz
    source_level: float      # dB re 1 uPa @ 1 m
    calling_depth: float     # m
    max_depth: float         # m
    detection_threshold: float = 0.0   # dB SNR needed to hear the call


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


# Whale species            (name, nickname, f_min (Hz), f_max (Hz), SL (dB re 1 muPa @ 1m), call depth (m), max depth (m), DT (dB re 1 muPa))
SPECIES: list[Species] = [
    Species(name="Balaenoptera musculus",       nickname= "Blue whale",                 f_min=15,   f_max=40,   source_level=189, calling_depth=30, max_depth=500, detection_threshold=5),
    Species(name="Balaenoptera physalus",       nickname= "Fin whale",                  f_min=15,   f_max=30,   source_level=185, calling_depth=20, max_depth=470, detection_threshold=5),
    Species(name="Balaenoptera borealis",       nickname= "Sei Whale",                  f_min=30,   f_max=80,   source_level=160, calling_depth=15, max_depth=300, detection_threshold=5),
    Species(name="Balaenoptera acutorostrata",  nickname= "Minke Whale",                f_min=50,   f_max=400,  source_level=165, calling_depth=20, max_depth=250, detection_threshold=5),
    Species(name="Megaptera novaeangliae",      nickname= "Humpback Whale",             f_min=80,   f_max=3000, source_level=160, calling_depth=20, max_depth=616, detection_threshold=5),
    Species(name="Eubalaena glacialis",         nickname= "North Atlantic Right Whale", f_min=50,   f_max=510,  source_level=170, calling_depth=10, max_depth=300, detection_threshold=5),]

# Ship types               (name, f_min, f_max, spectral level,  f_ref, rolloff)
SHIPS: list[ShipClass] = [
    ShipClass(name="Cruise ship",                    f_min=20,  f_max=10000,  spectral_level=162,  f_ref=63,  rolloff=-22),
    ShipClass(name="Container ship",                 f_min=10,  f_max=20000,  spectral_level=168,  f_ref=50,  rolloff=-20),
    ShipClass(name="Tankers",                        f_min=10,  f_max=10000,  spectral_level=164,  f_ref=50,  rolloff=-21),
    ShipClass(name="Bulk carriers",                  f_min=15,  f_max=10000,  spectral_level=162,  f_ref=60,  rolloff=-20),
    ShipClass(name="Fishing vessels",                f_min=50,  f_max=20000,  spectral_level=146,  f_ref=125, rolloff=-18),
    ShipClass(name="Offshore and Research vessels",  f_min=20,  f_max=50000,  spectral_level=158,  f_ref=100, rolloff=-19),]

# Ocean FILL IN RIGHT VALUES
OCEAN = OceanParams(
    sofar_axis_depth=1300,
    water_depth=3519,
    sea_state= 3,
    shipping_activity= 0.5,
    transition_range=1000,
)
OCEAN_DEEP = replace(OCEAN, water_depth=5000.0)   # PLACEHOLDER deep-basin depth, source needed

# Scenario settings (what run_scenarios loops over)
SHIP_DISTANCES = [1_000, 10_000, 50_000, 200_000]   # m
FREQUENCIES = np.logspace(0, 4.5, 500)              # Hz, 1 Hz .. ~30 kHz
RANGES = np.logspace(1, 6.5, 2000)                  # m, 10 m .. ~3000 km
DEPTHS = np.linspace(0, OCEAN.water_depth, 500)     # m, for the sound speed plot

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
    if ocean.propagation == "sofar":
        return transmission_loss_sofar(r, f, ocean, z_src, z_rcv)
    return transmission_loss_homogeneous(r, f, ocean)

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
    k = (2*np.pi*f)/sound_speed_profile(z, ocean)           # Real wavenumber k [rad/m] using depth-dependent sound speed c(z)
    k_complex = k + 1j*thorp_absorption(f)/8.686/1000       # Imaginary part adds Thorp absorption (converted from dB/km to Np/m)

    return k_complex


def ode_couple(r, s, f, z, ocean, m):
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
    ok = snr(species, ranges, noise, ocean) >= species.detection_threshold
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

# ----------------------------------------------------------------------
# 8. Plots
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"            # text, secondary text, gridlines, axes
SHIP_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]   # fixed order: one colour per ship in SHIPS
DISTANCE_COLORS = ["#0e3d7e", "#1b64be", "#338ced", "#84b9f3"]                # one hue, closer ship = darker
BAND_COLOR = "#9c9c9c"                                                       # neutral, so call bands don't look like a ship

PLOT_STYLE = {
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
    "xtick.color": INK_2, "ytick.color": INK_2, "legend.frameon": False,
}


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
        ax_full.set(title="Munk sound speed profile", xlabel="Sound speed (m/s)", ylabel="Depth (m)")

        # Right: the top of the column, where the whales call and the ships make noise
        z = np.linspace(0, zoom, 200)
        ax_top.plot(sound_speed_profile(z, ocean), z, color=INK, lw=2)
        for depth, names in sorted(by_depth.items()):
            c = sound_speed_profile(depth, ocean)
            ax_top.plot(c, depth, "o", ms=8, color=INK, mec="white", mew=2, zorder=3)
            ax_top.annotate(f"{depth:g} m: " + ", ".join(names), (c, depth), xytext=(10, 0), textcoords="offset points",
                            va="center", color=INK)
        for depth in ship_depths:
            c = sound_speed_profile(depth, ocean)
            ax_top.plot(c, depth, "v", ms=9, color=INK_2, mec="white", mew=2, zorder=3)
            ax_top.annotate(f"{depth:g} m: ship propeller", (c, depth), xytext=(10, 0), textcoords="offset points",
                            va="center", color=INK_2)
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

        for ship, color in zip(ships, SHIP_COLORS):
            received = ship_source(ship, f) - transmission_loss(r_ship, f, ocean, z_src=ship.depth, z_rcv=listener_depth)
            ax.plot(f, np.where(np.isfinite(received), received, np.nan), color=color, lw=1.8, label=ship.name)
        ambient = ambient_noise(f, ocean)
        ax.plot(f, ambient, color=INK, lw=2.5, label="Ambient noise (no ship)")
        ax.set_ylim(bottom=np.min(ambient) - 15)                                # ship curves far below the ambient noise don't matter
        ax.set(title=f"Ship noise received at {r_ship/1000:g} km vs. ambient noise (sea state {ocean.sea_state})",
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
        ax_band.set(title="Call bands", xscale="log", xlabel="Frequency (Hz)", ylabel="Species", xlim=(f[0], f[-1]))

        fig.tight_layout()
    return fig


def plot_range_per_species(results=None):    # range with vs. without ship, one panel per ship type
    results = run_scenarios() if results is None else results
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
            for d, color in zip(distances, DISTANCE_COLORS):
                r = sub[sub.ship_distance_km == d].set_index("species").range_km[species]
                ax.scatter(r, y, s=36, color=color, edgecolors="white", linewidths=1.5, zorder=3, label=f"Ship at {d:g} km")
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
        fig.suptitle("Communication range with and without a ship", x=0.01, ha="left", fontweight="bold", color=INK, fontsize=11)
        fig.legend(handles[::-1], labels[::-1], loc="upper left", bbox_to_anchor=(0.01, 0.955), ncol=len(handles), labelcolor=INK)
        fig.text(0.01, 0.005, f"Dotted line: end of the range grid ({grid_end:,.0f} km). A range there is a lower limit.",
                 color=INK_2, ha="left", va="bottom")
        fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    return fig

# ----------------------------------------------------------------------
# Main
if __name__ == "__main__":
    results = run_scenarios()
    print(results)
    results.to_csv(TABLE_DIR / "results.csv", index=False)
    plot_ssp_with_depths()
    plot_spectra_overlap()
    plot_range_per_species(results)
    plt.show()
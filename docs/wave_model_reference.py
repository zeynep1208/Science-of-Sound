"""
Reference implementation of the SOFAR model (normal modes of the depth-dependent wave equation).
Tested on 18 Dec 2026 against model/model.py (the version with run_sweep, sensitivity and the Helmholtz
solver check). Port each part into model/model.py at the place named in its header; do not import this file.
"""

# ======================================================================
# PART A. Imports: add these next to the existing imports
# ======================================================================
import hashlib
from functools import lru_cache
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eigh_tridiagonal


# ======================================================================
# PART B. Replace the OceanParams dataclass by this one (frozen = hashable, needed for the caches)
# ======================================================================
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
# PART C. INPUTS block: replace OCEAN and OCEAN_DEEP by this (everything else in INPUTS stays)
# ======================================================================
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
OCEAN_DEEP = replace(OCEAN, water_depth=5000.0)   # PLACEHOLDER deep-basin depth, source needed
OCEAN_UNIFORM = replace(OCEAN, propagation="uniform")   # comparison model (independent of depth)

# Wave model (normal modes) numerics, ASSUMPTION
WAVE_MAX_FREQ = 500.0             # Hz; above this the geometric part keeps its 500 Hz value and only Thorp absorption grows
WAVE_MIN_FREQ = 10.0              # Hz; below this the 10 Hz value is used
WAVE_FREQS_PER_OCTAVE = 6         # frequencies at which modes are computed; TL is interpolated in between
WAVE_POINTS_PER_WAVELENGTH = 10   # depth grid step = (1500 m/s / f) / this
WAVE_SEDIMENT_WAVELENGTHS = 10    # thickness of the sediment layer in the model, in sediment wavelengths



# ======================================================================
# PART D. Right after FIG_DIR / TABLE_DIR are created
# ======================================================================
MODE_CACHE_DIR = ROOT / "outputs" / "mode_cache"     # normal modes, shared by all runs (delete the folder to recompute)
MODE_CACHE_DIR.mkdir(parents=True, exist_ok=True)



# ======================================================================
# PART E. Replace transmission_loss by this
# ======================================================================
def transmission_loss(r, f, ocean, z_src=None, z_rcv=None):   # single entry point for all losses
    if ocean.propagation == "uniform":
        return transmission_loss_homogeneous(r, f, ocean)
    if ocean.propagation == "sofar":
        return transmission_loss_sofar(r, f, ocean, z_src, z_rcv)
    raise ValueError(f"propagation must be 'uniform' or 'sofar', not {ocean.propagation!r}")


# ======================================================================
# PART F. Delete transmission_loss_weighted. Put this section right AFTER section 4.1 (Helmholtz solver)
# ======================================================================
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

MODE_SOLVER_VERSION = 1                      # raise this after changing sound_speed_profile or the solver: old cache files are then ignored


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
    normalised so that the integral of phi_n^2 / rho over depth is 1 (rho = 1 in water). Stored in outputs/mode_cache/."""
    key = repr((MODE_SOLVER_VERSION, round(float(f), 6), mode_ocean(ocean), depths, WAVE_POINTS_PER_WAVELENGTH, WAVE_SEDIMENT_WAVELENGTHS))
    cache_file = MODE_CACHE_DIR / (hashlib.sha1(key.encode()).hexdigest()[:20] + ".npz")
    if cache_file.exists():
        with np.load(cache_file) as data:
            return data["k"], data["phi"]
    k, phi_at = solve_modes(f, ocean, depths)
    np.savez(cache_file, k=k, phi=phi_at)
    return k, phi_at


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
    k2, psi = eigh_tridiagonal(diag, off, select="v", select_range=(k2_cut, 1.0001*max(K2_above.max(), K2_below.max())))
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



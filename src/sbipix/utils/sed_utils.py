"""
SED processing utilities for SBIPIX.
"""

import numpy as np


def mag_conversion(x, convert_to='mag'):
    """
    Convert between magnitudes and fluxes.

    Parameters
    ----------
    x : float or np.ndarray
        Input value(s) to convert
    convert_to : str, optional
        Conversion type: 'mag' for magnitudes, 'flux' for fluxes (default: 'mag')

    Returns
    -------
    float or np.ndarray
        Converted value(s)
        
    Notes
    -----
    Uses AB magnitude system with zero point of 3631 Jy.
    For magnitude: mag = -2.5 * log10(flux_μJy / 3631e6)
    For flux: flux_μJy = 3631e6 * 10^(-mag/2.5)
    """
    if convert_to == 'mag':
        return -2.5 * np.log10(x * 1e-6 / 3631)
    elif convert_to == 'flux':  # Return in microjansky
        return (3631 / 1e-6) * 10 ** (x / (-2.5))
    else:
        raise ValueError("convert_to must be 'mag' or 'flux'")


def compute_surface_density(stellar_mass_map, pixel_scale, D_A):
    """
    Compute stellar mass surface density (M☉/kpc²) from stellar mass per pixel.
    
    Parameters
    ----------
    stellar_mass_map : np.ndarray
        Stellar mass per pixel (M☉/pixel)
    pixel_scale : float
        Pixel scale (arcsec/pixel)
    D_A : float
        Angular diameter distance in kpc/arcsec at redshift z

    Returns
    -------
    np.ndarray
        Stellar mass surface density in M☉/kpc²
    """
    pixel_area_kpc2 = (pixel_scale * D_A) ** 2  # Convert pixel area to kpc²
    mass_surface_density = stellar_mass_map / pixel_area_kpc2  # M☉/kpc²
    return mass_surface_density


def compute_surface_density_with_uncertainty(stellar_mass_samples, pixel_scale, D_A):
    """
    Compute stellar mass surface density with uncertainty propagation.
    
    Parameters
    ----------
    stellar_mass_samples : np.ndarray
        Array of log stellar mass samples from posterior
    pixel_scale : float
        Pixel scale (arcsec/pixel)
    D_A : float
        Angular diameter distance in kpc/arcsec
    
    Returns
    -------
    tuple
        (median, std) of mass surface density in M☉/kpc²
    """
    pixel_area_kpc2 = (pixel_scale * D_A) ** 2
    # Transform all samples from log to linear space
    mass_density_samples = 10**stellar_mass_samples / pixel_area_kpc2
    
    return np.median(mass_density_samples), np.std(mass_density_samples)


def escalon(t, ti):
    """
    Step function for delayed SFH models.
    
    Parameters
    ----------
    t : float or np.ndarray
        Time values
    ti : float
        Start time of star formation
        
    Returns
    -------
    bool or np.ndarray
        True where t > ti, False otherwise
    """
    return t > ti


def tau_delayed_SFR(t, M, tau, t_i):
    """
    τ-delayed star formation rate (SFR) model.
    
    SFR(t) = (M/τ²) * (t-t_i) * exp(-(t-t_i)/τ) for t > t_i, 0 otherwise
    
    Parameters
    ----------
    t : float or np.ndarray
        Cosmic time (Gyr)
    M : float
        Normalization (total stellar mass formed; cancels out in ratios)
    tau : float
        Characteristic timescale (Gyr)
    t_i : float
        Initial time of star formation (Gyr)
    
    Returns
    -------
    float or np.ndarray
        Star formation rate at time t
    """
    if t < t_i:
        return 0.0
    else:
        return M / tau**2 * (t - t_i) * np.exp(-(t - t_i) / tau)


def sfh_delayed_exponential(t, logmassval, tau, ti):
    """
    Delayed exponential SFH model from Simha et al. 2014.
    
    Parameters
    ----------
    t : np.ndarray
        Time bins in Gyr
    logmassval : float
        Log stellar mass in M☉
    tau : float
        Timescale of decrease in Gyr
    ti : float
        Time since SF began in Gyr
        
    Returns
    -------
    tuple
        (sfh, timeax) where sfh is SFR in M☉/Gyr and timeax is time axis in Gyr
    """
    # NOTE FOR CODE OWNER -- normalisation and evaluation changed, please review.
    # Original implementation (kept for reference):
    #     from scipy import integrate
    #     integral_result = integrate.quad(
    #         lambda t: (t-ti) * np.exp(-(t-ti)/tau) * escalon(t, ti),
    #         np.min(t), np.max(t)
    #     )
    #     A = 10**logmassval / integral_result[0]
    #     sfh = A * (t-ti) * np.exp(-(t-ti)/tau) * escalon(t, ti)
    # It failed in three ways under the priors used in
    # generate_atlas_parametric (tau log-uniform 0.01-100 Gyr, ti uniform in
    # [0, age(z)]):
    #   1. exp(-(t-ti)/tau) was evaluated for t < ti too, where it overflows to
    #      inf once ti/tau > ~709; inf * escalon(=0) = NaN, so the whole SFH
    #      became NaN (~1.8% of draws at z=0.1). The atlas then clipped it to
    #      1e-33, giving galaxies with ~no stars in the training set.
    #   2. quad (50 subdivisions over ~Gyr) can miss a narrow burst (small tau),
    #      underestimating the integral: e.g. tau=0.01, ti=6.5, z=0.1 gave
    #      1e18 Msun instead of 1e10.
    #   3. If SF started within a few Myr of the end of the grid, quad can
    #      return exactly 0.0 -> ZeroDivisionError, which aborts the whole
    #      atlas run (~0.1-0.35% of draws, any tau).
    # The replacement uses the exact integral and only evaluates the formula
    # where t > ti. Tested on 18,000 prior draws (z = 0.1-6): no NaN, no
    # exceptions, and the SFH integrates to 10**logmassval to better than
    # 1e-4 in every case. Where the original worked, the two agree to <0.1%
    # (the original's own quad accuracy), so only the broken cases change.
    # Remaining limitation (not changed here): generate_atlas_parametric uses
    # a 1000-point grid (~12 Myr spacing at low z), coarser than tau=10 Myr,
    # so FSPS still sees a poorly sampled version of the narrowest bursts.
    from scipy.special import gammainc

    t = np.asarray(t, dtype=float)

    # Exact normalisation: int (t'-ti) exp(-(t'-ti)/tau) dt' from a to b
    # = tau^2 * [P(2, (b-ti)/tau) - P(2, (a-ti)/tau)], with P the regularised
    # lower incomplete gamma function, P(2, x) = 1 - exp(-x) * (1 + x).
    # gammainc stays accurate for tiny x, where the closed form would cancel to 0.
    a = max(np.min(t), ti)
    b = np.max(t)
    if b > a:
        integral = tau**2 * (gammainc(2, (b - ti) / tau) - gammainc(2, (a - ti) / tau))
    else:
        integral = 0.0

    if not integral > 0:
        # SF starts at or after the end of the grid: no stars formed in it.
        return np.zeros_like(t), t

    A = 10**logmassval / integral

    # Evaluate only where t > ti (dt = 0 elsewhere gives exactly 0, no overflow)
    dt = np.where(t > ti, t - ti, 0.0)
    sfh = A * dt * np.exp(-dt / tau)
    return sfh, t  # Units are M☉/Gyr & Gyr


def convert_to_microjansky(spec, zval, cosmo):
    """
    Convert spectrum to microjansky units.
    
    Parameters
    ----------
    spec : np.ndarray
        Spectrum in L☉/Hz
    zval : float
        Redshift
    cosmo : astropy.cosmology object
        Cosmology for distance calculations
        
    Returns
    -------
    np.ndarray
        Spectrum in microjansky
    """
    # Luminosity distance
    d_L = cosmo.luminosity_distance(zval).to('cm').value
    
    # Convert from L☉/Hz to erg/s/Hz
    L_sun = 3.828e33  # erg/s
    spec_erg = spec * L_sun
    
    # Convert to flux at Earth: F = L / (4π d_L²)
    flux_erg = spec_erg / (4 * np.pi * d_L**2)
    
    # Convert to Jansky (1 Jy = 1e-23 erg/s/cm²/Hz)
    flux_jy = flux_erg / 1e-23
    
    # Convert to microjansky
    flux_ujy = flux_jy * 1e6
    
    return flux_ujy
"""
Galaxy simulation functions for SBIPIX training data generation.

This module uses FSPS (Conroy & Gunn 2010) and dense_basis (Iyer et al. 2019) for stellar population synthesis
and filter convolution. The optional AGN component uses FSPS's built-in Nenkova et al. (2008) CLUMPY torus
templates (the same ones Prospector/Leja et al. 2018 use), via the `fagn`/`agn_tau` FSPS parameters.
"""

import os
import numpy as np
import hickle
from tqdm import tqdm
from astropy.cosmology import FlatLambdaCDM
import dense_basis as db

from ..utils.sed_utils import sfh_delayed_exponential, convert_to_microjansky


def generate_atlas_parametric(priors, N_pregrid=10, initial_seed=42, store=True,
                             filter_list='filter_list.dat', filt_dir='filters/',
                             norm_method='median', z_step=0.01, sp=None,
                             cosmology=None, fname=None, path='pregrids/',
                             lam_array_spline=[], rseed=None,
                             add_agn=False, f_agn_min=1e-5, f_agn_max=3.0,
                             tau_agn_min=5.0, tau_agn_max=150.0):
    """
    Generate a pregrid of galaxy properties and corresponding SEDs using parametric SFH.

    Uses τ-delayed star formation history: SFR(t) ∝ (t-t_i) * exp(-(t-t_i)/τ)
    Based on dense_basis framework (Iyer et al. 2019).

    Parameters
    ----------
    priors : dense_basis.Priors object
        Prior distributions for galaxy parameters
    N_pregrid : int, optional
        Number of SEDs in the pre-grid (default: 10)
    initial_seed : int or None, optional
        Seed for NumPy's global RNG, used when rseed is None. Pass None
        (with rseed=None) for an unseeded run (default: 42)
    store : bool, optional
        Flag whether to store results or return as output (default: True)
    filter_list : str, optional
        File containing list of filter curves (default: 'filter_list.dat')
    filt_dir : str, optional
        Directory containing filter files (default: 'filters/')
    norm_method : str, optional
        Normalization for SEDs: 'none', 'max', 'median', 'area' (default: 'median')
    z_step : float, optional
        Step size in redshift for filter curve grid (default: 0.01)
    sp : fsps.StellarPopulation, optional
        FSPS stellar population object (default: None, will create one)
    cosmology : astropy.cosmology object, optional
        Cosmology object (default: None, will create FlatLambdaCDM)
    fname : str, optional
        Filename for saving (default: None, auto-generated)
    path : str, optional
        Directory for saving results (default: 'pregrids/')
    lam_array_spline : list, optional
        Wavelength array for spline interpolation (default: [])
    rseed : int, optional
        Random seed; overrides initial_seed when given (default: None)
    add_agn : bool, optional
        If True, add the FSPS Nenkova et al. (2008) AGN torus component
        to each SED. Adds 'f_agn' and 'tau_agn' (linear values) to the
        atlas (default: False)
    f_agn_min, f_agn_max : float, optional
        Prior range for the AGN luminosity fraction (FSPS `fagn`; AGN
        luminosity relative to the bolometric stellar luminosity, can
        exceed 1). Sampled log-uniformly, so must be > 0. Defaults follow
        Leja et al. (2018) (default: 1e-5, 3.0)
    tau_agn_min, tau_agn_max : float, optional
        Prior range for the torus optical depth (FSPS `agn_tau`).
        Sampled log-uniformly, so must be > 0. The Nenkova templates
        cover 5-150; values outside that range are not covered by the
        templates (default: 5.0, 150.0)

    Returns
    -------
    dict or None
        If store=False, returns dictionary with simulated data.
        If store=True, saves to file and returns None.

    Notes
    -----
    The parametric SFH uses a τ-delayed model where star formation begins at
    cosmic time t_i and follows SFR(t) = (M/τ²)(t-t_i)exp(-(t-t_i)/τ).

    This function extends dense_basis.generate_atlas() to support parametric SFHs.

    Output dictionary contains:
    - 'zval': Redshift values
    - 'sfh_tuple': SFH parameters [M*, M*_formed, SFR, τ, t_i, Nparam]
    - 'mstar': Surviving stellar mass
    - 'sfr': log SFR averaged over the last 100 Myr (M☉/yr)
    - 'dust': Dust attenuation values
    - 'met': Metallicity values
    - 'sed': Simulated SEDs
    - 'f_agn', 'tau_agn': AGN parameters (only if add_agn=True)
    """
    # Set up defaults
    if cosmology is None:
        cosmology = FlatLambdaCDM(H0=70, Om0=0.3)

    if sp is None:
        import fsps
        sp = fsps.StellarPopulation(
            compute_vega_mags=False, zcontinuous=1, sfh=0, imf_type=1,
            logzsol=0.0, dust_type=2, dust2=0.0, add_neb_emission=True
        )

    print('Generating atlas with:')
    print(f'N_pregrid: {N_pregrid}, Parametric SFH (delayed-tau model)')
    if add_agn:
        print('AGN component: FSPS Nenkova et al. (2008) torus enabled (fagn, agn_tau)')

    # rseed overrides initial_seed; pass initial_seed=None (and no rseed)
    # for an unseeded run
    seed = rseed if rseed is not None else initial_seed
    if seed is not None:
        print(f'Setting random seed to: {seed}')
        np.random.seed(seed)

    # Initialize storage arrays
    zval_all = []
    sfh_tuple_all = []
    dust_all = []
    met_all = []
    sed_all = []
    mstar_all = []
    sfr_all = []
    f_agn_all = []
    tau_agn_all = []

    Nparam = 2  # For parametric SFH

    for i in tqdm(range(int(N_pregrid)), desc="Generating parametric SEDs"):
        # Sample parameters from priors

        zval = priors.sample_z_prior()
        massval = priors.sample_mass_prior()

        # Sample τ-delayed SFH parameters
        ti = np.random.uniform(0.0, cosmology.age(zval).value)[0] # Time when SF began, cosmic (Gyr)
        tau =  10**(np.random.uniform(np.log10(1e-2), np.log10(100)))  # Timescale of decrease (Gyr)

        # Generate SFH
        t = np.linspace(0, cosmology.age(zval).value, 1000)
        sfh, timeax = sfh_delayed_exponential(t, massval, tau, ti)
        sfh = sfh / 1e9  # Convert M☉/Gyr -> M☉/yr

        # Sample other parameters
        dust = priors.sample_Av_prior()
        met = priors.sample_Z_prior()

        # Ensure SFH is valid
        sfh = np.where(np.isnan(sfh) | (sfh < 1e-33), 1.1e-33, sfh)

        # Sample AGN parameters
        if add_agn:
            f_agn = 10**np.random.uniform(np.log10(f_agn_min), np.log10(f_agn_max))
            tau_agn = 10**np.random.uniform(np.log10(tau_agn_min), np.log10(tau_agn_max))
        else:
            f_agn, tau_agn = 0.0, 0.0

        # Generate spectrum
        specdetails = [sfh, timeax, dust, met, zval]
        agn_kwargs = dict(add_agn=add_agn, f_agn=f_agn, tau_agn=tau_agn)

        if len(lam_array_spline) > 0:
            sed = makespec_parametric(
                specdetails, priors, sp, cosmology, filter_list,
                filt_dir, return_spec=lam_array_spline, peraa=True, **agn_kwargs
            )
        else:
            # Generate full spectrum first time to set up filter grid
            lam, spec_ujy = makespec_parametric(
                specdetails, priors, sp, cosmology, filter_list,
                filt_dir, return_spec=True, **agn_kwargs
            )

            if i == 0:
                # Create filter transmission curve grid for faster computation
                fc_zgrid = np.arange(
                    priors.z_min - z_step,
                    priors.z_max + z_step,
                    z_step
                )

                temp_fc, temp_lz, temp_lz_lores = db.make_filvalkit_simple(
                    lam, priors.z_min, fkit_name=filter_list, filt_dir=filt_dir
                )

                fcs = np.zeros((temp_fc.shape[0], temp_fc.shape[1], len(fc_zgrid)))
                lzs = np.zeros((temp_lz.shape[0], len(fc_zgrid)))
                lzs_lores = np.zeros((temp_lz_lores.shape[0], len(fc_zgrid)))

                for j in range(len(fc_zgrid)):
                    fcs[:, :, j], lzs[:, j], lzs_lores[:, j] = db.make_filvalkit_simple(
                        lam, fc_zgrid[j], fkit_name=filter_list, filt_dir=filt_dir
                    )

            # Use pre-computed filter grid
            fc_index = np.argmin(np.abs(zval - fc_zgrid))
            sed = db.calc_fnu_sed_fast(spec_ujy, fcs[:, :, fc_index])

        # Normalization
        norm_fac = 1.0
        sed = sed / norm_fac
        mstar = np.log10(sp.stellar_mass / norm_fac)
        mformed = np.log10(sp.formed_mass / norm_fac)
        # NOTE -- SFR averaging window changed, please review.
        # Original line (kept for reference):
        #     sfr = np.log10(np.mean(sfh[-100:]))  # Averaged over last 100 Myr
        # `timeax` has 1000 evenly spaced points from t=0 to the age of the
        # universe at zval, so sfh[-100:] spans the last ~10% of cosmic age,
        # NOT 100 Myr (~1.2 Gyr at z=0.1, ~570 Myr at z=1, ~210 Myr at z=3;
        # only ~100 Myr at z~6). That biases log SFR high for declining or
        # quenched SFHs (+0.2 to +4 dex at low z) and low for recent bursts
        # (about -1 dex for a burst that started 50 Myr ago).
        # The replacement below averages over exactly the last 100 Myr: it
        # integrates the linearly interpolated SFH (the curve passed to FSPS)
        # from t1-0.1 to t1 Gyr and divides by the window length. Checked
        # against the exact delayed-tau result (gammainc(2, x), as in FSPS
        # sfr_avg): agrees to <0.003 dex.
        # Consequences to decide on:
        #   * Parametric atlases made before this change store the old SFR
        #     definition, so they are not directly comparable with new ones.
        #   * With a true 100 Myr window, long-quenched galaxies get log SFR
        #     down to ~-33 (set by the 1.1e-33 SFH floor above); you may want
        #     to clip log SFR at a chosen floor.
        # To restore the old behaviour, swap the block below for the original line.
        dt = 0.1  # averaging window in Gyr (100 Myr)
        t1 = timeax[-1]
        t0 = max(t1 - dt, timeax[0])
        tt = np.linspace(t0, t1, 2001)
        _trapz = getattr(np, 'trapezoid', None) or np.trapz  # NumPy 2 renamed trapz
        sfr = np.log10(_trapz(np.interp(tt, timeax, sfh), tt) / (t1 - t0))

        # Store SFH parameters
        sfh_tuple = np.array([mstar, mformed, sfr, tau, ti, Nparam])

        # Append to lists
        zval_all.append(zval)
        sfh_tuple_all.append(sfh_tuple)
        dust_all.append(dust)
        met_all.append(met)
        sed_all.append(sed)
        mstar_all.append(mstar)
        sfr_all.append(sfr)
        f_agn_all.append(f_agn)
        tau_agn_all.append(tau_agn)

    # Create output dictionary
    pregrid_dict = {
        'zval': np.array(zval_all),
        'sfh_tuple': np.array(sfh_tuple_all),
        'mstar': np.array(mstar_all),
        'sfr': np.array(sfr_all),
        'dust': np.array(dust_all),
        'met': np.array(met_all),
        'sed': np.array(sed_all)
    }
    if add_agn:
        pregrid_dict['f_agn'] = np.array(f_agn_all)
        pregrid_dict['tau_agn'] = np.array(tau_agn_all)

    if store:
        if fname is None:
            fname = 'sfh_pregrid_size'

        # makedirs (not mkdir) so nested paths like 'a/b/' work too
        if path:
            os.makedirs(path, exist_ok=True)
        outfile = f'{path}{fname}_{N_pregrid}_Nparam_{Nparam}.dbatlas'

        try:
            hickle.dump(
                pregrid_dict,
                outfile,
                compression='gzip',
                compression_opts=9
            )
        except Exception as e:
            print(f'Compressed save failed ({type(e).__name__}: {e}); storing without compression')
            hickle.dump(pregrid_dict, outfile)

        print(f'Saved atlas at: {outfile}')
        return None
    else:
        return pregrid_dict


def generate_atlas_dirichlet(priors, N_pregrid=10, initial_seed=42, store=True,
                            filter_list='filter_list.dat', filt_dir='filters/',
                            norm_method='median', z_step=0.01, sp=None,
                            cosmology=None, fname=None, path='pregrids/',
                            lam_array_spline=[], rseed=None,
                            add_agn=False, f_agn_min=1e-5, f_agn_max=3.0,
                            tau_agn_min=5.0, tau_agn_max=150.0):
    """
    Generate a pregrid of galaxy properties and corresponding SEDs using
    non-parametric (Dirichlet tx) SFHs, with an optional AGN torus
    component.

    This mirrors dense_basis.generate_atlas() (same tx sampling, SFH
    reconstruction, and filter convolution machinery, called directly from
    the installed dense_basis package), but routes spectrum generation
    through makespec_parametric() in this module so the AGN torus component
    is available -- dense_basis.generate_atlas() itself has no AGN support.

    Parameters
    ----------
    priors : dense_basis.Priors object
        Prior distributions for galaxy parameters (Nparam, tx_alpha, etc.)
    See generate_atlas_parametric() for all other parameters, which are
    identical (including the add_agn / f_agn / tau_agn parameters).

    Returns
    -------
    dict or None
        If store=False, returns dictionary with simulated data (same
        structure as dense_basis.generate_atlas(), plus 'f_agn'/'tau_agn'
        if add_agn=True). If store=True, saves to file and returns None.
    """
    if cosmology is None:
        cosmology = FlatLambdaCDM(H0=70, Om0=0.3)

    if sp is None:
        import fsps
        sp = fsps.StellarPopulation(
            compute_vega_mags=False, zcontinuous=1, sfh=0, imf_type=1,
            logzsol=0.0, dust_type=2, dust2=0.0, add_neb_emission=True
        )

    print('Generating atlas with:')
    print(f'N_pregrid: {N_pregrid}, Non-parametric (Dirichlet tx) SFH, Nparam={priors.Nparam}')
    if add_agn:
        print('AGN component: FSPS Nenkova et al. (2008) torus enabled (fagn, agn_tau)')

    # rseed overrides initial_seed; pass initial_seed=None (and no rseed)
    # for an unseeded run
    seed = rseed if rseed is not None else initial_seed
    if seed is not None:
        print(f'Setting random seed to: {seed}')
        np.random.seed(seed)

    zval_all = []
    sfh_tuple_all = []
    sfh_tuple_rec_all = []
    norm_all = []
    dust_all = []
    met_all = []
    sed_all = []
    mstar_all = []
    sfr_all = []
    f_agn_all = []
    tau_agn_all = []

    Nparam = priors.Nparam

    for i in tqdm(range(int(N_pregrid)), desc="Generating Dirichlet SEDs"):
        zval = priors.sample_z_prior()
        massval = priors.sample_mass_prior()

        if priors.sfr_prior_type == 'sSFRlognormal':
            sfrval = priors.sample_sfr_prior(zval=zval)
        else:
            sfrval = priors.sample_sfr_prior()
        txparam = priors.sample_tx_prior()
        sfh_tuple = np.hstack((massval, sfrval, Nparam, txparam))

        if priors.dynamic_decouple:
            priors.decouple_sfr_time = 100 * cosmology.age(zval).value / cosmology.age(0.1).value
        sfh, timeax = db.tuple_to_sfh(
            sfh_tuple, zval, decouple_sfr=priors.decouple_sfr,
            decouple_sfr_time=priors.decouple_sfr_time
        )

        temp = db.calctimes(timeax, sfh, priors.Nparam)
        temptuple = db.calctimes_to_tuple(temp)

        dust = priors.sample_Av_prior()
        met = priors.sample_Z_prior()

        # Sample AGN parameters
        if add_agn:
            f_agn = 10**np.random.uniform(np.log10(f_agn_min), np.log10(f_agn_max))
            tau_agn = 10**np.random.uniform(np.log10(tau_agn_min), np.log10(tau_agn_max))
        else:
            f_agn, tau_agn = 0.0, 0.0

        specdetails = [sfh, timeax, dust, met, zval]
        agn_kwargs = dict(add_agn=add_agn, f_agn=f_agn, tau_agn=tau_agn)

        if len(lam_array_spline) > 0:
            sed = makespec_parametric(
                specdetails, priors, sp, cosmology, filter_list,
                filt_dir, return_spec=lam_array_spline, peraa=True, **agn_kwargs
            )
        else:
            lam, spec_ujy = makespec_parametric(
                specdetails, priors, sp, cosmology, filter_list,
                filt_dir, return_spec=True, **agn_kwargs
            )

            if i == 0:
                fc_zgrid = np.arange(
                    priors.z_min - z_step, priors.z_max + z_step, z_step
                )
                temp_fc, temp_lz, temp_lz_lores = db.make_filvalkit_simple(
                    lam, priors.z_min, fkit_name=filter_list, filt_dir=filt_dir
                )

                fcs = np.zeros((temp_fc.shape[0], temp_fc.shape[1], len(fc_zgrid)))
                lzs = np.zeros((temp_lz.shape[0], len(fc_zgrid)))
                lzs_lores = np.zeros((temp_lz_lores.shape[0], len(fc_zgrid)))

                for j in range(len(fc_zgrid)):
                    fcs[:, :, j], lzs[:, j], lzs_lores[:, j] = db.make_filvalkit_simple(
                        lam, fc_zgrid[j], fkit_name=filter_list, filt_dir=filt_dir
                    )

            fc_index = np.argmin(np.abs(zval - fc_zgrid))
            sed = db.calc_fnu_sed_fast(spec_ujy, fcs[:, :, fc_index])

        # Normalization
        if norm_method == 'none':
            norm_fac = 1
        elif norm_method == 'max':
            norm_fac = np.amax(sed)
        elif norm_method == 'median':
            norm_fac = np.nanmedian(sed)
        elif norm_method == 'area':
            norm_fac = 10**(massval - 9)
        else:
            raise ValueError('undefined normalization argument')

        sed = sed / norm_fac
        norm = 1.0 / norm_fac
        mstar = np.log10(sp.stellar_mass / norm_fac)
        sfr = np.log10(sp.sfr / norm_fac)
        sfh_tuple[0] = sfh_tuple[0] - np.log10(norm_fac)
        sfh_tuple[1] = sfh_tuple[1] - np.log10(norm_fac)
        temptuple[0] = temptuple[0] - np.log10(norm_fac)
        temptuple[1] = temptuple[1] - np.log10(norm_fac)

        zval_all.append(zval)
        sfh_tuple_all.append(sfh_tuple)
        sfh_tuple_rec_all.append(temptuple)
        norm_all.append(norm)
        dust_all.append(dust)
        met_all.append(met)
        sed_all.append(sed)
        mstar_all.append(mstar)
        sfr_all.append(sfr)
        f_agn_all.append(f_agn)
        tau_agn_all.append(tau_agn)

    pregrid_dict = {
        'zval': np.array(zval_all),
        'sfh_tuple': np.array(sfh_tuple_all),
        'sfh_tuple_rec': np.array(sfh_tuple_rec_all),
        'norm': np.array(norm_all), 'norm_method': norm_method,
        'mstar': np.array(mstar_all), 'sfr': np.array(sfr_all),
        'dust': np.array(dust_all), 'met': np.array(met_all),
        'sed': np.array(sed_all)
    }
    if add_agn:
        pregrid_dict['f_agn'] = np.array(f_agn_all)
        pregrid_dict['tau_agn'] = np.array(tau_agn_all)

    if store:
        if fname is None:
            fname = 'sfh_pregrid_size'

        # makedirs (not mkdir) so nested paths like 'a/b/' work too
        if path:
            os.makedirs(path, exist_ok=True)
        outfile = f'{path}{fname}_{N_pregrid}_Nparam_{Nparam}.dbatlas'

        try:
            hickle.dump(
                pregrid_dict,
                outfile,
                compression='gzip',
                compression_opts=9
            )
        except Exception as e:
            print(f'Compressed save failed ({type(e).__name__}: {e}); storing without compression')
            hickle.dump(pregrid_dict, outfile)

        print(f'Saved atlas at: {outfile}')
        return None
    else:
        return pregrid_dict


def makespec_parametric(specdetails, priors, sp, cosmo, filter_list=[],
                       filt_dir=[], return_spec=False, peraa=False, input_sfh=False,
                       add_agn=False, f_agn=0.0, tau_agn=10.0):
    """
    Generate spectrum or SED from physical parameters using parametric SFH.

    Uses dense_basis framework for filter convolution and spectral processing.

    Parameters
    ----------
    specdetails : list
        If input_sfh=False: [sfh_tuple, dust, met, zval]
        If input_sfh=True: [sfh, timeax, dust, met, zval]
    priors : dense_basis.Priors object
        Prior distributions object
    sp : fsps.StellarPopulation
        FSPS stellar population object
    cosmo : astropy.cosmology object
        Cosmology object
    filter_list : list, optional
        List of filter files (default: [])
    filt_dir : list, optional
        Filter directory (default: [])
    return_spec : bool or np.ndarray, optional
        If True: return full spectrum
        If False: return photometric SED
        If array: return spectrum interpolated to given wavelengths (default: False)
    peraa : bool, optional
        Return spectrum per Angstrom (default: False)
    input_sfh : bool, optional
        Whether SFH is provided directly (default: False)
    add_agn : bool, optional
        If True, add FSPS's built-in Nenkova et al. (2008) AGN torus
        component (default: False)
    f_agn : float, optional
        FSPS `fagn`: AGN luminosity as a fraction of the bolometric stellar
        luminosity (can exceed 1) (default: 0.0)
    tau_agn : float, optional
        FSPS `agn_tau`: AGN torus optical depth. The Nenkova templates
        cover 5-150 (default: 10.0)

    Returns
    -------
    Various
        Depending on return_spec:
        - If True: (wavelength, spectrum) tuple
        - If False: photometric SED array
        - If array: interpolated spectrum

    Notes
    -----
    This function uses dense_basis for filter convolution
    """
    # Configure FSPS parameters
    sp.params['sfh'] = 3  # Tabular SFH
    sp.params['cloudy_dust'] = True
    sp.params['gas_logu'] = -2
    sp.params['add_igm_absorption'] = True
    sp.params['add_neb_emission'] = True
    sp.params['add_neb_continuum'] = True
    sp.params['imf_type'] = 1  # Chabrier

    # AGN torus (Nenkova et al. 2008, via FSPS's built-in templates)
    sp.params['fagn'] = f_agn if add_agn else 0.0
    sp.params['agn_tau'] = tau_agn if add_agn else 10.0

    # Extract parameters
    [sfh, tax, dust, met, zval] = specdetails
    sp.params['dust2'] = dust
    sp.params['logzsol'] = met
    sp.params['gas_logz'] = met  # Match stellar to gas-phase metallicity
    sp.params['zred'] = zval

    # Ensure SFH is valid
    sfh = np.where(np.isnan(sfh) | (sfh < 1e-33), 1e-33, sfh)
    sp.set_tabular_sfh(tax, sfh)

    # Generate spectrum
    # Add small time offset to get latest SSPs
    lam, spec = sp.get_spectrum(tage=cosmo.age(zval).value + 1e-4, peraa=peraa)
    spec_ujy = convert_to_microjansky(spec, zval, cosmo)

    # Return based on return_spec parameter
    if isinstance(return_spec, bool):
        if return_spec:
            return lam, spec_ujy
        else:
            # Generate photometric SED using dense_basis
            filcurves, _, _ = db.make_filvalkit_simple(
                lam, zval, fkit_name=filter_list, filt_dir=filt_dir
            )
            sed = db.calc_fnu_sed_fast(spec_ujy, filcurves)
            return sed
    else:
        # Interpolate to given wavelength array
        from scipy.interpolate import interp1d
        interp_func = interp1d(lam, spec_ujy, bounds_error=False, fill_value=0)
        return interp_func(return_spec)

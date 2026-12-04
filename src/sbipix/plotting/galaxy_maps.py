"""
Galaxy photometry / error / S/N maps and resolved parameter maps for SBIPIX
posteriors saved by sbipix.utils.resolved_inference.galaxy_inference_crop.

Usage (from a notebook):

    from sbipix.plotting.galaxy_maps import galaxy_maps
    galaxy_maps(sx, galaxy_id=gid, data="cosmos_sample.hdf5", plot='maps', ...)
"""

import os
import re

import numpy as np
import h5py
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from scipy import stats

from ..utils.cosmology import setup_cosmology

__all__ = ["galaxy_maps", "plot_photometry", "plot_errors", "plot_signal_to_noise",
           "plot_parameter_maps", "plot_error_maps"]


# Posterior columns are located by LABEL, never by position: the theta layout
# shifts with sx.both_masses / sx.parametric / sx.add_agn, and older groups
# without a 'theta' attr fall back to shorter label lists.
def _is_sfr(l):
    return 'SFR' in l and 'sSFR' not in l

def _is_formed_mass(l):
    return ('M_{*}' in l or 'M*' in l) and 'formed' in l

def _is_surviving_mass(l):
    return ('M_{*}' in l or 'M*' in l) and 'formed' not in l and 'SFR' not in l

def _is_tau(l):
    return ('tau' in l or 'τ' in l) and 'AGN' not in l

def _is_ti(l):
    return 't_i' in l or l.startswith('ti ')

def _is_tx(l):
    # Dirichlet formation times: t_{25%}, t_{50%}, t_{75%}, ...
    return re.search(r't_\{?\d', l) is not None

def _is_formation_time(l):
    return _is_tx(l) or _is_tau(l) or _is_ti(l)

def _label_index(labels, pred):
    hits = [i for i, l in enumerate(labels) if pred(l)]
    return hits[0] if hits else None


def galaxy_maps(sx, galaxy_id, data="cosmos_sample.hdf5",
                metric='mean', size=200, plot='phot', cmap='viridis',
                savefig=False, all_filters=False, plot_fraction=False,
                psf_fwhm=5.36, output_dir='./galaxy_maps_v13', group_name=None,
                av_is_log=None):
    """Generate and plot galaxy maps from SBIPIX inference results.

    av_is_log : which dust-prior variant to prefer when group_name is None
                and more than one exists for this galaxy -- True prefers the
                '_exp' group (exp dust prior), False/None prefers the flat-
                dust group. Either way, the other variant is still searched
                as a fallback if the preferred one isn't present. Ignored
                when group_name is given explicitly.
    """
    print(f'Processing Galaxy ID: {galaxy_id}')

    if savefig:
        os.makedirs(f'{output_dir}/{galaxy_id}', exist_ok=True)

    with h5py.File(data, "r") as hdf:
        filters = [f.decode('utf-8') for f in hdf["metadata"]["filters"]]
        grid_shape = hdf["metadata"].attrs["coordinates grid"]
        print(f"Filters: {len(filters)} available")
        print(f"Grid shape: {grid_shape}")

        galaxy = hdf[f"galaxies/{galaxy_id}"]
        z = galaxy.attrs['redshift']
        print(f"Redshift: {z:.2f}")

        n_filters = len(filters)
        phot_gal = np.full((n_filters, grid_shape[0], grid_shape[1]), np.nan)
        err_gal = np.full((n_filters, grid_shape[0], grid_shape[1]), np.nan)

        coordinates = galaxy["coordinates"][:]
        photometry = galaxy["photometry"][:]
        errors = galaxy["error"][:]

        for k in range(len(coordinates)):
            x, y = coordinates[k]
            phot_gal[:, x, y] = photometry[k]
            err_gal[:, x, y] = errors[k]

        if group_name is not None:
            posterior_groups = [group_name]
        else:
            # Search the group matching sx's CURRENT model config first --
            # otherwise a leftover group from a previous run under the other
            # SFH type (e.g. stale 'posterior_tau' sitting next to fresh
            # 'posteriors_dirichlet' for the same galaxy) silently wins just
            # because it's earlier in a fixed priority list. Flat- and
            # exp-dust-prior runs live in separate '..._exp'-suffixed groups
            # so both can coexist for the same galaxy; av_is_log picks which
            # to prefer, with the other tried as a fallback.
            base = 'posterior_tau' if sx.parametric else 'posteriors_dirichlet'
            _preferred = f'{base}_exp' if av_is_log else base
            all_known = ['posterior_tau', 'posterior_tau_exp', 'posterior_nonparametric',
                         'posteriors_dirichlet', 'posteriors_dirichlet_exp']
            posterior_groups = [_preferred] + [g for g in all_known if g != _preferred]

        # --- UPDATED: Initialize consistent_indices ---
        posteriors, max_sn, labels, consistent_indices = None, None, None, None

        for group_name in posterior_groups:
            if group_name in galaxy:
                print(f"Found posteriors: {group_name}")
                pg = galaxy[group_name]
                if 'posteriors' in pg:
                    posteriors = pg['posteriors'][:]
                    max_sn = pg['pixels_fitted'][:]

                    # --- NEW: Load consistent_indices from HDF5 if they exist ---
                    if 'consistent_indices' in pg:
                        consistent_indices = pg['consistent_indices'][:]
                    # ------------------------------------------------------------

                    if 'theta' in pg['posteriors'].attrs:
                        labels = [l.decode('utf-8') if isinstance(l, bytes) else str(l)
                                  for l in pg['posteriors'].attrs['theta']]
                    else:
                        labels = (['log(M*/M☉)', 'log(M*formed/M☉)', 'log(SFR)', 'τ [Gyr]', 'ti [Gyr]', '[M/H]', 'Av']
                                  if 'tau' in group_name else
                                  ['log(M*/M☉)', 'Age [Gyr]', '[M/H]', 'Av'])
                    print(f"Posterior shape: {posteriors.shape}")
                    print(f"Parameters: {labels}")
                    break

        if posteriors is None:
            print("No posteriors found in galaxy data!")
            print("Available groups:", list(galaxy.keys()))
            if plot != 'maps':
                print("Continuing with photometry/error plots only...")
            else:
                return

        # Append log(sSFR) = log(SFR) - log(M*) as an extra "parameter".
        # Prefers surviving mass; falls back to formed mass when the model
        # has only that (Dirichlet with both_masses=False).
        if posteriors is not None:
            sfr_idx = _label_index(labels, _is_sfr)
            mass_idx = _label_index(labels, _is_surviving_mass)
            if mass_idx is None:
                mass_idx = _label_index(labels, _is_formed_mass)
                if mass_idx is not None:
                    print("No surviving-mass column -> sSFR uses formed mass")
            if sfr_idx is None or mass_idx is None:
                print(f"No SFR/stellar-mass column in {labels} -> sSFR map skipped")
            else:
                log_sSFR = posteriors[:, :, sfr_idx] - posteriors[:, :, mass_idx]   # (n_pixels_fitted, n_samples)
                posteriors = np.concatenate([posteriors, log_sSFR[:, :, None]], axis=2)
                labels = labels + ['log(sSFR/yr$^{-1}$)']

        # Append mass-weighted age (analytic delayed-tau solution) as an extra
        # "parameter". Only defined for the tau model -- it needs tau and t_i,
        # which the Dirichlet parameterization (t_25/t_50/t_75) doesn't have.
        tau_idx = _label_index(labels, _is_tau) if posteriors is not None else None
        ti_idx = _label_index(labels, _is_ti) if posteriors is not None else None
        if posteriors is not None and 'tau' in group_name and tau_idx is not None and ti_idx is not None:
            tau_p = posteriors[:, :, tau_idx]
            ti_p = posteriors[:, :, ti_idx]
            t_obs = setup_cosmology().age(z).value  # age of universe at this redshift [Gyr]
            T = t_obs - ti_p
            exp_term = np.exp(-T / tau_p)
            # mass-weighted mean formation time, measured from onset t_i
            t_form = ((2 * tau_p ** 2 - (T ** 2 + 2 * tau_p * T + 2 * tau_p ** 2) * exp_term)
                      / (tau_p - (T + tau_p) * exp_term))
            mw_age = T - t_form  # age = time elapsed since that mean formation time
            posteriors = np.concatenate([posteriors, mw_age[:, :, None]], axis=2)
            labels = labels + ['$t_{mw}$ [Gyr]']

        f444w_idx = filters.index('JWST_F444W')
        max_index = np.unravel_index(np.nanargmax(phot_gal[f444w_idx, :, :]),
                                      phot_gal[f444w_idx].shape)

        ranges = [max_index[0] - size, max_index[0] + size,
                  max_index[1] - size, max_index[1] + size]
        ranges[0] = max(0, ranges[0])
        ranges[1] = min(grid_shape[0], ranges[1])
        ranges[2] = max(0, ranges[2])
        ranges[3] = min(grid_shape[1], ranges[3])

        if plot == 'phot':
            plot_photometry(phot_gal, filters, ranges, cmap, all_filters, savefig, galaxy_id, output_dir)
        elif plot == 'err':
            plot_errors(err_gal, filters, ranges, cmap, all_filters, savefig, galaxy_id, output_dir)
        elif plot == 'sn':
            plot_signal_to_noise(phot_gal, err_gal, filters, ranges, cmap, all_filters, savefig, galaxy_id, output_dir)
        elif plot == 'maps' and posteriors is not None:
            # --- UPDATED: Pass consistent_indices into the plotting function ---
            plot_parameter_maps(posteriors, max_sn, coordinates, labels, phot_gal, grid_shape, ranges,
                                 metric, cmap, savefig, galaxy_id, output_dir, plot_fraction,
                                 psf_fwhm, size, sx, filters, f444w_idx, consistent_indices)
            # -------------------------------------------------------------------
        elif plot == 'error_maps' and posteriors is not None:
            plot_error_maps(posteriors, max_sn, coordinates, labels, grid_shape, ranges, cmap,
                             savefig, galaxy_id, output_dir, sx, filters, f444w_idx)


def plot_photometry(phot_gal, filters, ranges, cmap, all_filters, savefig, galaxy_id, output_dir):
    f444w_idx = filters.index('JWST_F444W')   # FIXED — was [11]
    filter_indices = range(len(filters)) if all_filters else [f444w_idx]
    for i in filter_indices:
        fig, ax = plt.subplots(figsize=(6, 8))
        data_slice = phot_gal[i, ranges[0]:ranges[1], ranges[2]:ranges[3]]
        if np.any(np.isfinite(data_slice)):
            im = ax.imshow(data_slice, origin='lower', norm='log', cmap=cmap)
            filter_name = filters[i].split('_')[-1] if '_' in filters[i] else filters[i]
            cbar = plt.colorbar(mappable=im, label=f'Flux in {filter_name} [μJy]', location='top', ax=ax)
            cbar.ax.tick_params(labelsize=16)
        else:
            ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes, fontsize=16)
        ax.set_xticks([]); ax.set_yticks([])
        if savefig:
            plt.savefig(f'{output_dir}/{galaxy_id}/ID_{galaxy_id}_{filter_name}_phot.pdf', bbox_inches='tight')
        plt.show()


def plot_errors(err_gal, filters, ranges, cmap, all_filters, savefig, galaxy_id, output_dir):
    f444w_idx = filters.index('JWST_F444W')   # FIXED — was [11]
    filter_indices = range(len(filters)) if all_filters else [f444w_idx]
    for i in filter_indices:
        fig, ax = plt.subplots(figsize=(6, 8))
        data_slice = err_gal[i, ranges[0]:ranges[1], ranges[2]:ranges[3]]
        if np.any(np.isfinite(data_slice)):
            im = ax.imshow(data_slice, origin='lower', norm='log', cmap=cmap)
            filter_name = filters[i].split('_')[-1] if '_' in filters[i] else filters[i]
            cbar = plt.colorbar(mappable=im, label=f'Error in {filter_name} [μJy]', location='top', ax=ax)
            cbar.ax.tick_params(labelsize=16)
        else:
            ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes, fontsize=16)
        ax.set_xticks([]); ax.set_yticks([])
        if savefig:
            plt.savefig(f'{output_dir}/{galaxy_id}/ID_{galaxy_id}_{filter_name}_err.pdf', bbox_inches='tight')
        plt.show()


def plot_signal_to_noise(phot_gal, err_gal, filters, ranges, cmap, all_filters, savefig, galaxy_id, output_dir):
    f444w_idx = filters.index('JWST_F444W')   # FIXED — was [11]
    filter_indices = range(len(filters)) if all_filters else [f444w_idx]
    for i in filter_indices:
        fig, ax = plt.subplots(figsize=(6, 8))
        sn_slice = phot_gal[i, ranges[0]:ranges[1], ranges[2]:ranges[3]] / err_gal[i, ranges[0]:ranges[1], ranges[2]:ranges[3]]
        if np.any(np.isfinite(sn_slice)):
            im = ax.imshow(sn_slice, origin='lower', cmap=cmap)
            filter_name = filters[i].split('_')[-1] if '_' in filters[i] else filters[i]
            cbar = plt.colorbar(mappable=im, label=f'S/N in {filter_name}', location='top', ax=ax)
            cbar.ax.tick_params(labelsize=16)
        else:
            ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes, fontsize=16)
        ax.set_xticks([]); ax.set_yticks([])
        if savefig:
            plt.savefig(f'{output_dir}/{galaxy_id}/ID_{galaxy_id}_{filter_name}_sn.pdf', bbox_inches='tight')
        plt.show()


def plot_parameter_maps(posteriors, max_sn, coordinates, labels, phot_gal, grid_shape, ranges,
                         metric, cmap, savefig, galaxy_id, output_dir, plot_fraction, psf_fwhm,
                         size, sx, filters, f444w_idx, consistent_indices=None):
    n_theta = len(labels)
    theta_gal = np.full((n_theta, grid_shape[0], grid_shape[1]), np.nan)

    for k in range(len(posteriors)):
        if k < len(max_sn):
            pixel_idx = max_sn[k]
            if pixel_idx < len(coordinates):
                x, y = coordinates[pixel_idx]
                p = posteriors[k, :, :]

                # --- NEW: Extract the single, physically consistent sample ---
                if metric == 'consistent' and consistent_indices is not None:
                    idx = consistent_indices[k]
                    t = p[idx, :]
                # -------------------------------------------------------------
                elif metric == 'mean':
                    t = np.mean(p, axis=0)
                elif metric == 'median':
                    t = np.median(p, axis=0)
                elif metric == 'mode':
                    t = stats.mode(np.around(p, 1), axis=0, keepdims=False)[0]
                elif metric == 'std':
                    t = np.std(p, axis=0)
                theta_gal[:, x, y] = t

    total_pixels, fitted_pixels = len(coordinates), len(max_sn)
    ratio = fitted_pixels / total_pixels if total_pixels > 0 else 0
    print(f'Fitted pixels: {fitted_pixels}/{total_pixels} ({ratio:.2%})')

    nan_mask = np.isnan(theta_gal[0, :, :])
    phot_gal[:, nan_mask] = np.nan

    fig, ax = plt.subplots(figsize=(6, 8))
    phot_slice = phot_gal[f444w_idx, ranges[0]:ranges[1], ranges[2]:ranges[3]]
    if np.any(np.isfinite(phot_slice)):
        im = ax.imshow(phot_slice, origin='lower', norm='log', cmap=cmap)
        filter_name = filters[f444w_idx].split('_')[-1] if '_' in filters[f444w_idx] else filters[f444w_idx]
        cbar = plt.colorbar(mappable=im, label=f'Flux in {filter_name} [μJy]', location='top', ax=ax)
        cbar.ax.tick_params(labelsize=16)

    if psf_fwhm is not None:
        cx, cy = size // 4, size // 4
        circle = patches.Circle((cx, cy), radius=psf_fwhm / 2, edgecolor='black', facecolor='black', linewidth=2)
        ax.add_patch(circle)
        ax.text(cx, cy - psf_fwhm, 'PSF', ha='center', va='top', fontsize=14, color='black')

    if plot_fraction:
        ax.text(0.05, 0.95, f'Fitted: {ratio:.1%}', fontsize=16, transform=ax.transAxes,
                color='white', bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))

    ax.set_xticks([]); ax.set_yticks([])
    if savefig:
        plt.savefig(f'{output_dir}/{galaxy_id}/ID_{galaxy_id}_{filter_name}_reference.pdf', bbox_inches='tight')
    plt.show()

    for i in range(n_theta):
        fig, ax = plt.subplots(figsize=(6, 8))
        param_slice = theta_gal[i, ranges[0]:ranges[1], ranges[2]:ranges[3]]
        # reversed colormap for formation-time parameters (t_x, tau, t_i)
        cmap_use = cmap + '_r' if _is_formation_time(labels[i]) else cmap

        if np.any(np.isfinite(param_slice)):
            im = ax.imshow(param_slice, origin='lower', cmap=cmap_use)
            if i == 0 and 'log(M' in labels[i]:
                total_mass = np.log10(np.nansum(10 ** theta_gal[i, :, :]))
                ax.text(0.05, 0.05, f'log(M*,tot/M☉) = {total_mass:.2f}', fontsize=16,
                        transform=ax.transAxes, color='white',
                        bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
            cbar = plt.colorbar(mappable=im, label=labels[i], location='top', ax=ax)
            cbar.ax.tick_params(labelsize=16)
        else:
            ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes, fontsize=16)

        ax.set_xticks([]); ax.set_yticks([])
        if savefig:
            plt.savefig(f'{output_dir}/{galaxy_id}/ID_{galaxy_id}_param_{i}_{labels[i].replace("/", "_")}.pdf',
                        bbox_inches='tight')
        plt.show()


def plot_error_maps(posteriors, max_sn, coordinates, labels, grid_shape, ranges, cmap,
                     savefig, galaxy_id, output_dir, sx, filters, f444w_idx):
    n_theta = len(labels)
    theta_std_gal = np.full((n_theta, grid_shape[0], grid_shape[1]), np.nan)

    for k in range(len(posteriors)):
        if k < len(max_sn):
            pixel_idx = max_sn[k]
            if pixel_idx < len(coordinates):
                x, y = coordinates[pixel_idx]
                theta_std_gal[:, x, y] = np.std(posteriors[k, :, :], axis=0)

    total_pixels, fitted_pixels = len(coordinates), len(max_sn)
    ratio = fitted_pixels / total_pixels if total_pixels > 0 else 0
    print(f'Error maps - Fitted pixels: {fitted_pixels}/{total_pixels} ({ratio:.2%})')

    for i in range(n_theta):
        fig, ax = plt.subplots(figsize=(6, 8))
        error_slice = theta_std_gal[i, ranges[0]:ranges[1], ranges[2]:ranges[3]]
        if np.any(np.isfinite(error_slice)):
            im = ax.imshow(error_slice, origin='lower', cmap=cmap)
            valid_errors = error_slice[np.isfinite(error_slice)]
            if len(valid_errors) > 0:
                ax.text(0.05, 0.95, f'Med. σ = {np.median(valid_errors):.3f}', fontsize=16,
                        transform=ax.transAxes, color='white',
                        bbox=dict(boxstyle='round', facecolor='black', alpha=0.7))
            cbar = plt.colorbar(mappable=im, label=f'σ({labels[i]})', location='top', ax=ax)
            cbar.ax.tick_params(labelsize=16)
        else:
            ax.text(0.5, 0.5, 'No valid data', ha='center', va='center', transform=ax.transAxes, fontsize=16)

        ax.set_xticks([]); ax.set_yticks([])
        if savefig:
            plt.savefig(f'{output_dir}/{galaxy_id}/ID_{galaxy_id}_error_{i}_{labels[i].replace("/", "_")}.pdf',
                        bbox_inches='tight')
        plt.show()

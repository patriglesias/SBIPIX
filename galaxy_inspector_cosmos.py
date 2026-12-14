#!/usr/bin/env python
"""
Interactive galaxy inspector for the COSMOS-Web resolved sample.

Usage:
    python galaxy_inspector_cosmos.py --id 229333 [--data path/to/cosmos_sample.hdf5]

Or from a notebook:
    from galaxy_inspector_cosmos import run_inspector
    run_inspector(229333, data='path/to/cosmos_sample.hdf5')

The HDF5 file (format described in examples/cosmos_resolved_inference.ipynb)
defaults to ./cosmos_sample.hdf5 in the current working directory.
"""

import os, argparse
import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl

from matplotlib.widgets import Button, Slider
import h5py

# ── Paths ─────────────────────────────────────────────────────────────────────
# Default input file; override with --data or run_inspector(..., data=...)
HDF5_PATH = 'cosmos_sample.hdf5'

# 7 parameters stored in posterior_tau/posteriors
PARAM_LABELS = [
    r'log $M_*$', r'log $M_{\rm form}$', r'log SFR',
    r'$\tau$ [Gyr]', r'$t_i$ [Gyr]', r'$[M/H]$', r'$A_V$',
]
PARAM_KEYS = ['log_mass', 'log_mform', 'log_sfr', 'tau', 'ti', 'mh', 'av']

# Filter order in the HDF5 (from metadata/filters)
BAND_NAMES = ['F435W', 'F606W', 'F814W', 'F115W', 'F150W', 'F277W', 'F444W']
BAND_WAVES = [0.435, 0.606, 0.814, 1.15, 1.50, 2.77, 4.44]  # micron

# S/N bands: F277W (idx 5) and F444W (idx 6)
SN_BANDS = [5, 6]
# RGB: R=F444W (6), G=F150W (4), B=F814W (2)
RGB_BANDS = [6, 4, 2]
RGB_LABEL = 'RGB  (F444W | F150W | F814W)'


def _extract_param(post_arr, key):
    """Extract posterior samples for one parameter from a (N_samples, 7) array."""
    idx = {'log_mass': 0, 'log_mform': 1, 'log_sfr': 2,
           'tau': 3, 'ti': 4, 'mh': 5, 'av': 6}
    if key == 'log_ssfr':
        return post_arr[:, 2] - post_arr[:, 0]  # sample-level, median taken outside
    return post_arr[:, idx[key]]


def _asinh_norm(arr, lo=0.5, hi=99.5):
    pos = arr[arr > 0]
    a = np.nanpercentile(pos, lo) if len(pos) else 0.0
    b = np.nanpercentile(pos, hi) if len(pos) else 1.0
    soft = max((b - a) * 0.1, 1e-30)
    stretched = np.arcsinh((arr - a) / soft)
    s_lo = np.arcsinh(0.0)
    s_hi = np.arcsinh((b - a) / soft)
    return np.clip((stretched - s_lo) / max(s_hi - s_lo, 1e-30), 0, 1)


def load_galaxy(gal_id):
    """Load COSMOS-Web data and posteriors for a galaxy from the HDF5 file."""
    gid_str = str(gal_id)

    with h5py.File(HDF5_PATH, 'r') as hdf:
        if gid_str not in hdf['galaxies']:
            raise KeyError(f'Galaxy {gal_id} not found in {HDF5_PATH}')

        g = hdf[f'galaxies/{gid_str}']
        z = float(np.asarray(g.attrs['redshift']).ravel()[0])

        phot_all  = np.asarray(g['photometry'][:, :], dtype=np.float32)  # (N_pix, 7)
        err_all   = np.asarray(g['error'][:, :],      dtype=np.float32)
        coords    = np.asarray(g['coordinates'][:, :], dtype=np.int32)   # (N_pix, 2): row, col

        if 'posterior_tau' not in g:
            raise RuntimeError(f'No posteriors found for galaxy {gal_id}. Run inference first.')

        pt = g['posterior_tau']
        post      = np.asarray(pt['posteriors'][:],     dtype=np.float32)  # (N_fit, 500, 7)
        pixels_fitted = np.asarray(pt['pixels_fitted'][:], dtype=np.int64) # indices into all pixels
        ok_mask   = np.asarray(pt['pixels_ok'][:],      dtype=bool)

    N_fit = post.shape[0]

    fit_row = coords[pixels_fitted, 0]
    fit_col = coords[pixels_fitted, 1]

    # Per-pixel median parameter maps
    params = {
        'log_mass':  np.where(ok_mask, np.median(post[:, :, 0], axis=1), np.nan),
        'log_mform': np.where(ok_mask, np.median(post[:, :, 1], axis=1), np.nan),
        'log_sfr':   np.where(ok_mask, np.median(post[:, :, 2], axis=1), np.nan),
        'log_ssfr':  np.where(ok_mask,
                               np.median(post[:, :, 2] - post[:, :, 0], axis=1),
                               np.nan),
        'tau':       np.where(ok_mask, np.median(post[:, :, 3], axis=1), np.nan),
        'ti':        np.where(ok_mask, np.median(post[:, :, 4], axis=1), np.nan),
        'mh':        np.where(ok_mask, np.median(post[:, :, 5], axis=1), np.nan),
        'av':        np.where(ok_mask, np.median(post[:, :, 6], axis=1), np.nan),
    }

    # 2D map layout from pixel coordinates
    x_min, y_min = fit_row.min(), fit_col.min()
    rows = fit_row - x_min
    cols = fit_col - y_min
    H = rows.max() + 1
    W = cols.max() + 1
    map_shape = (H, W)

    def make_map(arr):
        m = np.full((H, W), np.nan)
        for i in range(N_fit):
            m[rows[i], cols[i]] = arr[i]
        return m

    phot_fit = phot_all[pixels_fitted, :]
    err_fit  = err_all[pixels_fitted, :]

    # S/N map
    with np.errstate(divide='ignore', invalid='ignore'):
        sn_per_pix = np.nanmean(phot_fit[:, SN_BANDS] / err_fit[:, SN_BANDS], axis=1)
    sn_per_pix = np.where(ok_mask, sn_per_pix, np.nan)
    sn_map = make_map(sn_per_pix)

    param_maps = {k: make_map(v) for k, v in params.items()}

    # RGB map
    rgb_map = np.zeros((H, W, 3), dtype=np.float32)
    for ch, band_idx in enumerate(RGB_BANDS):
        ch_map = make_map(phot_fit[:, band_idx])
        rgb_map[:, :, ch] = _asinh_norm(np.nan_to_num(ch_map, nan=0.0))

    return dict(
        gal_id=gal_id, z=z,
        post=post, pixels_fitted=pixels_fitted, ok_mask=ok_mask,
        phot_fit=phot_fit, err_fit=err_fit,
        fit_row=fit_row, fit_col=fit_col,
        rows=rows, cols=cols,
        map_shape=map_shape, x_min=x_min, y_min=y_min,
        params=params, param_maps=param_maps,
        sn_map=sn_map, rgb_map=rgb_map,
        N_fit=N_fit,
    )


class GalaxyInspectorCosmos:
    def __init__(self, gal_id):
        print(f'Loading galaxy {gal_id} ...')
        self.d = load_galaxy(gal_id)
        n_ok = int(self.d['ok_mask'].sum())
        print(f"  z={self.d['z']:.3f}  |  fitted pixels: {self.d['N_fit']:,}  |  ok: {n_ok:,}")

        self.mode      = 'log_mass'
        self.param_idx = 2          # default slider position (log_sfr)
        self.clicked   = []
        self.colors    = ['red', 'orange', 'cyan']
        self.rgb_sat   = 1.0

        self._build_figure()

    # ── Figure layout ─────────────────────────────────────────────────────────
    def _build_figure(self):
        self.fig = plt.figure(figsize=(17, 10))
        self.fig.patch.set_facecolor('#1a1a1a')

        self.ax_map  = self.fig.add_axes([0.04, 0.28, 0.44, 0.68])
        self.ax_cbar = self.fig.add_axes([0.49, 0.28, 0.012, 0.68])
        self.ax_sed  = self.fig.add_axes([0.04, 0.04, 0.44, 0.20])
        self.ax_post = self.fig.add_axes([0.54, 0.04, 0.44, 0.92])
        self.ax_post.axis('off')

        for ax in [self.ax_map, self.ax_sed, self.ax_post, self.ax_cbar]:
            ax.set_facecolor('#1a1a1a')

        self._add_buttons()
        self._draw_map()
        self._draw_info()

        self.fig.canvas.mpl_connect('button_press_event', self._on_click)
        self.fig.suptitle(
            f'Galaxy {self.d["gal_id"]}  |  z={self.d["z"]:.3f}  |  '
            f'{self.d["N_fit"]:,} fitted pixels',
            color='white', fontsize=12, x=0.5, y=0.995)
        plt.show()

    def _add_buttons(self):
        btn_style = dict(color='#333333', hovercolor='#555555')
        # x positions spaced evenly; no Clumps button
        btns = [
            ('log M*',   0.04,  'log_mass'),
            ('log SFR',  0.125, 'log_sfr'),
            ('log sSFR', 0.210, 'log_ssfr'),
            ('tau',      0.295, 'tau'),
            ('ti',       0.380, 'ti'),
            ('[M/H]',    0.465, 'mh'),
            ('Av',       0.550, 'av'),
            ('S/N',      0.635, 'sn'),
            ('RGB',      0.720, 'rgb'),
        ]
        self.buttons = []
        for label, x, mode in btns:
            ax = self.fig.add_axes([x, 0.955, 0.080, 0.030])
            b  = Button(ax, label, **btn_style)
            b.label.set_color('white')
            b.label.set_fontsize(9)
            b.on_clicked(lambda e, m=mode: self._set_mode(m))
            self.buttons.append(b)

        # Saturation slider (only visible in RGB mode)
        self.ax_sat = self.fig.add_axes([0.04, 0.925, 0.44, 0.020])
        self.slider_sat = Slider(self.ax_sat, 'Sat', 0.2, 4.0,
                                 valinit=1.0, color='#555555')
        self.slider_sat.label.set_color('white')
        self.slider_sat.valtext.set_color('white')
        self.slider_sat.on_changed(self._on_sat_slider)
        self.ax_sat.set_visible(False)
        self.ax_sat.set_facecolor('#1a1a1a')

    # ── Map drawing ───────────────────────────────────────────────────────────
    def _set_mode(self, mode):
        self.mode = mode
        self.ax_sat.set_visible(mode == 'rgb')
        self._draw_map()

    def _on_sat_slider(self, val):
        self.rgb_sat = float(val)
        self._draw_map()

    def _draw_map(self):
        self.ax_map.clear()
        self.ax_cbar.clear()
        d = self.d

        if self.mode == 'rgb':
            rgb_base = d['rgb_map'].copy()
            r, g, b = rgb_base[..., 0], rgb_base[..., 1], rgb_base[..., 2]
            v  = np.maximum(np.maximum(r, g), b)
            mn = np.minimum(np.minimum(r, g), b)
            s  = np.where(v > 0, (v - mn) / v, 0.0)
            s  = np.clip(s * self.rgb_sat, 0, 1)
            grey  = v * (1 - s)
            scale = np.where(v > 0, s / np.where(v - mn > 0, v - mn, 1), 0)
            rgb = np.stack([
                np.clip(grey + (r - mn) * scale * v, 0, 1),
                np.clip(grey + (g - mn) * scale * v, 0, 1),
                np.clip(grey + (b - mn) * scale * v, 0, 1),
            ], axis=-1).astype(np.float32)
            self.ax_map.imshow(rgb, origin='lower', aspect='equal', interpolation='nearest')
            for k, pidx in enumerate(self.clicked):
                self.ax_map.plot(d['cols'][pidx], d['rows'][pidx],
                                 '+', color=self.colors[k], ms=14, mew=2.5)
            self.ax_map.set_xticks([]); self.ax_map.set_yticks([])
            self.ax_map.set_title(RGB_LABEL, color='white', fontsize=10, pad=3)
            self.ax_cbar.set_visible(False)
            self.fig.canvas.draw_idle()
            return

        self.ax_cbar.set_visible(True)

        if self.mode == 'sn':
            data  = d['sn_map']
            cmap, vmin, vmax, label = 'magma', 0, 30, 'S/N'
        elif self.mode in d['param_maps']:
            data  = d['param_maps'][self.mode]
            label = PARAM_LABELS[PARAM_KEYS.index(self.mode)] if self.mode in PARAM_KEYS else self.mode
            cmap  = 'turbo_r' if self.mode in ('log_ssfr', 'tau', 'ti') else 'turbo'
            vmin  = np.nanpercentile(data, 5)
            vmax  = np.nanpercentile(data, 95)
        else:
            data  = d['param_maps']['log_ssfr']
            label = 'log sSFR'
            cmap  = 'turbo_r'
            vmin  = np.nanpercentile(data, 5)
            vmax  = np.nanpercentile(data, 95)

        im = self.ax_map.imshow(data, origin='lower', cmap=cmap,
                                vmin=vmin, vmax=vmax, aspect='equal')
        cb = plt.colorbar(im, cax=self.ax_cbar)
        cb.set_label(label, color='white', fontsize=9)
        cb.ax.yaxis.set_tick_params(color='white', labelcolor='white', labelsize=7)

        for k, pidx in enumerate(self.clicked):
            self.ax_map.plot(d['cols'][pidx], d['rows'][pidx],
                             '+', color=self.colors[k], ms=14, mew=2.5)

        self.ax_map.set_xticks([]); self.ax_map.set_yticks([])
        self.ax_map.set_title(label, color='white', fontsize=10, pad=3)
        self.fig.canvas.draw_idle()

    # ── Posterior panel ───────────────────────────────────────────────────────
    def _draw_info(self):
        self.ax_post.clear()
        self.ax_post.axis('off')
        self.ax_post.set_facecolor('#1a1a1a')

        if not self.clicked:
            self.ax_post.text(0.5, 0.5, 'Click a pixel on the map\nto see its posteriors',
                              transform=self.ax_post.transAxes,
                              ha='center', va='center', color='#aaaaaa', fontsize=12)
            self.fig.canvas.draw_idle()
            return

        d    = self.d
        post = d['post']

        # Layout: 4 rows x 2 cols for the 7 params + log_sSFR (derived)
        display_keys   = PARAM_KEYS + ['log_ssfr']
        display_labels = PARAM_LABELS + [r'log sSFR']
        n_col = 2
        iw, ih = 0.42, 0.19
        xpad, ypad = 0.06, 0.03

        for ip, (key, label) in enumerate(zip(display_keys, display_labels)):
            col    = ip % n_col
            row    = ip // n_col
            left   = col * (iw + xpad)
            bottom = 1.0 - (row + 1) * (ih + ypad) + 0.02
            ax = self.ax_post.inset_axes([left, bottom, iw, ih])
            ax.set_facecolor('#222222')
            ax.tick_params(labelsize=7, colors='white')
            ax.spines[:].set_color('#444444')

            for k, pidx in enumerate(self.clicked):
                p   = _extract_param(post[pidx], key)
                fin = np.isfinite(p)
                if not fin.any():
                    continue
                p   = p[fin]
                med = np.median(p)
                p16 = np.percentile(p, 16)
                p84 = np.percentile(p, 84)
                ax.hist(p, bins=25, color=self.colors[k], alpha=0.4,
                        density=True, histtype='stepfilled', linewidth=0,
                        label=f'pix {pidx}  {med:.2f}')
                ax.axvline(med, color=self.colors[k], lw=1.8)
                ax.axvspan(p16, p84, color=self.colors[k], alpha=0.15)
                if k == 0:
                    ax.set_title(label, color='white', fontsize=8, pad=2)

            ax.set_yticks([])
            ax.legend(fontsize=5.5, facecolor='#111111', labelcolor='white',
                      loc='upper right', framealpha=0.7, handlelength=1.2)

        self.fig.canvas.draw_idle()

    # ── SED panel ─────────────────────────────────────────────────────────────
    def _draw_sed(self):
        self.ax_sed.clear()
        self.ax_sed.set_facecolor('#1a1a1a')
        d = self.d
        waves = np.array(BAND_WAVES)

        for k, pidx in enumerate(self.clicked):
            flux  = d['phot_fit'][pidx, :]
            ferr  = d['err_fit'][pidx, :]
            valid = np.isfinite(flux) & np.isfinite(ferr) & (flux > 0)
            if not valid.any():
                continue
            self.ax_sed.errorbar(waves[valid], flux[valid], yerr=ferr[valid],
                                 fmt='o', ms=5, capsize=2,
                                 color=self.colors[k], alpha=0.9,
                                 label=f'pix {pidx}')

        self.ax_sed.set_xlabel('Wavelength [μm]', color='white', fontsize=9)
        self.ax_sed.set_ylabel('Flux [μJy]', color='white', fontsize=9)
        self.ax_sed.set_title('SED', color='white', fontsize=9)
        self.ax_sed.set_xscale('log')
        self.ax_sed.set_yscale('log')
        self.ax_sed.tick_params(colors='white', labelsize=7)
        self.ax_sed.spines[:].set_color('#444444')
        self.ax_sed.grid(alpha=0.2, color='white')
        if self.clicked:
            self.ax_sed.legend(fontsize=7, facecolor='#222222', labelcolor='white')
        self.fig.canvas.draw_idle()

    # ── Click handler ─────────────────────────────────────────────────────────
    def _on_click(self, event):
        if event.inaxes != self.ax_map:
            return
        c_click = int(round(event.xdata))
        r_click = int(round(event.ydata))
        d = self.d

        dists = (d['rows'] - r_click)**2 + (d['cols'] - c_click)**2
        pidx  = int(np.argmin(dists))
        if dists[pidx] > 4:
            return

        if len(self.clicked) >= 3:
            self.clicked = []

        self.clicked.append(pidx)
        ok = bool(d['ok_mask'][pidx])
        print(f'Pixel {pidx:5d}  (ok={ok})  '
              + '  '.join(f'{k}={d["params"][k][pidx]:.2f}' for k in PARAM_KEYS + ['log_ssfr']))

        self._draw_map()
        self._draw_info()
        self._draw_sed()


def run_inspector(gal_id, data=None):
    """Open the inspector for one galaxy; data is the HDF5 path (default: HDF5_PATH)."""
    global HDF5_PATH
    if data is not None:
        HDF5_PATH = data
    if not os.path.exists(HDF5_PATH):
        raise FileNotFoundError(f'{HDF5_PATH} not found: pass the HDF5 file with --data '
                                f'(or data=... from a notebook)')
    mpl.rcParams['font.family']      = 'serif'
    mpl.rcParams['mathtext.fontset'] = 'dejavuserif'
    return GalaxyInspectorCosmos(gal_id)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--id', type=int, required=True, help='Galaxy ID')
    parser.add_argument('--data', default=HDF5_PATH,
                        help='Path to the galaxy HDF5 file (default: ./cosmos_sample.hdf5)')
    args = parser.parse_args()
    run_inspector(args.id, data=args.data)

"""
galaxy_inference_crop
  1. try the whole galaxy as ONE batch, with a wall-clock timeout
  2. if that times out (or crashes), refit PIXEL BY PIXEL IN PARALLEL
  3. any pixel exceeding its own timeout is killed, filled with NaN, flagged

Usage (from a notebook):

    from sbipix.utils.resolved_inference import galaxy_inference_crop
    p = galaxy_inference_crop(sx, id=gid, data="cosmos_sample.hdf5", ...)

Needs numpy, h5py and torch. Theta labels are derived internally from
sx.parametric/sx.both_masses/sx.add_agn; no global `labels` is needed.

Three structural notes:

 * The HDF5 file is read and CLOSED before anything forks, then reopened to
   save. A forked child inherits h5py's dirty buffers and can corrupt the
   file when it exits, so the file is never open across a fork.

 * get_posteriors_resolved mutates phot_arr/sigma_arr in place
   (fluxes -> magnitudes). The original passed a fresh h5py slice each call
   so that was harmless; here the arrays are held across many calls, so
   every call gets np.copy().

 * os.fork() duplicates the parent's RNG state verbatim -- confirmed on this
   stack (numpy 1.26.4 / torch 2.13.0): every child forked before any
   sibling advances the generator draws the SAME "random" numbers. Left
   unfixed, parallel pixel workers sample correlated/duplicate posterior
   noise, which shows up as spurious pixel-to-pixel inconsistency in the
   parameter maps. Every child reseeds both RNGs from its own pid+time
   before calling fn().

Pixel-by-pixel workers each call torch.set_num_threads(1) right after fork:
n_workers independent single-threaded children beat multi-threaded ones
here (the flow forward pass is small, so thread synchronisation eats most
of the gain), and n_workers x torch's default threads would oversubscribe
the CPU. The batch attempt is one process, so it keeps the parent's
thread count -- don't call torch.set_num_threads(1) in the notebook.
"""

import os
import sys
import time
import signal
import pickle
import select
import tempfile

import numpy as np
import h5py
import torch

__all__ = ["galaxy_inference_crop", "get_theta_labels", "get_last_child_traceback"]


_last_child_traceback = [None]


def get_last_child_traceback():
    """Full traceback string from the most recent failing child, or None."""
    return _last_child_traceback[0]


# ----------------------------------------------------------------------------
# Fork primitives
# ----------------------------------------------------------------------------
def _spawn(fn, timeout, inherited_fds=(), child_log=None, n_threads=None):
    """
    Fork a child running fn() and return immediately with a slot record.

    The child signals completion by writing one byte to its own pipe, so the
    parent can select() on many slots at once. The result travels via a temp
    file, not the pipe: a pipe's 64 KB buffer would deadlock the child while
    the parent waits.

    n_threads : if set, the child calls torch.set_num_threads(n_threads)
                before fn(). The parent's setting is untouched.
    """
    tmp = tempfile.NamedTemporaryFile(prefix="sbipix_", suffix=".pkl",
                                      delete=False)
    tmp_path = tmp.name
    tmp.close()

    r_fd, w_fd = os.pipe()

    sys.stdout.flush()
    sys.stderr.flush()

    pid = os.fork()
    if pid == 0:
        # ------------------------- child -------------------------
        code = 1
        try:
            os.close(r_fd)
            # Do not hold the other workers' pipe ends open.
            for fd in inherited_fds:
                try:
                    os.close(fd)
                except OSError:
                    pass
            # Reseed: fork() copies the parent's RNG state verbatim (numpy
            # AND torch), so without this every worker forked before its
            # siblings advance the generator draws identical "random" samples.
            _seed = (os.getpid() ^ int(time.time() * 1e6)) & 0xFFFFFFFF
            np.random.seed(_seed)
            torch.manual_seed(_seed)
            if n_threads:
                torch.set_num_threads(n_threads)
            # Detach from the parent's streams before any library code writes.
            # In Jupyter sys.stderr is an ipykernel OutStream backed by a ZMQ
            # socket whose draining thread does not survive fork; a child
            # writing there can block forever. dup2 alone is not enough --
            # OutStream never touches fd 1 or 2 -- so rebind both levels.
            _t = os.open(child_log or os.devnull,
                         os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            os.dup2(_t, 1)
            os.dup2(_t, 2)
            if _t > 2:
                os.close(_t)
            sys.stdout = os.fdopen(os.dup(1), "w", buffering=1)
            sys.stderr = os.fdopen(os.dup(2), "w", buffering=1)

            res = fn()
            with open(tmp_path, "wb") as f:
                pickle.dump(res, f, protocol=pickle.HIGHEST_PROTOCOL)
                f.flush()
            code = 0
        except BaseException as exc:
            import traceback
            try:
                with open(tmp_path, "wb") as f:
                    pickle.dump(("__error__", repr(exc), traceback.format_exc()), f)
            except Exception:
                pass
            code = 2
        finally:
            try:
                os.write(w_fd, b"X")
            except OSError:
                pass
            try:
                os.close(w_fd)
            except OSError:
                pass
            # os._exit, not sys.exit: skips atexit handlers and any h5py flush
            os._exit(code)

    # ------------------------- parent -------------------------
    os.close(w_fd)
    return {"pid": pid, "r_fd": r_fd, "tmp": tmp_path,
            "deadline": time.time() + timeout, "t0": time.time()}


def _cleanup(rec):
    try:
        os.close(rec["r_fd"])
    except OSError:
        pass
    try:
        os.remove(rec["tmp"])
    except OSError:
        pass


def _collect(rec):
    """Reap a child already known to have finished. Returns (result, status)."""
    result, status = None, None
    try:
        _, wstat = os.waitpid(rec["pid"], 0)
        if os.WIFEXITED(wstat) and os.WEXITSTATUS(wstat) == 0:
            try:
                with open(rec["tmp"], "rb") as f:
                    result = pickle.load(f)
                status = "ok"
            except Exception as exc:
                status = f"error: unpickling failed {exc!r}"
        elif os.WIFEXITED(wstat) and os.WEXITSTATUS(wstat) == 2:
            try:
                with open(rec["tmp"], "rb") as f:
                    payload = pickle.load(f)
                msg = payload[1]
                _last_child_traceback[0] = payload[2] if len(payload) > 2 else None
            except Exception:
                msg = "unknown"
            status = f"error: {msg}"
        else:
            status = f"crashed ({wstat})"
    finally:
        _cleanup(rec)
    return result, status


def _kill(rec):
    """SIGKILL a child that blew its deadline, then reap it."""
    try:
        os.kill(rec["pid"], signal.SIGKILL)
        os.waitpid(rec["pid"], 0)
    except OSError:
        pass
    _cleanup(rec)


def _run_with_fork_timeout(fn, timeout, child_log=None, heartbeat=0, label=""):
    """Single forked call with a hard timeout. Used for the batch attempt."""
    rec = _spawn(fn, timeout, child_log=child_log)
    t0 = rec["t0"]
    while True:
        remaining = rec["deadline"] - time.time()
        if remaining <= 0:
            _kill(rec)
            return None, "timeout"
        wait = min(heartbeat, remaining) if heartbeat else remaining
        rlist, _, _ = select.select([rec["r_fd"]], [], [], wait)
        if rlist:
            return _collect(rec)
        if heartbeat:
            print(f"  ... {label}running {time.time()-t0:.0f}s of {timeout:.0f}s",
                  flush=True)


# ----------------------------------------------------------------------------
# Parallel pixel-by-pixel pool
# ----------------------------------------------------------------------------
def _run_pixels_parallel(sx, flux, err, gal_id, z, n_samples, device,
                         pixel_timeout=30.0, n_workers=None, child_log=None,
                         progress_every=100, log=print):
    """
    Fit every pixel in its own forked child, up to n_workers at a time.

    Each child carries its own deadline, so the hard-timeout guarantee is
    unchanged by running several at once: a pixel killed at 30s serially is
    killed at 30s in parallel. A stuck pixel costs one slot, not the run.

    Returns (p, ok_mask, times).
    """
    n_fit = flux.shape[0]
    if n_workers is None:
        n_workers = max(1, (os.cpu_count() or 4))
    n_workers = max(1, min(int(n_workers), n_fit))

    post = [None] * n_fit
    times = np.full(n_fit, np.nan)
    n_params = None
    n_done = 0
    failed = []

    log(f"Pixel-by-pixel: {n_fit} pixels, {n_workers} workers, "
        f"{pixel_timeout:g}s timeout each")
    t_start = time.time()

    def _pix_fn(i):
        # np.copy: get_posteriors_resolved mutates its inputs in place
        return lambda: sx.get_posteriors_resolved(
            np.copy(flux[i:i + 1]), gal_id, n_samples=n_samples, save=False,
            return_stats=False, sigma_arr=np.copy(err[i:i + 1]),
            input_z=z, device=device)

    slots = {}          # r_fd -> record (record carries 'idx')
    next_i = 0

    while next_i < n_fit or slots:
        # fill every free slot
        while len(slots) < n_workers and next_i < n_fit:
            rec = _spawn(_pix_fn(next_i), pixel_timeout,
                         inherited_fds=list(slots.keys()), child_log=child_log,
                         n_threads=1)
            rec["idx"] = next_i
            slots[rec["r_fd"]] = rec
            next_i += 1

        # wait until the first child finishes OR the nearest deadline expires
        now = time.time()
        wait = max(0.0, min(r["deadline"] for r in slots.values()) - now)
        rlist, _, _ = select.select(list(slots.keys()), [], [], wait)

        for fd in rlist:
            rec = slots.pop(fd)
            i = rec["idx"]
            pi, st = _collect(rec)
            if st == "ok" and pi is not None:
                # results arrive out of order -> index, never append
                post[i] = np.asarray(pi, dtype=np.float32)[0]
                times[i] = time.time() - rec["t0"]
                if n_params is None:
                    n_params = post[i].shape[-1]
            else:
                log(f"  pixel {i}: {st} -> skipped, flagged")
                failed.append(i)
                if st.startswith("error:"):
                    tb = get_last_child_traceback()
                    if tb and len(failed) <= 2:
                        log("-" * 70); log(tb); log("-" * 70)
            n_done += 1
            if progress_every and n_done % progress_every == 0:
                el = time.time() - t_start
                rate = n_done / el
                log(f"  {n_done}/{n_fit}  {rate:.1f} px/s  "
                    f"ETA {(n_fit-n_done)/rate:.0f}s  skipped {len(failed)}")

        # kill anything past its own deadline
        now = time.time()
        for fd, rec in list(slots.items()):
            if now > rec["deadline"]:
                slots.pop(fd)
                log(f"  pixel {rec['idx']}: timeout -> skipped, flagged")
                _kill(rec)
                failed.append(rec["idx"])
                n_done += 1

    if n_params is None:
        log("ERROR: all pixels failed.")
        return None, np.zeros(n_fit, dtype=bool), times

    nan_pix = np.full((n_samples, n_params), np.nan, dtype=np.float32)
    ok_mask = np.array([q is not None for q in post], dtype=bool)
    p = np.stack([q if q is not None else nan_pix for q in post]).astype(np.float32)

    el = time.time() - t_start
    t_ok = times[np.isfinite(times)]
    log(f"Pixel-by-pixel done in {el:.0f}s: {ok_mask.sum()}/{n_fit} ok, "
        f"{(~ok_mask).sum()} skipped and flagged")
    if t_ok.size:
        log(f"per-pixel: median {np.median(t_ok)*1000:.0f}ms  "
            f"p95 {np.percentile(t_ok,95)*1000:.0f}ms  max {t_ok.max():.1f}s  "
            f"(speedup {t_ok.sum()/el:.1f}x)")
        if t_ok.max() > 0.5 * pixel_timeout:
            log(f"NOTE: slowest surviving pixel used "
                f"{100*t_ok.max()/pixel_timeout:.0f}% of pixel_timeout -- "
                f"raise it or you may be skipping real results.")
    return p, ok_mask, times


def _consistent_sample_idx(p, params_to_use, ok_mask=None):
    """
    For each pixel find the posterior sample index jointly closest to the
    median over params_to_use. Returns (N_pix,) int array; -1 for failed pixels.
    """
    n_pix = p.shape[0]
    idx = np.full(n_pix, -1, dtype=np.int64)
    if ok_mask is None:
        ok_mask = np.isfinite(p[:, 0, 0])
    rows = np.where(ok_mask)[0]
    if rows.size == 0:
        return idx
    sub = p[rows][:, :, params_to_use]
    med = np.median(sub, axis=1, keepdims=True)
    std = np.std(sub, axis=1, keepdims=True)
    std = np.where(std > 0, std, 1.0)
    dist = np.sum(((sub - med) / std) ** 2, axis=2)
    dist = np.where(np.isfinite(dist), dist, np.inf)
    idx[rows] = np.argmin(dist, axis=1)
    return idx


def get_theta_labels(sx):
    """
    Posterior column labels for the model `sx` is configured for, in the
    order get_posteriors_resolved returns them.
    """
    # Theta labels depend on which SFH model `sx` is currently configured for.
    # Derived from sx.parametric/sx.both_masses (mirrors sbipix.py's own theta
    # layout) instead of trusting a notebook-global `labels` variable, which
    # silently mislabels posteriors whenever it's left set for the other model.
    # theta_labels always says 'Av' (not 'log(Av)'): galaxy_inference_crop's
    # av_is_log converts
    # the raw log10(Av) flow output back to physical Av before it's saved, so
    # by the time anything reads theta_labels the values are always linear.
    if sx.parametric:
        theta_labels = ['log($M_{*}/\\rm{M}_{\\odot}$)',
                         'log($M_{*}^{\\rm{formed}}/\\rm{M}_{\\odot}$)',
                         'log(SFR/($\\rm{M}_{\\odot}$/yr))',
                         '$\\tau$ [Gyr]', '$t_i$ [Gyr]',
                         '[M/H]', 'Av']
    else:
        theta_labels = ['log($M_{*}^{\\rm{formed}}/\\rm{M}_{\\odot}$)',
                         'log(SFR/($\\rm{M}_{\\odot}$/yr))',
                         '$t_{25\\%}$ [Gyr]', '$t_{50\\%}$ [Gyr]', '$t_{75\\%}$ [Gyr]',
                         '[M/H]', 'Av']
        if sx.both_masses:
            theta_labels = ['log($M_{*}/\\rm{M}_{\\odot}$)'] + theta_labels

    # AGN torus columns (log10(f_agn), log10(tau_agn)) are appended after
    # the base params, mirroring sbipix.py's own theta layout.
    if sx.add_agn:
        theta_labels = theta_labels + ['log($f_{\\rm{AGN}}$)', 'log($\\tau_{\\rm{AGN}}$)']
    return theta_labels


# ----------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------
def galaxy_inference_crop(sx, id, data="cosmos_sample.hdf5", device='cpu',
                          sn_limit=None, n_theta=7, n_samples=None,
                          compute_integrated_properties=False,
                          save_posteriors=False, crop=0,
                          group_name=None,
                          av_is_log=False,
                          joint_median_params=None,
                          batch_timeout=600.0, pixel_timeout=30.0,
                          n_workers=None, child_log=None, progress_every=100,
                          batch_heartbeat=15.0):
    """
    Infer galaxy properties using SBIPIX.

    Tries the whole galaxy as one batch. If that exceeds batch_timeout it
    refits pixel by pixel across n_workers parallel processes, and any pixel
    exceeding pixel_timeout is killed, filled with NaN and flagged.

    batch_timeout : FLAT wall-clock seconds for the batch attempt. Never scale
                    it by pixel count.
    pixel_timeout : wall-clock seconds allowed per pixel in the fallback.
    n_workers     : parallel processes for the fallback. None -> os.cpu_count().
    child_log     : path to append forked children's output to (their tqdm
                    bars cannot reach the notebook). None discards it.
    av_is_log     : True if sx.model_name was trained on log10(Av) rather than
                    linear Av (e.g. dust_prior='exp' models -- see the dust-prior
                    checklist in Cosmos_sample.ipynb). When True, the Av column
                    is converted (10**Av) right after the flow returns samples,
                    so the array returned here -- and everything saved to the
                    HDF5 under theta_labels' 'Av' -- is always physical, linear
                    Av, never log10(Av). Recorded as the 'av_converted_from_log'
                    attr for provenance (doesn't change what's stored). Also
                    picks the default group_name (see below), so an exp-dust
                    run never collides with a flat-dust run for the same galaxy.
    group_name    : HDF5 group to save/read under. None (default) picks
                    'posterior_tau'/'posteriors_dirichlet' (flat dust prior) or
                    'posterior_tau_exp'/'posteriors_dirichlet_exp' (av_is_log=True,
                    exp dust prior) based on sx.parametric and av_is_log -- so
                    flat- and exp-dust runs for the same galaxy both persist in
                    the same HDF5 file instead of one overwriting the other.
    Returns the posterior array p (NaN rows for skipped pixels), or None.
    Recover the success mask with:  ok = np.isfinite(p[:, 0, 0])
    """
    print(f'Galaxy ID: {id}')

    theta_labels = get_theta_labels(sx)

    av_idx = theta_labels.index('Av')

    if group_name is None:
        # '_exp' suffix keeps exp-dust-prior runs in their own group so they
        # never collide with / overwrite a flat-dust-prior run for the same
        # galaxy -- both can live side by side in the same HDF5 file.
        base_group = "posterior_tau" if sx.parametric else "posteriors_dirichlet"
        group_name = f"{base_group}_exp" if av_is_log else base_group

    # ---- read everything, then CLOSE the file (nothing forks while open) ----
    with h5py.File(data, "r") as hdf:
        print("Filters:", [f.decode('utf-8') for f in hdf["metadata"]["filters"]])
        print("Units:", hdf["metadata"].attrs["units"])
        print("Coordinates grid:", hdf["metadata"].attrs["coordinates grid"])

        image_size = int(hdf["metadata"].attrs["coordinates grid"][0])
        galaxy_id = str(id)
        galaxy = hdf[f"galaxies/{galaxy_id}"]

        redshift = galaxy.attrs.get("redshift", "N/A")
        print(f"Redshift: {redshift:.2f}" if isinstance(redshift, (int, float, np.floating)) else f"Redshift: {redshift}")
        z_in = float(np.asarray(redshift).ravel()[0])

        filters_sn = [5, 6]  # F277W, F444W
        print(f"Using filters for S/N calculation: {[hdf['metadata']['filters'][i].decode('utf-8') for i in filters_sn]}")

        phot_all = galaxy["photometry"][:, :]
        err_all = galaxy["error"][:, :]
        coords = galaxy["coordinates"][:, :]

        s_n = np.nanmean(phot_all[:, filters_sn] / err_all[:, filters_sn], axis=1)

        if crop and crop > 0:
            row, col = coords[:, 0], coords[:, 1]
            crop_mask = (
                (row >= crop) & (row < image_size - crop) &
                (col >= crop) & (col < image_size - crop)
            )
            print(f'Crop = {crop}px border -> {crop_mask.sum()} / {len(crop_mask)} pixels retained')
        else:
            crop_mask = np.ones(len(s_n), dtype=bool)

        if sn_limit is None:
            sn_limit = 5.0

        max_sn = np.where((s_n > sn_limit) & crop_mask)[0]

        if len(max_sn) == 0:
            print(f"ERROR: No pixels above S/N limit {sn_limit} (after crop = {crop}px)!")
            return None

        print(f'Minimum S/N = {np.nanmin(s_n[max_sn]):.2f}')
        print(f'Computing posteriors for {len(max_sn)} pixels (S/N > {sn_limit}, crop = {crop}px)')
        print(f'Total pixels in galaxy: {len(phot_all)}')

        if n_samples is None:
            n_samples = 500

        # sx.remove_filters (e.g. [0, 1] to drop F435W/F606W) must match
        # whatever the trained model (sx.model_name) was fit on -- the HDF5
        # file always carries every filter, so drop the same columns here
        # rather than assuming phot_all's column count matches the model.
        if sx.remove_filters is not None:
            keep_idx = [i for i in range(phot_all.shape[1]) if i not in sx.remove_filters]
            phot_fit = phot_all[max_sn, :][:, keep_idx]
            err_fit = err_all[max_sn, :][:, keep_idx]
        else:
            phot_fit = phot_all[max_sn, :]
            err_fit = err_all[max_sn, :]

    # ---- file is closed from here on -> safe to fork ----

    consistent_idx = None

    if not compute_integrated_properties:
        # ---------------- 1. batch attempt ----------------
        print("Computing resolved posteriors...")

        def _batch_fn():
            return sx.get_posteriors_resolved(
                np.copy(phot_fit), id, input_z=z_in, n_samples=n_samples,
                save=False, return_stats=False, sigma_arr=np.copy(err_fit),
                device=device)

        print(f"Batch inference ({len(max_sn)} pixels, timeout={batch_timeout:.0f}s) ...")
        t0 = time.time()
        p, status = _run_with_fork_timeout(_batch_fn, batch_timeout,
                                           child_log=child_log,
                                           heartbeat=batch_heartbeat,
                                           label="batch ")

        if status == "ok" and p is not None:
            p = np.asarray(p, dtype=np.float32)
            if p.shape[-1] != len(theta_labels):
                raise ValueError(
                    f"Posterior has {p.shape[-1]} params but sx.parametric="
                    f"{sx.parametric}/sx.both_masses={sx.both_masses} expects "
                    f"{len(theta_labels)} ({theta_labels}). sx.model_name "
                    f"('{sx.model_name}') likely does not match this SFH config.")
            dt = time.time() - t0
            print(f"Batch succeeded: {len(max_sn)} pixels in {dt:.1f}s "
                  f"({dt/len(max_sn)*1000:.0f} ms/pixel)")
            ok_mask = np.ones(len(max_sn), dtype=bool)
            times = np.full(len(max_sn), dt / len(max_sn))
        else:
            # ---------------- 2. parallel fallback ----------------
            if status.startswith("error:"):
                tb = get_last_child_traceback()
                print("-" * 70)
                print("Batch raised an exception (not a timeout):")
                print(tb if tb else "  <traceback unavailable>")
                print("-" * 70)
            print(f"Batch {status} after {time.time()-t0:.1f}s -> pixel by pixel")

            p, ok_mask, times = _run_pixels_parallel(
                sx, phot_fit, err_fit, id, z_in, n_samples, device,
                pixel_timeout=pixel_timeout, n_workers=n_workers,
                child_log=child_log, progress_every=progress_every)
            if p is None:
                return None

        if av_is_log:
            p[..., av_idx] = 10 ** p[..., av_idx]

        if joint_median_params is not None:
            print("Calculating consistent sample indices...")
            consistent_idx = _consistent_sample_idx(p, joint_median_params, ok_mask)

        if save_posteriors:
            print(f"Saving posteriors to HDF5 under '{group_name}'...")
            with h5py.File(data, "a") as hdf:
                grp = hdf[f"galaxies/{galaxy_id}"]
                if group_name in grp:
                    del grp[group_name]
                posteriors = grp.create_group(group_name)

                posterior_dataset = posteriors.create_dataset("posteriors", data=p)
                posteriors.create_dataset("pixels_fitted", data=max_sn)
                posteriors.create_dataset("pixels_ok", data=ok_mask)
                posteriors.create_dataset("pixels_failed", data=max_sn[~ok_mask])
                posteriors.create_dataset("pixel_times", data=times)

                if consistent_idx is not None:
                    posteriors.create_dataset("consistent_indices", data=consistent_idx)
                    posterior_dataset.attrs["joint_median_params"] = joint_median_params

                posterior_dataset.attrs["min_SNR"] = sn_limit
                posterior_dataset.attrs["n_samples"] = n_samples
                posterior_dataset.attrs["theta"] = [label.encode('utf-8') for label in theta_labels]
                posterior_dataset.attrs["av_converted_from_log"] = bool(av_is_log)
                posterior_dataset.attrs["inference_method"] = "sbipix_resolved"
                posterior_dataset.attrs["crop"] = crop
                posterior_dataset.attrs["batch_status"] = str(status)
                posterior_dataset.attrs["batch_timeout"] = float(batch_timeout)
                posterior_dataset.attrs["pixel_timeout"] = float(pixel_timeout)
                posterior_dataset.attrs["n_failed"] = int((~ok_mask).sum())

            print(f"Saved posteriors for {len(max_sn)} pixels "
                  f"({int((~ok_mask).sum())} flagged as failed)")

    else:
        # ---------------- integrated ----------------
        print("Computing integrated properties...")

        # A pixel with an anomalous error in even one band poisons the
        # quadrature sum (sqrt(sum(err**2))) for the whole integrated
        # spectrum, unlike the resolved fit above where a bad pixel just
        # times out in its own forked worker and gets skipped. There is no
        # such isolation once pixels are summed into one observation, so
        # outliers have to be dropped before the sum, not after.
        med_err = np.median(err_fit, axis=0)
        bad_pixel = ~np.isfinite(err_fit).all(axis=1) | np.any(
            err_fit > 100 * med_err[np.newaxis, :], axis=1)
        n_bad = int(bad_pixel.sum())
        if n_bad:
            bad_band = np.argmax(err_fit[bad_pixel] / med_err[np.newaxis, :], axis=1)
            print(f"Dropping {n_bad} pixel(s) with anomalous per-band error "
                  f"before integrating: pixel(s) {max_sn[bad_pixel].tolist()}, "
                  f"worst band index {bad_band.tolist()}")
        phot_use = phot_fit[~bad_pixel]
        err_use = err_fit[~bad_pixel]

        phot_int = np.sum(phot_use, axis=0)
        err_int = np.sqrt(np.sum(err_use ** 2, axis=0))

        print(f'Integrated photometry: {phot_int}')
        print(f'Integrated errors: {err_int}')
        print(f'Number of pixels: {len(max_sn) - n_bad} (dropped {n_bad} bad)')

        phot_int = np.expand_dims(phot_int, axis=0)
        err_int = np.expand_dims(err_int, axis=0)

        def _int_fn():
            return sx.get_posteriors_resolved(
                np.copy(phot_int), id, n_samples=n_samples, save=False,
                return_stats=False, sigma_arr=np.copy(err_int),
                input_z=z_in, device=device)

        p, status = _run_with_fork_timeout(_int_fn, max(batch_timeout, 60.0),
                                           child_log=child_log,
                                           heartbeat=batch_heartbeat,
                                           label="integrated ")
        if status != "ok" or p is None:
            print(f"ERROR: integrated inference {status}")
            if status.startswith("error:"):
                tb = get_last_child_traceback()
                if tb:
                    print(tb)
            return None
        p = np.asarray(p, dtype=np.float32)
        if p.shape[-1] != len(theta_labels):
            raise ValueError(
                f"Posterior has {p.shape[-1]} params but sx.parametric="
                f"{sx.parametric}/sx.both_masses={sx.both_masses} expects "
                f"{len(theta_labels)} ({theta_labels}). sx.model_name "
                f"('{sx.model_name}') likely does not match this SFH config.")

        if av_is_log:
            p[..., av_idx] = 10 ** p[..., av_idx]

        print(f'Integrated stellar mass: {np.mean(p[0,:,0]):.2f} ± {np.std(p[0,:,0]):.2f} log(M_sun)')

        if save_posteriors:
            with h5py.File(data, "a") as hdf:
                grp = hdf[f"galaxies/{galaxy_id}"]
                if group_name not in grp:
                    grp.create_group(group_name)
                posteriors = grp[group_name]
                # Namespaced with an "integrated_" prefix: this group also holds
                # the resolved run's own pixels_ok/pixels_failed siblings, so
                # reusing those names here would collide with them.
                for _name in ("posterior_integrated", "integrated_pixels_used",
                              "integrated_pixels_dropped"):
                    if _name in posteriors:
                        del posteriors[_name]

                posterior_dataset = posteriors.create_dataset("posterior_integrated", data=p)
                posteriors.create_dataset("integrated_pixels_used", data=max_sn[~bad_pixel])
                posteriors.create_dataset("integrated_pixels_dropped", data=max_sn[bad_pixel])
                posterior_dataset.attrs["method"] = "integrated"
                posterior_dataset.attrs["pixels_fitted"] = max_sn
                posterior_dataset.attrs["n_dropped"] = n_bad
                posterior_dataset.attrs["min_SNR"] = sn_limit
                posterior_dataset.attrs["crop"] = crop
                posterior_dataset.attrs["theta"] = [label.encode('utf-8') for label in theta_labels]
                posterior_dataset.attrs["av_converted_from_log"] = bool(av_is_log)

            print("Saved integrated posteriors")

    return p

"""Fit many bundles.

    python -m campari.decam.fit_batch --bundles <dir> --windows <table> [<table> ...] --out-dir <dir>
        [--fit-position none|band|joint] [--fake-truth <shards>/fakes] [--names-file f] [--bands griz]
        [--config yaml] [--workers N] [--overwrite] [--reject] [--error-model]
        [--validate-position-error SIGMA_PX] [--validate-position-shift EAST NORTH]
        [--dcr none|colour|fit] [--dcr-colours table] [--validate-dcr PX]

Windows of real targets come from campari.decam.windows, those of injected fakes from the fake plan. A name may be in
one table only.

One fit per (target, band), written to the output directory as

    <name>_<band>.parquet    per-epoch table (campari.decam.runner)
    <name>_<band>_cov.npz    covariance of the supernova fluxes
    <name>_<band>.json       marker, written last: status, window, config digest, staging recipe, code version, time

`seconds` in the marker is all time a worker spent on the target from opening the bundle to writing the markers, divided
by the bands fitted together, and `started` is when it opened the bundle. stage_seconds splits the time up.
worker_peak_gb is the largest memory the worker has used so far, for this target or an earlier one. The command prints a
line with the time when the process starts, when its imports are done and when its workers are ready.

With --fit-position the marker also has the position (pos_ra, pos_dec, the one used), its offset from the input, the
covariance of the fit in arcsec^2, and pos_status: "converged", or the reason why the input position was kept.

With --reject, bad pixels and epochs are rejected from the residuals of the fit, see campari.decam.reject. The tables
then have a column USED, and markers have reject_status, the numbers rejected and the iterations.

--validate-position-error moves the input position of every target by a random amount, to test what a wrong position
does to the fluxes. It is for validation on stars and fakes only. The error is recorded in every marker and in
fit_config.json. --validate-position-shift adds the same known offset to every target instead, or as well.

With --dcr the source is displaced along the direction to the zenith, see campari.decam.dcr. The markers then have
dcr_px, the amplitude in pixels per tan(z), dcr_px_err if it was fitted, dcr_mode, and dcr_gi, the g-i from the table
given with --dcr-colours. --validate-dcr adds a known displacement, for stars and fakes only.

Status is "done", "failed" (with the exception) or "skipped" (too few epochs). A rerun redoes a fit unless its
marker says "done" for the same window and staging recipe. fit_config.json holds the config of the directory, and a
run with another config is refused: use a new directory.

A fake can lack its flux in an exposure although the plan says it is lit (truth status no_donor or no_zeropoint). Such
an epoch is neither lit nor dark, so with --fake-truth it is left out of the fit, and counted as n_not_injected.

Targets of kind "star" (from the windows table) are fitted without a static grid. Everything else uses the
configured grid, and needs epochs outside its window to anchor it.

From a SLURM driver, call fit_batch(..., names=<slice>, write_summary=False) in each task, and
summarise(out_dir) once at the end.
"""

import os

# One BLAS thread per worker process. Must be set before numpy is first imported; does not override the user.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import datetime  # noqa: E402
import socket  # noqa: E402


def _log(message):
    print(f"{datetime.datetime.now().isoformat(timespec='seconds')} {message}", flush=True)


if __name__ == "__main__":
    # Before the imports below, which take seconds, or for ever if the file system or something they call hangs.
    _log(f"fit_batch: process {os.getpid()} started on {socket.gethostname()}, importing")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import pathlib  # noqa: E402
import resource  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from campari.decam.bundle import StampSet, read_stampset  # noqa: E402
from campari.decam.dcr import MODES as DCR_MODES  # noqa: E402
from campari.decam.dcr import DCRSettings  # noqa: E402
from campari.decam.runner import (StageTimer, campari_config, drop_reasons, fit_bands, preload,  # noqa: E402
                                  save_covariance, save_table, stamp_drop_reasons)
from campari.decam.windows import in_intervals, parse_intervals, read_windows  # noqa: E402

CONFIG_FILE = "fit_config.json"
SUMMARY_FILE = "summary.csv"
POSITION_MODES = ("none", "band", "joint")
BACKENDS = ("cpu", "cupy", "auto")

# Truth statuses of campari.decam.inject for epochs in which nothing was injected although the fake may be lit.
NOT_INJECTED = ("no_donor", "no_zeropoint", "off_ccd")


def _write_atomic(path, write):
    """Call write(temporary path) and move the result to path."""
    tmp = path.with_name(f".{os.getpid()}.{path.name}")  # keeps the suffix, which np.savez insists on
    try:
        write(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path, content):
    _write_atomic(path, lambda tmp: tmp.write_text(json.dumps(content, indent=1) + "\n"))


def _read_json(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return None


class FakeTruth:
    """Epochs of injected fakes that must not be fitted, from the truth tables that staging writes.

    path : directory of faketruth_<expnum>.parquet files, or one parquet file with their rows (columns name, expnum,
        ccdnum and status), which is much faster to read for many exposures

    Attributes
    ----------
    not_injected : dict name -> set of (expnum, ccdnum)
    expnums : set of exposures with a truth table
    """

    def __init__(self, path):
        path = pathlib.Path(path)
        columns = ["name", "expnum", "ccdnum", "status"]
        if path.is_dir():
            files = sorted(path.glob("faketruth_*.parquet"))
            if not files:
                raise FileNotFoundError(f"No faketruth_*.parquet in {path}")
            # From the file names, because an exposure without any fake has an empty table.
            self.expnums = {int(f.stem.rsplit("_", 1)[1]) for f in files}
        else:
            files = [path]
            self.expnums = set(pd.read_parquet(path, columns=["expnum"])["expnum"].astype(int))
        self.not_injected = {}
        for file in files:
            rows = pd.read_parquet(file, columns=columns)
            rows = rows[rows["status"].isin(NOT_INJECTED)]
            for name, expnum, ccdnum in zip(rows["name"], rows["expnum"], rows["ccdnum"]):
                self.not_injected.setdefault(str(name), set()).add((int(expnum), int(ccdnum)))

    def usable(self, name, epochs):
        """Boolean mask of the epochs of one fake whose injection state is what the plan says."""
        unknown = set(epochs["expnum"].tolist()) - self.expnums
        if unknown:
            raise ValueError(f"no fake truth for {len(unknown)} exposures, e.g. {min(unknown)}")
        bad = self.not_injected.get(name, set())
        return np.array([(int(e), int(c)) not in bad for e, c in zip(epochs["expnum"], epochs["ccdnum"])], dtype=bool)


def effective_config(config=None, overrides=None, fit_position="none", validation=None):
    """(settings that affect the fit, their digest). Plotting and file-system settings are left out."""
    with campari_config(config, overrides) as cfg:
        settings = dict(cfg.value("photometry.campari"))
    settings.pop("backend", None)
    settings |= {"fit_position": fit_position, **(validation or {})}
    text = json.dumps(settings, sort_keys=True)
    return settings, hashlib.sha256(text.encode()).hexdigest()[:16]


def code_version():
    """Git commit of the campari checkout, with "-dirty" if tracked files were modified."""
    repo = pathlib.Path(__file__).resolve().parent
    try:
        return subprocess.run(["git", "--no-optional-locks", "describe", "--always", "--dirty", "--abbrev=12",
                               "--exclude=*"], cwd=repo, capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        import campari
        return getattr(campari, "__version__", "unknown")


def _claim_directory(out_dir, settings, digest):
    """Record the config of out_dir, or check that it is the one already recorded. Safe with concurrent tasks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / CONFIG_FILE
    tmp = out_dir / f".{os.getpid()}.{os.uname().nodename}.{CONFIG_FILE}"
    tmp.write_text(json.dumps({"config_digest": digest, "photometry.campari": settings}, indent=1) + "\n")
    try:
        os.link(tmp, path)  # fails if path exists, so only one task can create it
    except FileExistsError:
        found = json.loads(path.read_text())["config_digest"]
        if found != digest:
            raise ValueError(f"{out_dir} holds fits with config {found}, and this run has config {digest}. "
                             "Use another output directory.") from None
    finally:
        tmp.unlink()


# An input position this far from the bundle's own is refused: the stamps (65 x 65 px) were cut around the latter,
# leaving 16 px of margin around a 33 x 33 px cutout. 6.5 px (1.71 arcsec) covers genuine >1 arcsec DES trigger
# coordinate offsets (e.g. 1323831 at 5.02 px, 1818019 at 5.97 px) with 9.5 px of stamp margin to spare.
MAX_INPUT_SHIFT_PX = 6.5


def read_positions(table):
    """Input positions that replace those of the bundles: ({name: (ra, dec, source)}, digest of the table).

    table : csv or parquet path, or DataFrame, with columns name, ra, dec (degrees) and optionally source
    """
    if isinstance(table, pd.DataFrame):
        frame = table
    elif str(table).endswith(".parquet"):
        frame = pd.read_parquet(table)
    else:
        frame = pd.read_csv(table, dtype={"name": str})
    missing = {"name", "ra", "dec"} - set(frame.columns)
    if missing:
        raise ValueError(f"The positions table lacks the columns {sorted(missing)}")
    names = frame["name"].astype(str)
    if names.duplicated().any():
        raise ValueError("The positions table has repeated names")
    ra, dec = frame["ra"].to_numpy(float), frame["dec"].to_numpy(float)
    if not (np.isfinite(ra).all() and np.isfinite(dec).all()):
        raise ValueError("The positions table has positions that are not finite")
    source = frame["source"].astype(str) if "source" in frame else ["table"] * len(frame)
    rows = sorted(zip(names, ra.tolist(), dec.tolist(), source))
    digest = hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]
    return {name: (a, d, origin) for name, a, d, origin in rows}, digest


def validation_offset(name, sigma_px, seed):
    """(east, north) error in pixels given to a target's input position: Gaussian per axis, fixed by name and seed."""
    digest = hashlib.sha256(f"position:{seed}:{name}".encode()).digest()
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    return tuple(float(v) for v in rng.normal(0.0, sigma_px, 2))


def _uses_truth(window, job):
    return window["kind"] == "fake" and job["truth"] is not None


def _plan_fit(stampset, name, band, window, job):
    """(marker, epochs of the band as a StampSet) for one fit. A marker with status "skipped" needs no fit."""
    marker = {"name": name, "band": band, "status": "failed", "kind": window["kind"], "source": window["source"],
              "mjd_start": window["mjd_start"], "mjd_end": window["mjd_end"], "intervals": window["intervals"],
              "fake_truth": _uses_truth(window, job), "recipe": str(stampset.attrs.get("recipe", "")),
              "config_digest": job["digest"], "position_bands": job["position_bands"],
              "code_version": job["code_version"], "n_epochs": 0, "n_window": 0, "n_anchor": 0, "n_dropped": 0,
              "n_not_injected": 0, "n_flagged": 0, "chi2_dof": None, "message": ""}
    is_star = window["kind"] == "star"
    stampset = stampset.select(stampset.epochs["band"] == band.encode())
    if marker["fake_truth"]:
        injected = job["truth"].usable(name, stampset.epochs)
        marker["n_not_injected"] = int(np.sum(~injected))
        stampset = stampset.select(injected)
    epochs = stampset.epochs
    intervals = parse_intervals(window["intervals"])
    usable = stamp_drop_reasons(stampset, intervals=intervals, decam_opt=job.get("decam_opt"),
                                cutoff=job.get("cutoff", 13.0), is_star=is_star) == ""
    mjd = epochs["mjd"][usable]
    n_window = int(np.sum(in_intervals(mjd, intervals)))
    marker |= {"n_epochs": len(mjd), "n_window": n_window, "n_anchor": len(mjd) - n_window,
               "n_dropped": int(np.sum(~usable))}

    too_few = None
    if len(mjd) < (job["min_star_epochs"] if is_star else job["min_epochs"]):
        too_few = f"{len(mjd)} usable epochs"
    elif n_window == 0:
        too_few = "no usable epochs in the window"
    elif not is_star and len(mjd) - n_window < job["min_anchor_epochs"]:
        too_few = f"{len(mjd) - n_window} usable epochs outside the window"
    if too_few:
        marker |= {"status": "skipped", "message": too_few}
    return marker, stampset


def _outputs(out_dir, name, band):
    """Paths of the table, the covariance and the marker of one fit."""
    return tuple(out_dir / f"{name}_{band}{suffix}" for suffix in (".parquet", "_cov.npz", ".json"))


def _position_summary(fit):
    """Marker entries that describe the position used and how it was fitted."""
    position = fit.position
    ra, dec = float(fit.model.diaobj.ra), float(fit.model.diaobj.dec)
    summary = {"pos_ra": ra, "pos_dec": dec, "pos_status": "input"}
    if position is None:
        return summary
    summary |= {"pos_status": position.status, "pos_east_arcsec": position.offset[0],
                "pos_north_arcsec": position.offset[1], "pos_total_snr": position.total_snr,
                "pos_n_epochs": position.n_epochs, "pos_iterations": position.iterations,
                "pos_evaluations": position.evaluations, "pos_chi2_drop": position.chi2_drop}
    if position.cov is not None:
        # The covariance and offset of the attempt are kept even if it was rejected (pos_status is not "converged").
        summary |= {"pos_fitted_east_arcsec": position.fitted_offset[0],
                    "pos_fitted_north_arcsec": position.fitted_offset[1],
                    "pos_var_east": float(position.cov[0, 0]), "pos_var_north": float(position.cov[1, 1]),
                    "pos_cov_east_north": float(position.cov[0, 1])}
    return summary


def read_colours(path):
    """(dict name -> g-i, digest) from a table with columns name and gi (csv or parquet), rows without gi left out."""
    path = pathlib.Path(path)
    table = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"name": str})
    table = table[np.isfinite(table["gi"].astype(float))]
    if table["name"].duplicated().any():
        raise ValueError(f"{path}: a name appears more than once")
    colours = dict(zip(table["name"].astype(str), table["gi"].astype(float)))
    return colours, hashlib.sha256(json.dumps(sorted(colours.items())).encode()).hexdigest()[:16]


def _dcr_settings(name, job):
    """DCRSettings of one target, or None if refraction is off."""
    if job["dcr"] == "none" and not job["dcr_validation_px"]:
        return None
    gi = job["dcr_colours"].get(name)
    if job["dcr"] == "colour" and gi is None:
        raise ValueError(f"no g-i for {name} in the table of colours")
    return DCRSettings(mode=job["dcr"], gi=gi, validation_px=job["dcr_validation_px"])


def _dcr_summary(settings, band, position, k, pixel_scale):
    """Marker entries that describe the refraction used in the k-th fitted band."""
    if settings is None:
        return {}
    summary = {"dcr_mode": settings.mode, "dcr_gi": settings.gi, "dcr_px": settings.amplitude(band)}
    if settings.validation_px:
        summary["validation_dcr_px"] = settings.validation(band)
    if position is not None and position.amplitudes:
        summary["dcr_px"] = position.amplitudes[k] / pixel_scale
        if position.moved:
            summary["dcr_px_err"] = float(np.sqrt(position.cov_full[2 + k, 2 + k])) / pixel_scale
    return summary


def _rejection_summary(rejection, table):
    """Marker entries that say what was rejected."""
    if rejection is None:
        return {}
    gone, free = ~table["USED"], table["IN_WINDOW"]
    return {"reject_status": rejection.status, "n_rejected_window": int(np.sum(gone & free)),
            "n_rejected_anchor": int(np.sum(gone & ~free)), "n_bad_pixels": int(table["N_BAD"].sum()),
            "n_epochs_bad_pixels": int(np.sum(table["N_BAD"] > 0)), "reject_robust_fits": rejection.iterations[0],
            "reject_plain_fits": rejection.iterations[1]}


def peak_memory_gb():
    """Largest resident memory of this process so far."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


def _fit_group(stampset, name, bands, window, out_dir, job, read_seconds=0.0):
    """Fit bands that share a position (or a single band) and write their files. Returns their markers.

    read_seconds : time spent on this group before the call, i.e. its share of reading the bundle
    """
    start = time.perf_counter() - read_seconds
    started = datetime.datetime.now().astimezone() - datetime.timedelta(seconds=read_seconds)
    timer = StageTimer(read=read_seconds)
    markers, parts = {}, []
    ra, dec, validation = float(stampset.attrs["ra"]), float(stampset.attrs["dec"]), {}
    scale = job["pixel_scale"] / 3600
    given = job["positions"].get(name)
    if given is not None:
        # The input position of the table, in place of the one the stamps were cut around.
        east = ((given[0] - ra + 180.0) % 360.0 - 180.0) * np.cos(np.radians(dec)) / scale
        north = (given[1] - dec) / scale
        if np.hypot(east, north) > MAX_INPUT_SHIFT_PX:
            raise ValueError(f"the input position is {np.hypot(east, north):.1f} px from the bundle's, more than "
                             f"{MAX_INPUT_SHIFT_PX} px")
        ra, dec = given[0], given[1]
        validation = {"input_source": given[2], "input_east_arcsec": east * job["pixel_scale"],
                      "input_north_arcsec": north * job["pixel_scale"]}
    if job["position_error_px"] or any(job["position_shift_px"]):
        east, north = validation_offset(name, job["position_error_px"], job["position_error_seed"])
        east, north = east + job["position_shift_px"][0], north + job["position_shift_px"][1]
        ra, dec = ra + east * scale / np.cos(np.radians(dec)), dec + north * scale
        validation |= {"validation_error_east_px": east, "validation_error_north_px": north}
    for band in bands:
        # Remove the old marker first, so that a crash cannot leave it describing new files.
        _outputs(out_dir, name, band)[2].unlink(missing_ok=True)
        markers[band], part = _plan_fit(stampset, name, band, window, job)
        if markers[band]["status"] != "skipped":
            parts.append(part)
    ready = [band for band in bands if markers[band]["status"] != "skipped"]
    dcr = _dcr_settings(name, job) if ready else None
    fits = {}
    if ready:
        overrides = dict(job["overrides"])
        is_star = window["kind"] == "star"
        if is_star:
            overrides["photometry.campari.grid_options.type"] = "none"
        sem = _worker_gpu_sem
        if sem is not None:
            sem.acquire()
        try:
            fits = fit_bands(StampSet.concatenate(parts, attrs=stampset.attrs), ready, ra=ra, dec=dec,
                             intervals=parse_intervals(window["intervals"]), config=job["config"], overrides=overrides,
                             object_type="star" if is_star else "SN", fit_position=job["fit_position"] != "none",
                             timer=timer, dcr=dcr)
        finally:
            if job.get("backend", "cpu") != "cpu":
                import gc
                import sys
                gc.collect()
                cp = sys.modules.get("cupy")
                if cp is not None:
                    try:
                        cp.get_default_memory_pool().free_all_blocks()
                        cp.get_default_pinned_memory_pool().free_all_blocks()
                    except Exception:
                        pass
            if sem is not None:
                sem.release()
    # Bands in the order of the parameters of the joint fit, which leaves out those that failed.
    fitted = [band for band in ready if not isinstance(fits[band], Exception)]

    done = []
    for band in bands:
        marker = markers[band]
        fit = fits.get(band)
        if isinstance(fit, Exception):
            done.append(_failure(name, band, window, job, f"{type(fit).__name__}: {fit}",
                                 "".join(traceback.format_exception(fit))))
            continue
        table_path, cov_path, _ = _outputs(out_dir, name, band)
        if fit is None:
            table_path.unlink(missing_ok=True)
            cov_path.unlink(missing_ok=True)
        else:
            with timer("write"):
                _write_atomic(table_path, lambda tmp: save_table(fit.table, tmp))
                if fit.flux_cov is not None:
                    _write_atomic(cov_path, lambda tmp: save_covariance(fit.table, fit.flux_cov, tmp,
                                                                        fit.flux_cov_position, fit.flux_cov_total))
            # Fitted parameters: the well-determined scene directions, and a sky and a flux per image.
            diagnostics = fit.model.solver_diagnostics or {}
            n_scene = diagnostics.get("rank", len(fit.model.ra_grid))
            rejection = _rejection_summary(fit.rejection, fit.table)
            used = fit.table[fit.table["USED"]] if rejection else fit.table
            dof = int(used["NPIX"].sum()) - n_scene - len(used) - int(used["IN_WINDOW"].sum())
            marker |= {"status": "done", "n_flagged": int(np.sum(fit.table["FLUX_FLAG"] > 0)),
                       "chi2_dof": float(used["CHI2"].sum() / dof) if dof > 0 else None,
                       **_position_summary(fit), **validation, **rejection,
                       **_dcr_summary(dcr, band, fit.position, fitted.index(band), job["pixel_scale"])}
        done.append(marker)

    # Markers last, when the time is known. Bands fitted together share it equally.
    total = time.perf_counter() - start
    timer["other"] = max(total - sum(timer.values()), 0.0)
    share = max(len(ready), 1)
    for marker in done:
        if "traceback" in marker:
            continue  # already written
        marker["started"] = started.isoformat(timespec="seconds")
        marker["seconds"] = round(total / share, 3)
        marker["stage_seconds"] = {stage: round(value / share, 3) for stage, value in timer.items()}
        marker["worker_peak_gb"] = round(peak_memory_gb(), 2)
        marker["backend"] = job["backend"]
        _write_json(_outputs(out_dir, name, marker["band"])[2], marker)
    return done


def _failure(name, band, window, job, message, details=""):
    """Record a failed fit."""
    window = window or {"kind": "", "source": "", "mjd_start": None, "mjd_end": None, "intervals": ""}
    marker = {"name": name, "band": band, "status": "failed", **window, "config_digest": job["digest"],
              "code_version": job["code_version"], "backend": job.get("backend", "cpu"),
              "message": message, "traceback": details}
    out_dir = pathlib.Path(job["out_dir"])
    for suffix in (".parquet", "_cov.npz"):
        (out_dir / f"{name}_{band}{suffix}").unlink(missing_ok=True)
    _write_json(out_dir / f"{name}_{band}.json", marker)
    return marker


def _is_current(marker, window, recipe, job):
    """True if a marker describes what would be done now, and nothing is left to do."""
    if marker is None or marker["status"] not in ("done", "skipped"):
        return False
    if marker["status"] == "done" and \
            not _outputs(pathlib.Path(job["out_dir"]), marker["name"], marker["band"])[0].exists():
        return False
    return (marker["config_digest"] == job["digest"] and marker["recipe"] == recipe
            and marker["kind"] == window["kind"] and marker.get("intervals") == window["intervals"]
            and marker.get("fake_truth") == _uses_truth(window, job)
            and marker.get("position_bands", "") == job["position_bands"])


def _bundle_recipe(path):
    import h5py
    with h5py.File(path, "r") as f:
        recipe = f.attrs.get("recipe", "")
        return recipe.decode() if isinstance(recipe, bytes) else str(recipe)


def _run_target(name, window, job):
    """All bands of one target. Never raises for a failed fit. Returns [(action, marker)]."""
    out_dir, bundle = pathlib.Path(job["out_dir"]), pathlib.Path(job["bundles"]) / f"{name}.h5"
    start = time.perf_counter()
    results = []
    # Bands with a joint position are one unit of work: all are current, or all are fitted again.
    groups = [list(job["bands"])] if job["fit_position"] == "joint" else [[band] for band in job["bands"]]
    try:
        if window is None:
            raise ValueError("the target is not in the windows table")
        if not job["overwrite"]:
            recipe = _bundle_recipe(bundle)
            for group in list(groups):
                markers = [_read_json(_outputs(out_dir, name, band)[2]) for band in group]
                # A lone skipped fit is looked at again, because the limits on epochs are not in the marker.
                if all(_is_current(m, window, recipe, job) for m in markers) and \
                        any(m["status"] == "done" for m in markers):
                    results += [("kept" if m["status"] == "done" else "skipped", m) for m in markers]
                    groups.remove(group)
        if not groups:
            return results
        stampset = read_stampset(bundle)
    except Exception as e:
        return results + [("failed", _failure(name, band, window, job, f"{type(e).__name__}: {e}",
                                              traceback.format_exc())) for group in groups for band in group]
    read_seconds = (time.perf_counter() - start) / len(groups)
    for group in groups:
        try:
            markers = _fit_group(stampset, name, group, window, out_dir, job, read_seconds)
        except Exception as e:
            markers = [_failure(name, band, window, job, f"{type(e).__name__}: {e}", traceback.format_exc())
                       for band in group]
        results += [(marker["status"], marker) for marker in markers]
    return results


_worker_job = None  # set before the workers are forked (or by spawn initializer), so it is not sent per task
_worker_gpu_sem = None  # BoundedSemaphore capping concurrent active GPU fits in a worker pool


def _init_pool_worker(job, gpu_sem):
    global _worker_job, _worker_gpu_sem
    _worker_job = job
    _worker_gpu_sem = gpu_sem


def _cuda_context_active():
    """Return True if the current process already holds an initialized CUDA driver context."""
    import ctypes
    import sys
    if "cupy" not in sys.modules:
        return False
    try:
        libcuda = ctypes.CDLL("libcuda.so.1")
        ctx = ctypes.c_void_p()
        rc = libcuda.cuCtxGetCurrent(ctypes.byref(ctx))
        return rc == 0 and bool(ctx.value)
    except OSError:
        return False


def _run_in_worker(name, window):
    return _run_target(name, window, _worker_job)


def _run_pool(tasks, job, workers):
    """Run _run_target over worker processes, yielding results as they come.

    A worker that is killed (e.g. out of memory) takes the whole pool down, so the targets left over are then run one
    at a time, each in a pool of its own, and only a target that kills its own worker is recorded as failed.
    """
    global _worker_job, _worker_gpu_sem
    _worker_job = job
    use_gpu = job.get("backend", "cpu") in ("cupy", "auto")
    # CLI runs keep CUDA uninitialized before fork(); use 'spawn' if a caller already initialized CUDA in-process.
    method = "spawn" if (use_gpu and _cuda_context_active()) else "fork"
    context = multiprocessing.get_context(method)
    max_conc = int(job.get("gpu_max_concurrent", 0))
    if use_gpu and workers > 1 and max_conc > 0:
        _worker_gpu_sem = context.BoundedSemaphore(max_conc)
    else:
        _worker_gpu_sem = None
    init_kwargs = {"initializer": _init_pool_worker, "initargs": (job, _worker_gpu_sem)} if method == "spawn" else {}
    left = dict(tasks)
    try:
        with ProcessPoolExecutor(workers, mp_context=context, **init_kwargs) as pool:
            futures = {pool.submit(_run_in_worker, name, window): name for name, window in tasks}
            _log(f"fit_batch: pool of {workers} workers is up")
            for future in as_completed(futures):
                result = future.result()
                del left[futures[future]]
                yield result
    except BrokenProcessPool:
        # Fallback runs one target at a time; drop the semaphore so a killed worker holding a permit cannot deadlock.
        _worker_gpu_sem = None
        fb_init = {"initializer": _init_pool_worker, "initargs": (job, None)} if method == "spawn" else {}
        for name, window in left.items():
            try:
                with ProcessPoolExecutor(1, mp_context=context, **fb_init) as pool:
                    result = pool.submit(_run_in_worker, name, window).result()
            except BrokenProcessPool:
                result = [("failed", _failure(name, band, window, job, "the worker process died"))
                          for band in job["bands"]]
            yield result
    finally:
        _worker_gpu_sem = None


def fit_batch(bundles, windows, out_dir, names=None, bands="griz", config=None, overrides=None, workers=1,
              overwrite=False, min_epochs=10, min_anchor_epochs=5, min_star_epochs=1, write_summary=True,
              progress=None, fake_truth=None, fit_position="none", reject=None, error_model=None,
              validate_position_error_px=0.0, validate_position_seed=0, dcr="none", dcr_colours=None,
              validate_dcr_px=0.0, positions=None, validate_position_shift_px=(0.0, 0.0),
              backend="cpu", gpu_max_concurrent=4):
    """Fit all bands of many targets. See the module docstring for the files written.

    Parameters
    ----------
    bundles : directory of <name>.h5 object bundles
    windows : one windows table or a list of them, as paths or DataFrames, see campari.decam.windows.read_windows
    out_dir : output directory; holds fits of one config only
    names : targets to fit; default is every bundle in the directory
    bands : iterable of band letters
    config, overrides : see campari.decam.runner.fit_bundle
    workers : processes, one target each
    overwrite : redo finished fits
    min_epochs : least number of usable epochs in a band, for targets other than stars
    min_anchor_epochs : least number of those outside the window
    min_star_epochs : least number of usable epochs for stars
    write_summary : write summary.csv over everything in out_dir. Switch off in parallel tasks.
    progress : optional callable, given a line of text for every target finished
    fake_truth : where the truth of injected fakes is, see FakeTruth (which is also accepted). None if no fakes are
        fitted, or if staging already gave the epochs without flux a nonzero status.
    fit_position : "none" to fit fluxes at the bundle's position, "band" to fit a position in each band, "joint" to fit
        one position to all bands of a target; see campari.decam.position
    reject : True or False to switch the rejection of bad pixels and epochs on or off; None to leave it to the config
    error_model : True or False to switch the added error terms of campari.decam.errors on or off; None to leave it to
        the config
    validate_position_error_px : FOR VALIDATION ONLY. Gaussian error per axis, in pixels, added to the input position of
        every target. Depends only on the target's name and validate_position_seed.
    dcr : differential chromatic refraction of the source: "none", "colour" (fixed by its g-i) or "fit" (needs
        fit_position); see campari.decam.dcr
    dcr_colours : table with columns name and gi (g-i, DES system). For "fit" it is optional and sets the prior.
    validate_dcr_px : FOR VALIDATION ONLY. Displaces the model's source so that one without refraction looks as if it
        had this amplitude in g, in pixels per tan(z), and one in proportion in the other bands.
    positions : table of input positions (see read_positions) used in place of the bundles' own for the targets it
        lists, e.g. positions measured by the difference-imaging pipeline where the catalogue's are poor. The
        position fit starts from them, and they are kept where it is not adopted. Markers record input_source and
        the offset from the bundle's position (input_east_arcsec, input_north_arcsec).
    validate_position_shift_px : FOR VALIDATION ONLY. (east, north) offset in pixels added to the input position of
        every target, on top of validate_position_error_px.

    Returns
    -------
    DataFrame with one row per (target, band): the marker, plus `action`, which is "done", "failed", "skipped" or
    "kept" (finished in an earlier run)
    """
    bundles, out_dir = pathlib.Path(bundles).resolve(), pathlib.Path(out_dir).resolve()
    if not bundles.is_dir():
        raise FileNotFoundError(f"No bundle directory {bundles}")
    lookup = {row["name"]: {"kind": str(row["kind"]), "source": str(row["source"]), "intervals": row["intervals"],
                            "mjd_start": float(row["mjd_start"]), "mjd_end": float(row["mjd_end"])}
              for row in read_windows(windows).to_dict("records")}
    names = sorted(p.stem for p in bundles.glob("*.h5")) if names is None else [str(n) for n in names]
    names = list(dict.fromkeys(names))

    if fit_position not in POSITION_MODES:
        raise ValueError(f"fit_position must be one of {POSITION_MODES}, not {fit_position!r}")
    backend = str("cpu" if backend is None else backend).strip().lower()
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    gpu_max_concurrent = int(gpu_max_concurrent)
    if gpu_max_concurrent < 0:
        raise ValueError(f"gpu_max_concurrent must be 0 or positive, not {gpu_max_concurrent}")
    if backend == "cupy":
        # Check package presence only; never initialize CUDA before fork().
        from campari.decam import psf_gpu
        if not psf_gpu.has_cupy_package():
            raise RuntimeError("backend='cupy' requested, but CuPy is not installed in this environment")
    overrides = dict(overrides or {})
    if backend != "cpu":
        overrides["photometry.campari.backend"] = backend
    if reject is not None:
        overrides["photometry.campari.decam.reject.enabled"] = bool(reject)
    if error_model is not None:
        overrides["photometry.campari.decam.error_model.enabled"] = bool(error_model)
    if not (np.isfinite(validate_position_error_px) and validate_position_error_px >= 0):
        raise ValueError("validate_position_error_px must be 0 or positive")
    validation = {"validate_position_error_px": float(validate_position_error_px),
                  "validate_position_seed": int(validate_position_seed)} if validate_position_error_px else {}
    shift = tuple(float(v) for v in validate_position_shift_px)
    if len(shift) != 2 or not np.all(np.isfinite(shift)):
        raise ValueError("validate_position_shift_px must be two finite numbers")
    if any(shift):  # not recorded when absent, so that directories of earlier code stay valid
        validation |= {"validate_position_shift_px": list(shift)}
    if dcr not in DCR_MODES:
        raise ValueError(f"dcr must be one of {DCR_MODES}, not {dcr!r}")
    if dcr == "fit" and fit_position == "none":
        raise ValueError("dcr='fit' needs fit_position")
    if dcr == "colour" and dcr_colours is None:
        raise ValueError("dcr='colour' needs dcr_colours")
    if not np.isfinite(validate_dcr_px):
        raise ValueError("validate_dcr_px must be finite")
    colours, colours_digest = read_colours(dcr_colours) if dcr != "none" and dcr_colours is not None else ({}, None)
    if dcr != "none" or validate_dcr_px:  # not recorded when off, so that directories of earlier code stay valid
        validation |= {"dcr": dcr, "dcr_colours": colours_digest, "validate_dcr_px": float(validate_dcr_px)}
    starts, starts_digest = read_positions(positions) if positions is not None else ({}, None)
    if positions is not None:  # not recorded when absent, so that directories of earlier code stay valid
        validation |= {"positions": starts_digest}
    settings, digest = effective_config(config, overrides, fit_position, validation)
    _claim_directory(out_dir, settings, digest)
    job = {"bundles": str(bundles), "out_dir": str(out_dir), "bands": list(bands), "config": config,
           "overrides": overrides, "digest": digest, "code_version": code_version(),
           "overwrite": overwrite, "min_epochs": min_epochs, "min_anchor_epochs": min_anchor_epochs,
           "min_star_epochs": min_star_epochs, "fit_position": fit_position,
           "position_error_px": float(validate_position_error_px), "position_error_seed": int(validate_position_seed),
           "position_shift_px": shift,
           "pixel_scale": float(settings["pixel_scale"]), "positions": starts,
           "decam_opt": dict(settings.get("decam") or {}),
           "cutoff": float((settings.get("grid_options") or {}).get("cutoff", 13.0)),
           "dcr": dcr, "dcr_colours": colours, "dcr_validation_px": float(validate_dcr_px),
           "position_bands": "".join(sorted(bands)) if fit_position == "joint" else "",
           "backend": backend, "gpu_max_concurrent": gpu_max_concurrent,
           "truth": fake_truth if fake_truth is None or isinstance(fake_truth, FakeTruth) else FakeTruth(fake_truth)}

    preload(config)
    if progress is not None:
        progress(f"{datetime.datetime.now().isoformat(timespec='seconds')} fit_batch: ready, {len(names)} targets for "
                 f"{workers} workers")

    tasks = [(name, lookup.get(name)) for name in names]
    results = _run_pool(tasks, job, workers) if workers > 1 else (_run_target(*task, job) for task in tasks)
    rows = []
    for count, result in enumerate(results, start=1):
        rows += [{"action": action, **marker} for action, marker in result]
        if progress is not None and result:
            progress(f"[{count}/{len(tasks)}] {result[0][1]['name']}: "
                     + ", ".join(f"{m['band']} {action}" for action, m in result))
    if write_summary:
        summarise(out_dir)
    columns = ["action", "name", "band", "status", "message", "seconds"]
    frame = pd.DataFrame(rows)
    return frame.reindex(columns=columns + [c for c in frame.columns if c not in (*columns, "traceback")])


def summarise(out_dir):
    """Collect every marker of out_dir into summary.csv. Returns the table."""
    out_dir = pathlib.Path(out_dir)
    markers = [_read_json(p) for p in sorted(out_dir.glob("*.json")) if p.name != CONFIG_FILE]
    table = pd.DataFrame([m for m in markers if m is not None]).drop(columns="traceback", errors="ignore")
    _write_atomic(out_dir / SUMMARY_FILE, lambda tmp: table.to_csv(tmp, index=False))
    return table


def describe(results):
    """Text summary of what fit_batch returned."""
    counts = results["action"].value_counts()
    lines = [f"{len(results)} fits: " + ", ".join(
        f"{counts.get(k, 0)} {label}" for k, label in (("done", "succeeded"), ("failed", "failed"),
                                                       ("skipped", "skipped (too few epochs)"),
                                                       ("kept", "already finished")))]
    seconds = results.loc[results["action"] == "done", "seconds"]
    if len(seconds):
        lines.append(f"seconds per fit: median {seconds.median():.2f}, largest {seconds.max():.2f}, "
                     f"total {seconds.sum():.1f}")
        stages = pd.DataFrame(list(results.loc[results["action"] == "done", "stage_seconds"])).sum()
        lines.append("share of the time: " + ", ".join(f"{stage} {value / stages.sum():.0%}" for stage, value
                                                       in stages.sort_values(ascending=False).items()))
    failed = results[results["action"] == "failed"]
    lines += [f"  FAILED {r['name']} {r['band']}: {r['message']}" for r in failed.head(20).to_dict("records")]
    if len(failed) > 20:
        lines.append(f"  ... and {len(failed) - 20} more")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m campari.decam.fit_batch", description="Fit many bundles.")
    parser.add_argument("--bundles", required=True, help="directory of <name>.h5 bundles")
    parser.add_argument("--windows", required=True, nargs="+",
                        help="tables from campari.decam.windows and of the fake plan (windows_fake.csv)")
    parser.add_argument("--fake-truth", help="directory of faketruth_<expnum>.parquet, or one parquet of their rows")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--fit-position", choices=POSITION_MODES, default="none",
                        help="fit the position of the target: not at all, in each band, or jointly over bands")
    parser.add_argument("--reject", action=argparse.BooleanOptionalAction, default=None,
                        help="reject bad pixels and epochs from the residuals of the fit; default as in the config")
    parser.add_argument("--error-model", action=argparse.BooleanOptionalAction, default=None,
                        help="add the host and scene errors of campari.decam.errors; default as in the config")
    parser.add_argument("--positions", metavar="TABLE",
                        help="input positions (name, ra, dec in degrees, optionally source; csv or parquet) used in "
                             "place of the bundles' own for the targets listed")
    parser.add_argument("--validate-position-error", type=float, default=0.0, metavar="SIGMA_PX",
                        help="VALIDATION ONLY: add a random error of this size per axis to every input position")
    parser.add_argument("--validate-position-seed", type=int, default=0)
    parser.add_argument("--validate-position-shift", type=float, nargs=2, default=(0.0, 0.0), metavar=("EAST", "NORTH"),
                        help="VALIDATION ONLY: add this offset in pixels to every input position")
    parser.add_argument("--dcr", choices=DCR_MODES, default="none",
                        help="differential chromatic refraction of the source: off, fixed by its g-i, or fitted")
    parser.add_argument("--dcr-colours", metavar="TABLE", help="table with columns name and gi, csv or parquet")
    parser.add_argument("--validate-dcr", type=float, default=0.0, metavar="PX",
                        help="VALIDATION ONLY: displace every source by this many pixels per tan(z) in g, less in riz")
    parser.add_argument("--names-file", help="text file with one target name per line; default every bundle")
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--config", help="campari yaml; default campari/decam/decam_config.yaml")
    parser.add_argument("--backend", choices=BACKENDS,
                        default=(os.environ.get("CAMPARI_BACKEND") or "cpu").strip().lower(),
                        help="solver/PSF backend: cpu, cupy, or auto (default: $CAMPARI_BACKEND or cpu)")
    parser.add_argument("--gpu-max-concurrent", type=int,
                        default=int(os.environ.get("CAMPARI_GPU_MAX_CONCURRENT") or "4"),
                        help="max concurrent workers actively holding GPU memory per process (0 = unlimited; "
                             "default: $CAMPARI_GPU_MAX_CONCURRENT or 4)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true", help="redo finished fits")
    parser.add_argument("--min-epochs", type=int, default=10, help="usable epochs per band, except for stars")
    parser.add_argument("--min-anchor-epochs", type=int, default=5, help="usable epochs outside the window")
    parser.add_argument("--min-star-epochs", type=int, default=1)
    args = parser.parse_args(argv)
    _log("fit_batch: imports done, reading windows and fake truth")

    names = None
    if args.names_file:
        names = [line.strip() for line in pathlib.Path(args.names_file).read_text().splitlines() if line.strip()]
    results = fit_batch(args.bundles, args.windows, args.out_dir, names=names, bands=args.bands, config=args.config,
                        workers=args.workers, overwrite=args.overwrite, min_epochs=args.min_epochs,
                        min_anchor_epochs=args.min_anchor_epochs, min_star_epochs=args.min_star_epochs,
                        fake_truth=args.fake_truth, fit_position=args.fit_position, reject=args.reject,
                        error_model=args.error_model,
                        validate_position_error_px=args.validate_position_error,
                        validate_position_seed=args.validate_position_seed, dcr=args.dcr,
                        dcr_colours=args.dcr_colours, validate_dcr_px=args.validate_dcr, positions=args.positions,
                        validate_position_shift_px=args.validate_position_shift,
                        backend=args.backend, gpu_max_concurrent=args.gpu_max_concurrent,
                        progress=lambda line: print(line, flush=True))
    if len(results) == 0:
        print("nothing to fit")
        return 1
    print(describe(results))
    return 1 if (results["action"] == "failed").any() else 0


if __name__ == "__main__":
    sys.exit(main())

"""Fit many bundles.

    python -m campari.decam.fit_batch --bundles <dir> --windows <table> [<table> ...] --out-dir <dir>
        [--fake-truth <shards>/fakes] [--names-file f] [--bands griz] [--config yaml] [--workers N] [--overwrite]

Windows of real targets come from campari.decam.windows, those of injected fakes from the fake plan. A name may be in
one table only.

One fit per (target, band), written to the output directory as

    <name>_<band>.parquet    per-epoch table (campari.decam.runner)
    <name>_<band>_cov.npz    covariance of the supernova fluxes
    <name>_<band>.json       marker, written last: status, window, config digest, staging recipe, code version, time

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

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import multiprocessing  # noqa: E402
import pathlib  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from concurrent.futures import ProcessPoolExecutor, as_completed  # noqa: E402
from concurrent.futures.process import BrokenProcessPool  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from campari.decam.bundle import read_stampset  # noqa: E402
from campari.decam.runner import (campari_config, drop_reasons, fit_stampset, save_covariance,  # noqa: E402
                                  save_table)
from campari.decam.windows import in_intervals, parse_intervals, read_windows  # noqa: E402

CONFIG_FILE = "fit_config.json"
SUMMARY_FILE = "summary.csv"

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


def effective_config(config=None, overrides=None):
    """(settings that affect the fit, their digest). Plotting and file-system settings are left out."""
    with campari_config(config, overrides) as cfg:
        settings = cfg.value("photometry.campari")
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


def _uses_truth(window, job):
    return window["kind"] == "fake" and job["truth"] is not None


def _fit_one(stampset, name, band, window, out_dir, job):
    """Fit one (target, band) and write its files. Returns the marker."""
    start = time.perf_counter()
    marker = {"name": name, "band": band, "status": "failed", "kind": window["kind"], "source": window["source"],
              "mjd_start": window["mjd_start"], "mjd_end": window["mjd_end"], "intervals": window["intervals"],
              "fake_truth": _uses_truth(window, job), "recipe": str(stampset.attrs.get("recipe", "")),
              "config_digest": job["digest"],
              "code_version": job["code_version"], "n_epochs": 0, "n_window": 0, "n_anchor": 0, "n_dropped": 0,
              "n_not_injected": 0, "n_flagged": 0, "chi2_dof": None, "message": ""}
    is_star = window["kind"] == "star"
    intervals = parse_intervals(window["intervals"])
    stampset = stampset.select(stampset.epochs["band"] == band.encode())
    if marker["fake_truth"]:
        injected = job["truth"].usable(name, stampset.epochs)
        marker["n_not_injected"] = int(np.sum(~injected))
        stampset = stampset.select(injected)
    epochs = stampset.epochs
    usable = drop_reasons(epochs) == ""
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

    base = out_dir / f"{name}_{band}"
    outputs = (base.with_name(base.name + ".parquet"), base.with_name(base.name + "_cov.npz"))
    # Remove the old marker first, so that a crash cannot leave it describing new files.
    marker_path = base.with_name(base.name + ".json")
    marker_path.unlink(missing_ok=True)
    if too_few:
        marker |= {"status": "skipped", "message": too_few}
    else:
        overrides = dict(job["overrides"])
        if is_star:
            overrides["photometry.campari.grid_options.type"] = "none"
        fit = fit_stampset(stampset, band, intervals=intervals, config=job["config"], overrides=overrides,
                           object_type="star" if is_star else "SN")
        _write_atomic(outputs[0], lambda tmp: save_table(fit.table, tmp))
        if fit.flux_cov is not None:
            _write_atomic(outputs[1], lambda tmp: save_covariance(fit.table, fit.flux_cov, tmp))
        # Fitted parameters: the well-determined scene directions, and a sky and a flux per image.
        diagnostics = fit.model.solver_diagnostics or {}
        n_scene = diagnostics.get("rank", len(fit.model.ra_grid))
        dof = int(fit.table["NPIX"].sum()) - n_scene - len(fit.table) - n_window
        marker |= {"status": "done", "n_flagged": int(np.sum(fit.table["FLUX_FLAG"] > 0)),
                   "chi2_dof": float(fit.table["CHI2"].sum() / dof) if dof > 0 else None}
    if marker["status"] != "done":
        for path in outputs:
            path.unlink(missing_ok=True)
    marker["seconds"] = round(time.perf_counter() - start, 3)
    _write_json(marker_path, marker)
    return marker


def _failure(name, band, window, job, message, details=""):
    """Record a failed fit."""
    window = window or {"kind": "", "source": "", "mjd_start": None, "mjd_end": None, "intervals": ""}
    marker = {"name": name, "band": band, "status": "failed", **window, "config_digest": job["digest"],
              "code_version": job["code_version"], "message": message, "traceback": details}
    out_dir = pathlib.Path(job["out_dir"])
    for suffix in (".parquet", "_cov.npz"):
        (out_dir / f"{name}_{band}{suffix}").unlink(missing_ok=True)
    _write_json(out_dir / f"{name}_{band}.json", marker)
    return marker


def _is_finished(marker, window, recipe, job):
    """True if a marker describes the fit that would be done now."""
    base = pathlib.Path(job["out_dir"]) / f"{marker['name']}_{marker['band']}" if marker else None
    return (marker is not None and marker["status"] == "done" and marker["config_digest"] == job["digest"]
            and marker["recipe"] == recipe and marker["kind"] == window["kind"]
            and marker.get("intervals") == window["intervals"]
            and marker.get("fake_truth") == _uses_truth(window, job)
            and base.with_name(base.name + ".parquet").exists())


def _bundle_recipe(path):
    import h5py
    with h5py.File(path, "r") as f:
        recipe = f.attrs.get("recipe", "")
        return recipe.decode() if isinstance(recipe, bytes) else str(recipe)


def _run_target(name, window, job):
    """All bands of one target. Never raises for a failed fit. Returns [(action, marker)]."""
    out_dir, bundle = pathlib.Path(job["out_dir"]), pathlib.Path(job["bundles"]) / f"{name}.h5"
    results = []
    todo = list(job["bands"])
    try:
        if window is None:
            raise ValueError("the target is not in the windows table")
        if not job["overwrite"]:
            recipe = _bundle_recipe(bundle)
            for band in job["bands"]:
                marker = _read_json(out_dir / f"{name}_{band}.json")
                if _is_finished(marker, window, recipe, job):
                    results.append(("kept", marker))
                    todo.remove(band)
        if not todo:
            return results
        stampset = read_stampset(bundle)
    except Exception as e:
        return results + [("failed", _failure(name, band, window, job, f"{type(e).__name__}: {e}",
                                              traceback.format_exc())) for band in todo]
    for band in todo:
        try:
            marker = _fit_one(stampset, name, band, window, out_dir, job)
        except Exception as e:
            marker = _failure(name, band, window, job, f"{type(e).__name__}: {e}", traceback.format_exc())
        results.append((marker["status"], marker))
    return results


def _run_pool(tasks, job, workers):
    """Run _run_target over worker processes, yielding results as they come.

    A worker that is killed (e.g. out of memory) takes the whole pool down, so the targets left over are then run one
    at a time, each in a pool of its own, and only a target that kills its own worker is recorded as failed.
    """
    context = multiprocessing.get_context("fork")
    left = dict(tasks)
    try:
        with ProcessPoolExecutor(workers, mp_context=context) as pool:
            futures = {pool.submit(_run_target, name, window, job): name for name, window in tasks}
            for future in as_completed(futures):
                result = future.result()
                del left[futures[future]]
                yield result
    except BrokenProcessPool:
        for name, window in left.items():
            try:
                with ProcessPoolExecutor(1, mp_context=context) as pool:
                    result = pool.submit(_run_target, name, window, job).result()
            except BrokenProcessPool:
                result = [("failed", _failure(name, band, window, job, "the worker process died"))
                          for band in job["bands"]]
            yield result


def fit_batch(bundles, windows, out_dir, names=None, bands="griz", config=None, overrides=None, workers=1,
              overwrite=False, min_epochs=10, min_anchor_epochs=5, min_star_epochs=1, write_summary=True,
              progress=None, fake_truth=None):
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

    settings, digest = effective_config(config, overrides)
    _claim_directory(out_dir, settings, digest)
    job = {"bundles": str(bundles), "out_dir": str(out_dir), "bands": list(bands), "config": config,
           "overrides": dict(overrides or {}), "digest": digest, "code_version": code_version(),
           "overwrite": overwrite, "min_epochs": min_epochs, "min_anchor_epochs": min_anchor_epochs,
           "min_star_epochs": min_star_epochs,
           "truth": fake_truth if fake_truth is None or isinstance(fake_truth, FakeTruth) else FakeTruth(fake_truth)}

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
    parser.add_argument("--names-file", help="text file with one target name per line; default every bundle")
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--config", help="campari yaml; default campari/decam/decam_config.yaml")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--overwrite", action="store_true", help="redo finished fits")
    parser.add_argument("--min-epochs", type=int, default=10, help="usable epochs per band, except for stars")
    parser.add_argument("--min-anchor-epochs", type=int, default=5, help="usable epochs outside the window")
    parser.add_argument("--min-star-epochs", type=int, default=1)
    args = parser.parse_args(argv)

    names = None
    if args.names_file:
        names = [line.strip() for line in pathlib.Path(args.names_file).read_text().splitlines() if line.strip()]
    results = fit_batch(args.bundles, args.windows, args.out_dir, names=names, bands=args.bands, config=args.config,
                        workers=args.workers, overwrite=args.overwrite, min_epochs=args.min_epochs,
                        min_anchor_epochs=args.min_anchor_epochs, min_star_epochs=args.min_star_epochs,
                        fake_truth=args.fake_truth,
                        progress=lambda line: print(line, flush=True))
    if len(results) == 0:
        print("nothing to fit")
        return 1
    print(describe(results))
    return 1 if (results["action"] == "failed").any() else 0


if __name__ == "__main__":
    sys.exit(main())

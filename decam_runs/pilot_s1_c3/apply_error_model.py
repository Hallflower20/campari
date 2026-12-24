"""Give finished fits another error model without fitting again.

The error model changes no flux: campari.decam.errors works from columns that every fit made with --error-model has. This
reads a directory of fits and writes one of the same layout, with new error columns and flux_cov_total. Everything else is
copied. The markers get "error_model" with the changed settings.

    python apply_error_model.py --fits DIR --out DIR --settings error_model_2.yaml [--workers N] [--name-regex REGEX]

By default only fakes, blank positions and stars are touched.
"""
import argparse
import json
import pathlib
import re
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import yaml

from campari.decam import errors, runner

ADDED = ["FLUXERR_REG", "FLUXERR_SCALE", "FLUXERR_SCENE", "FLUXERR_DRIFT", "FLUXERR_FLOOR", "ANCHOR_CHI2", "REG_PX",
         "FLUXCALERR_RAW"]


def model_with(changes):
    options = yaml.safe_load(runner.DEFAULT_CONFIG.read_text())["photometry"]["campari"]["decam"]["error_model"]
    return errors.ErrorModel.from_config(options | {"enabled": True} | changes)


def convert(base, fits, out, changes):
    marker = json.loads((fits / f"{base}.json").read_text())
    if marker["status"] == "done":
        table = pd.read_parquet(fits / f"{base}.parquet")
        if "FLUXCALERR_RAW" not in table:
            raise ValueError(f"{base} was fitted without --error-model")
        raw = table["FLUXCALERR_RAW"]
        table = table.drop(columns=[c for c in ADDED if c in table]).assign(FLUXCALERR=raw, FLUXERR_OURS_BASESUB=raw)
        cov = runner.load_covariance(fits / f"{base}_cov.npz")
        position = cov.get("flux_cov_position")
        table, total = errors.add_model_errors(table, cov["flux_cov"], model_with(changes), position)
        runner.save_table(table, out / f"{base}.parquet")
        runner.save_covariance(table, cov["flux_cov"], out / f"{base}_cov.npz", position, total)
    (out / f"{base}.json").write_text(json.dumps(marker | {"error_model": changes}))  # last, as in fit_batch
    return base


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fits", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--settings", type=pathlib.Path, help="yaml of the error_model settings to change; none: defaults")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--name-regex", default="^(FAKE_|BLANK_|STAR_)")
    args = parser.parse_args()
    if args.out.resolve() == args.fits.resolve():
        parser.error("--out must be another directory")
    changes = (yaml.safe_load(args.settings.read_text()) or {}) if args.settings else {}
    model_with(changes)
    args.out.mkdir(parents=True, exist_ok=True)
    bases = sorted(p.stem for p in args.fits.glob("*.json") if re.search(args.name_regex, p.name))
    todo = [b for b in bases if not (args.out / f"{b}.json").exists()]
    print(f"{len(bases)} fits, {len(todo)} to do", flush=True)
    failed = 0
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {b: pool.submit(convert, b, args.fits, args.out, changes) for b in todo}
        for base, job in jobs.items():
            if job.exception() is not None:
                failed += 1
                print(f"{base}: {job.exception()!r}", flush=True)
    print(f"done, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

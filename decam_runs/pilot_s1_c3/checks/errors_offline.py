"""Recompute the error model of the pilot's fakes and blank positions without refitting, and the pulls that follow.

errors.add_model_errors needs only what the fit tables hold, so any setting of the error model can be tried on the cache
made by errors_cache.py. Statistics are those of campari.decam.gates: per light curve gates.object_statistics on the
epochs with light of 19 to 24 mag, per epoch (flux - truth) / FLUXCALERR.

    python errors_offline.py --cache DIR --out FILE.parquet --set scene_weights=inverse_variance [--set ...]

Import `recompute` and `lightcurve` for other experiments.
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
import yaml

from errors_cache import read_cache

from campari.decam import errors, gates, runner


def model_from_config(**changes):
    options = yaml.safe_load(runner.DEFAULT_CONFIG.read_text())["photometry"]["campari"]["decam"]["error_model"]
    return errors.ErrorModel.from_config(options | {"enabled": True} | changes)


def recompute(fit, model):
    """(table, total covariance) of one cached fit under an error model."""
    table = fit["table"].copy()
    table["FLUXCALERR"] = table["FLUXCALERR_RAW"]
    return errors.add_model_errors(table, fit["flux_cov"], model, fit.get("flux_cov_position"))


def truth_variance(table, flux):
    """FLUXCALERR^2 with the photon noise of the source at the true flux, as gates.error_at_flux."""
    fitted, src = table["FLUXCAL"].to_numpy(float), table["FLUXERR_SRC"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.nanmedian(np.where(fitted > 0, src ** 2 / fitted, np.nan)) if (fitted > 0).any() else 0.0
    return table["FLUXCALERR"].to_numpy(float) ** 2 - src ** 2 + k * np.clip(flux, 0, None)


def select(fit, table, lit=True):
    """Boolean over the IN_WINDOW rows: usable epochs with light between 19 and 24 mag (lit), or without light."""
    window = table[table["IN_WINDOW"]]
    ok = gates.usable(window)
    flux = window["true_flux"].to_numpy(float)
    status = window["truth_status"].to_numpy()
    if not lit:
        return ok & (status == "zero_flux")
    with np.errstate(divide="ignore", invalid="ignore"):
        mag = 27.5 - 2.5 * np.log10(np.where(flux > 0, flux, np.nan))
    return ok & np.isin(status, ["injected", "masked"]) & (mag >= 19) & (mag < 24)


def weighted_mean(matrix, model, residual):
    """(value, error) of the scale of `model` in `residual`; None if the matrix is not positive definite."""
    try:
        chol = np.linalg.cholesky(matrix)
    except np.linalg.LinAlgError:
        return None
    a, r = np.linalg.solve(chol, model), np.linalg.solve(chol, residual)
    norm = a @ a
    return ((a @ r) / norm, norm ** -0.5) if norm > 0 else None


def lightcurve(fit, table, cov, lit=True, old_gate=False):
    """Pull of the light curve as a whole. old_gate: with the diagonal that the gates used until 2026-12-23, which
    left out the terms of the error model and of the position."""
    keep = select(fit, table, lit)
    if not keep.any():
        return None
    window = table[table["IN_WINDOW"]][keep]
    truth = window["true_flux"].to_numpy(float) if lit else np.zeros(len(window))
    matrix = cov[np.ix_(keep, keep)].copy()
    if old_gate:
        window = window.assign(FLUXCALERR=np.sqrt(window["FLUXERR_FIT"] ** 2 + window["FLUXERR_HOST"] ** 2
                                                  + window["FLUXERR_SRC"] ** 2))
    matrix[np.diag_indices_from(matrix)] = truth_variance(window, truth)
    residual = window["FLUXCAL"].to_numpy(float) - truth
    out = weighted_mean(matrix, truth if lit else np.ones(len(truth)), residual)
    if out is None:
        return {"pull": np.nan, "n": len(window)}
    return {"value": out[0], "error": out[1], "pull": out[0] / out[1], "n": len(window)}


INFO = ("name", "kind", "band", "field", "position", "offset_arcsec", "inject", "sb", "mag_peak", "lightcurve")


def run(cache, model, bands="griz", old_gate=False, keep=lambda fit: True):
    """(light curves, epochs) of all cached fits under a model."""
    curves, epochs = [], []
    for band in bands:
        for fit in read_cache(pathlib.Path(cache) / f"{band}.pkl"):
            if not keep(fit):
                continue
            table, cov = recompute(fit, model)
            info = {k: fit.get(k) for k in INFO}
            chi2 = table["ANCHOR_CHI2"].iloc[0] if "ANCHOR_CHI2" in table else np.nan
            for lit in (True, False):
                row = lightcurve(fit, table, cov, lit, old_gate)
                if row is not None:
                    curves.append(info | row | {"lit": lit, "anchor_chi2": chi2})
            window = table[table["IN_WINDOW"]]
            window = window[gates.usable(window) & window["truth_status"].isin(["injected", "masked", "zero_flux"])]
            z = (window["FLUXCAL"] - window["true_flux"]) / window["FLUXCALERR"]
            epochs.append(pd.DataFrame({"z": z, "lit": window["truth_status"] != "zero_flux"}).assign(
                **{k: info[k] for k in ("name", "band", "field", "position", "sb", "inject")}))
    return pd.DataFrame(curves), pd.concat(epochs, ignore_index=True)


def summary(pull):
    pull = np.asarray(pull, float)
    good = np.isfinite(pull)
    p = pull[good]
    return pd.Series({"n": len(p), "rms": np.sqrt(np.mean(p ** 2)), "width": gates.MADN * np.median(np.abs(p)),
                      "mean": p.mean(), "over5": int((np.abs(p) > 5).sum()), "not_pd": int((~good).sum())})


def report(curves, epochs):
    pd.set_option("display.width", 200, "display.max_rows", 200)
    offset = pd.cut(curves["offset_arcsec"], [0, 0.3, 0.7, 1.5, 3, 10, 100])
    for lit in (True, False):
        c = curves[curves["lit"] == lit].assign(offset=offset)
        print("\n### light curves,", "lit epochs" if lit else "zero-flux epochs (mean flux)")
        print(pd.DataFrame({"all": summary(c["pull"])}).T.round(3).to_string())
        for keys in (["inject", "band"], ["field"], ["field", "band"], ["field", "position"]):
            print(c.groupby(keys)["pull"].apply(summary).unstack().round(3).to_string())
        fakes = c[c["position"].isin(["host", "gradient"])]
        print(fakes.groupby(["field", "position", "offset"], observed=True)["pull"].apply(summary).unstack().round(3)
              .to_string())
    sb = pd.cut(epochs["sb"].fillna(99).clip(upper=98), [0, 20, 21, 22, 23, 24, 99])
    print("\n### epochs, |z| < 5, RMS by host surface brightness")
    e = epochs[np.abs(epochs["z"]) < 5]
    print(e.groupby([e["lit"], sb.loc[e.index]], observed=True)["z"].agg(
        n="size", rms=lambda z: np.sqrt(np.mean(z ** 2))).unstack(0).round(3).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True, help="prefix of <out>_curves and <out>_epochs")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=YAML", help="setting of the error model")
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--old-gate", action="store_true")
    args = parser.parse_args()
    changes = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in args.set)}
    curves, epochs = run(args.cache, model_from_config(**changes), args.bands, args.old_gate)
    curves.to_parquet(f"{args.out}_curves.parquet")
    epochs.to_parquet(f"{args.out}_epochs.parquet")
    print("settings changed:", changes, "old gate" if args.old_gate else "")
    report(curves, epochs)


if __name__ == "__main__":
    main()

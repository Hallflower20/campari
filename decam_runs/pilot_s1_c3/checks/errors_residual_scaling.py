"""What the overall residual of a fake's light curve scales with: a check of the error model, not an input to it.

For each fake the inverse-variance mean residual flux of its lit epochs (19 to 24 mag) and of its dark window epochs is
compared with independent errors plus errors proportional to the fake's flux, the host's flux, the host's gradient, or
a constant. The deviance says which are needed. Also: correlation of the two residuals, and pulls by number of anchors.

    python errors_residual_scaling.py --cache DIR --bands gri
"""
import argparse
import pathlib

import numpy as np
import pandas as pd
from errors_cache import read_cache
from errors_offline import select
from scipy.optimize import minimize


def means(fit):
    t = fit["table"]
    window = t[t["IN_WINDOW"]]
    anchors = t[~t["IN_WINDOW"] & t["USED"]]
    out = {k: fit[k] for k in ("name", "band", "field", "position", "offset_arcsec", "sb")}
    out["n_anchor"] = len(anchors)
    for label, lit in (("lit", True), ("dark", False)):
        keep = select(fit, t, lit)
        if keep.sum() < 3:
            continue
        w = window[keep]
        cov = fit["flux_cov"][np.ix_(keep, keep)].copy()
        cov[np.diag_indices_from(cov)] += (w["FLUXERR_SRC"] ** 2 + w["FLUXERR_HOST"] ** 2
                                           + (w["REG_PX"] * w["HOST_GRAD"]) ** 2).to_numpy()
        try:
            weight = np.linalg.solve(cov, np.ones(len(w)))
        except np.linalg.LinAlgError:
            continue
        weight /= weight.sum()
        out |= {f"r_{label}": weight @ (w["FLUXCAL"] - w["true_flux"]).to_numpy(), f"v_{label}": weight @ cov @ weight,
                f"F_{label}": weight @ w["true_flux"].to_numpy()}
        out |= {"H": weight @ w["HOST_FLUX"].to_numpy(), "G": weight @ w["HOST_GRAD"].to_numpy()}
    return out


def scaling(frame, label):
    f = frame.dropna(subset=[f"r_{label}", "H", "G"])
    r, v = f[f"r_{label}"].to_numpy(), f[f"v_{label}"].to_numpy()
    shapes = {"1": np.ones(len(f)), "F": f[f"F_{label}"].to_numpy(), "H": f["H"].to_numpy(), "G": f["G"].to_numpy()}

    def deviance(x, names):
        total = v + sum(np.exp(2 * a) * shapes[n] ** 2 for a, n in zip(x, names))
        return np.sum(np.log(total) + np.minimum(r ** 2 / total, 16))

    base = deviance([], [])
    for names in ("1", "F", "H", "G", "FH", "HG", "FHG", "1FHG"):
        if label == "dark" and "F" in names:
            continue
        start = [np.log({"1": 0.1, "F": 0.003, "H": 0.002, "G": 0.01}[n]) for n in names]
        best = minimize(deviance, start, args=(names,), method="Nelder-Mead", options={"maxiter": 600})
        print(f"  {label:4s} {names:5s} dev {best.fun - base:8.1f}  "
              + "  ".join(f"{n}={np.exp(a):.5f}" for n, a in zip(names, best.x)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=pathlib.Path, required=True)
    parser.add_argument("--bands", default="griz")
    args = parser.parse_args()
    for band in args.bands:
        f = pd.DataFrame([means(x) for x in read_cache(args.cache / f"{band}.pkl")
                          if x["kind"] == "fake" and x["position"] != "blank"])
        print(band, len(f))
        scaling(f, "lit")
        scaling(f, "dark")
        z = {k: (f[f"r_{k}"] / np.sqrt(f[f"v_{k}"])).clip(-10, 10) for k in ("lit", "dark")}
        near = f["position"] == "gradient"
        print("  correlation of lit and dark pulls: gradient %.2f, host %.2f" % (
            z["lit"][near].corr(z["dark"][near]), z["lit"][~near].corr(z["dark"][~near])))
        sharp = near & f["offset_arcsec"].between(0.7, 3)
        print("  mean pull, gradient 0.7-3 arcsec: %.3f +- %.3f; mean pull at centres (< 0.3 arcsec): %.3f +- %.3f" % (
            z["lit"][sharp].mean(), z["lit"][sharp].std() / sharp.sum() ** .5, z["lit"][f["offset_arcsec"] < 0.3].mean(),
            z["lit"][f["offset_arcsec"] < 0.3].std() / (f["offset_arcsec"] < 0.3).sum() ** .5))
        print(z["lit"].groupby(pd.cut(f["n_anchor"], [0, 50, 100, 200, 400, 2000])).agg(
            ["size", "mean", "std"]).round(3).T.to_string())


if __name__ == "__main__":
    main()

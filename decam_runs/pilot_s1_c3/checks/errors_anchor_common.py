"""Errors that the epochs without supernova have in common for weeks to a season, from their residuals alone.

DARK_FLUX is the flux of a point source at the target in the residuals of an epoch outside the fit window. Its nightly
means are modelled as a Gaussian process: independent errors (sky, host photons, registration), plus errors
proportional to the host's light or to its gradient, with correlation exp(-|dt| / days). The scene absorbs a constant,
which is marginalised. The amplitudes maximise the likelihood over all targets of a band. No flux of a fake is used.

    python errors_anchor_common.py nights --cache DIR --out nights.pkl
    python errors_anchor_common.py fit --nights nights.pkl
"""
import argparse
import pathlib
import pickle

import numpy as np
import pandas as pd
from errors_cache import read_cache
from scipy.optimize import minimize


def nights(fit):
    """Nightly means of the anchors' residuals at one target, or None if there are too few."""
    t = fit["table"]
    t = t[~t["IN_WINDOW"] & t["USED"] & np.isfinite(t["DARK_FLUX"]) & np.isfinite(t["PSF_SKYERR"])]
    if t["NIGHT"].nunique() < 5:
        return None
    v = t["PSF_SKYERR"] ** 2 + t["HOST_PHOTERR"] ** 2 + (t["REG_PX"] * t["HOST_GRAD"]) ** 2
    w = 1 / v
    f = pd.DataFrame({"w": w, "y": w * t["DARK_FLUX"], "h": w * t["HOST_FLUX"], "g": w * t["HOST_GRAD"],
                      "t": w * t["MJD"]}).groupby(t["NIGHT"].to_numpy()).sum()
    out = {k: (f[k] / f["w"]).to_numpy() for k in "yhgt"} | {"v": 1 / f["w"].to_numpy()}
    return out | {k: fit.get(k) for k in ("name", "band", "field", "position", "sb", "offset_arcsec")}


def deviance(n, terms):
    """-2 log restricted likelihood of one target, its constant marginalised. terms: (key, days, amplitude)."""
    c = np.diag(n["v"]).copy()
    dt = np.abs(n["t"][:, None] - n["t"])
    for key, days, amplitude in terms:
        x = amplitude * n[key]
        c += np.outer(x, x) * np.exp(-dt / days)
    chol = np.linalg.cholesky(c)
    a, r = np.linalg.solve(chol, np.ones(len(dt))), np.linalg.solve(chol, n["y"])
    chi2 = r @ r - (a @ r) ** 2 / (a @ a)
    return 2 * np.log(np.diag(chol)).sum() + np.log(a @ a), chi2, len(dt) - 1


def total(data, terms, cap):
    """Deviance of all targets. chi-square per degree of freedom counts up to `cap`, against variable nuclei."""
    out = 0.0
    for n in data:
        log, chi2, dof = deviance(n, terms)
        out += log + min(chi2, cap * dof)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("nights", "fit"))
    parser.add_argument("--cache", type=pathlib.Path)
    parser.add_argument("--nights", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--field")
    parser.add_argument("--min-signal", type=float, default=1.0,
                        help="use targets whose host light has at least this many percent-sigma: 0.01 h / night error")
    args = parser.parse_args()
    if args.step == "nights":
        data = []
        for band in args.bands:
            data += [n for n in map(nights, read_cache(args.cache / f"{band}.pkl")) if n is not None]
        with open(args.out, "wb") as f:
            pickle.dump(data, f, protocol=5)
        return
    with open(args.nights, "rb") as f:
        everything = pickle.load(f)
    models = {"none": [], "h15": [("h", 15)], "h15+h200": [("h", 15), ("h", 200)], "h15+g200": [("h", 15), ("g", 200)],
              "h15+h200+g200": [("h", 15), ("h", 200), ("g", 200)], "h5+h60+g60": [("h", 5), ("h", 60), ("g", 60)],
              "h5+g5+h200+g200": [("h", 5), ("g", 5), ("h", 200), ("g", 200)]}
    for band in args.bands:
        data = [n for n in everything if n["band"] == band and args.field in (None, n["field"])
                and 0.01 * np.abs(np.median(n["h"])) > args.min_signal * np.median(np.sqrt(n["v"]))]
        base = None
        for label, shape in models.items():
            def cost(x, shape=shape):
                return total(data, [(k, d, np.exp(a)) for (k, d), a in zip(shape, x)], 4.0)
            start = np.log([0.003 if k == "h" else 0.01 for k, _ in shape])
            if len(shape):
                best = minimize(cost, start, method="Nelder-Mead", options={"xatol": 0.03, "fatol": 1.0, "maxiter": 150})
                x, value = best.x, best.fun
            else:
                x, value = [], cost([])
            base = value if base is None else base
            terms = [(k, d, np.exp(a)) for (k, d), a in zip(shape, x)]
            chi2 = np.array([deviance(n, terms)[1:] for n in data])
            ratio = chi2[:, 0] / chi2[:, 1]
            print(f"{band} {args.field or 'all'} n={len(data)} {label:18s} dev {value - base:9.1f}  chi2/dof median "
                  f"{np.median(ratio):.2f} >4: {(ratio > 4).sum():3d}  "
                  + " ".join(f"{k}{d}={a:.5f}" for k, d, a in terms), flush=True)


if __name__ == "__main__":
    main()

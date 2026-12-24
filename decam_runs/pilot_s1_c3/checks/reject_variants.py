"""Rejection settings compared on the same matrices, the exact covariance of the scene errors, and the PSF error of stars.

    python reject_variants.py fakes --names-file LIST --out DIR [--variants a,b] [--scene]
    python reject_variants.py stars --names-file LIST --out FILE.parquet

fakes: each target is built once and fitted with every variant (joint position, error model), into DIR/<variant>/ in the
layout of fit_batch. --scene also writes, per fit, DIR/scene/<name>_<band>.parquet: the error of each flux that errors of
the other epochs bring in through the static scene, computed with the solver's own arrays, next to the approximations
of campari.decam.errors.
stars: registration and PSF-width error of every epoch of bright stars, from a fit of the residuals.

Fakes, blank positions and stars only.
"""
import argparse
import pathlib
import re
import time

import numpy as np
import pandas as pd

from campari.decam import errors, runner
from campari.decam import fit_batch as fb
from campari.decam.bundle import StampSet, read_stampset

REPO = pathlib.Path("/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari")
RUN = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3")
WINDOWS = [REPO / "decam_runs/pilot_s1_c3/v2/fakes/windows_fake.csv", REPO / "decam_runs/pilot_s1_c3/v2/windows_real.csv"]
DECAM = "photometry.campari.decam."
REJECT = DECAM + "reject."
BASE = {REJECT + "enabled": True, DECAM + "error_model.enabled": True}
VARIANTS = {
    "base": {},
    "off": {REJECT + "enabled": False},
    "reg": {REJECT + "registration_px": 0.035},
    "width": {REJECT + "width_error": 0.005},
    "anchor": {REJECT + "max_anchor_core_loss": 0.2},
    "all": {REJECT + "registration_px": 0.035, REJECT + "width_error": 0.005, REJECT + "max_anchor_core_loss": 0.2},
    "generous": {REJECT + "registration_px": 0.06, REJECT + "width_error": 0.015},
}


def names_of(path):
    names = pathlib.Path(path).read_text().split()
    if any(not re.match(r"(FAKE|BLANK|STAR)_", n) for n in names):
        raise SystemExit("only fakes, blank positions and stars")
    return names


def load(name, bands="griz", truth=None):
    """(StampSet, bands with enough epochs, intervals, kind)"""
    window = load.windows.loc[name]
    stampset = read_stampset(RUN / "bundles" / f"{name}.h5")
    if truth is not None and window["kind"] == "fake":
        gone = truth.get(name, set())
        keep = [(int(e), int(c)) not in gone for e, c in zip(stampset.epochs["expnum"], stampset.epochs["ccdnum"])]
        stampset = stampset.select(np.array(keep))
    return stampset, fb.parse_intervals(window["intervals"]), window["kind"]


class Reuse:
    """Stands in for run_one_object: builds the arrays of a band once per target."""

    def __init__(self, run):
        self.run, self.made = run, {}

    def __call__(self, **arguments):
        band = arguments["band"]
        if band not in self.made:
            arguments["reweightable"] = True
            self.made[band] = self.run(**arguments)
        problem, finish = self.made[band]
        problem.set_weights(problem.initial_weights)
        problem.offset, problem.solution = (0.0, 0.0), None

        def finish_and_keep():
            kept = dict(problem.cache)  # BlockFit.results frees it
            model = finish()
            problem.cache.update(kept)
            return model

        return problem, finish_and_keep


def sigma_kernel(time, days):
    return np.exp(-np.abs(time[:, None] - time) / days)


def exact_scene(problem, table, photon_scale, host_scale=0.003, days=(15.0, 200.0)):
    """Error of each window flux from errors of all other epochs through the scene, from the solver's own arrays.

    With M_i = W_i - W_i L_i H_i^-1 L_i^T W_i of campari.solver, an error image e_i of epoch i moves the grid by
    S^-1 A_i^T M_i e_i and flux j by -P_j times that. Error images: registration (REG_PX times the gradient of the
    scene, per axis), flux scale (host_scale times the scene, correlated in time) and the scene's photon noise.
    Returns a dict of variances (n_window, in the model's units squared).
    """
    solution = problem.solution
    factor = solution._grid_cov_factor
    index = {(int(im.observation_id), int(im.sca)): k for k, im in enumerate(problem.images)}
    row = {index[key]: r for r, key in enumerate(zip(table["EXPNUM"], table["CCDNUM"]))}
    reg_px = float(table["REG_PX"].iloc[0])
    n = len(problem.images)
    shift, scale = np.zeros((factor.shape[1],) * 2), np.zeros((n, factor.shape[1]))
    photon = np.zeros_like(shift)
    for i, image in enumerate(problem.images):
        w = problem.weights[i][problem.rows[i]]
        if not (w > 0).any():
            continue
        A, L = problem.cache[i]
        root = np.sqrt(w)
        Aw, Lw = np.asarray(A, float) * root[:, None], L[problem.rows[i]] * root[:, None]
        Q = np.linalg.qr(Lw)[0]
        AF = Aw @ factor
        AF -= Q @ (Q.T @ AF)
        static = problem._times_grid(i, solution.grid).reshape(image.image_shape)
        gy, gx = np.gradient(static)
        used = static[problem.weights[i].reshape(image.image_shape) > 0]
        host = static - np.percentile(used, 10)
        for g in (gx, gy):
            k = AF.T @ (root * reg_px * g.ravel()[problem.rows[i]])
            shift += np.outer(k, k)
        scale[i] = AF.T @ (root * host_scale * host.ravel()[problem.rows[i]])
        G = AF * (root * np.sqrt(photon_scale[i] * np.maximum(host, 0)).ravel()[problem.rows[i]])[:, None]
        photon += G.T @ G
    first = range(problem.num_dark, n)
    U = np.array([solution._first_P[i] for i in first]) @ factor
    mjd = np.array([table["MJD"].iloc[row[i]] for i in range(n)])
    out = {"registration": np.einsum("ij,jk,ik->i", U, shift, U), "photon": np.einsum("ij,jk,ik->i", U, photon, U)}
    T = U @ scale.T
    out["scale_independent"] = np.sum(T ** 2, axis=1)
    for d in days:
        out[f"scale_{d:.0f}d"] = np.einsum("ij,jk,ik->i", T, sigma_kernel(mjd, d), T)
    out["sky"] = np.sum(U ** 2, axis=1)
    return pd.DataFrame(out).assign(EXPNUM=[int(problem.images[i].observation_id) for i in first],
                                    CCDNUM=[int(problem.images[i].sca) for i in first])


def fakes(args):
    from campari.decam.fit_batch import FakeTruth as Truth
    truth = Truth(RUN / "faketruth.parquet").not_injected
    variants = args.variants.split(",")
    for name in names_of(args.names_file)[args.part::args.parts]:
        if all((args.out / v / f"{name}_{args.bands[-1]}.parquet").exists() for v in variants):
            continue
        start = time.time()
        stampset, intervals, kind = load(name, truth=truth)
        with runner.campari_config():
            reuse = Reuse(runner._load_run_one_object())
        original, runner._load_run_one_object = runner._load_run_one_object, lambda: reuse
        try:
            for variant in variants:
                fits = runner.fit_bands(stampset, list(args.bands), intervals=intervals, fit_position=True,
                                        overrides=BASE | VARIANTS[variant])
                (args.out / variant).mkdir(parents=True, exist_ok=True)
                for band, fit in fits.items():
                    if isinstance(fit, Exception):
                        print(name, band, variant, repr(fit), flush=True)
                        continue
                    base = args.out / variant / f"{name}_{band}"
                    runner.save_table(fit.table, f"{base}.parquet")
                    runner.save_covariance(fit.table, fit.flux_cov, f"{base}_cov.npz", fit.flux_cov_position,
                                           fit.flux_cov_total)
                    if args.scene and variant == "base":
                        problem = reuse.made[band][0]
                        rows = runner._image_epochs(problem, stampset.band(band))
                        common = np.array([im.get_zeropoint() for im in problem.images])
                        photon_scale = 10 ** (0.4 * (runner.COMMON_ZP - common)) / rows["gain"].astype(float)
                        exact = exact_scene(problem, fit.table, photon_scale)
                        unit = 10 ** (-0.8 * (runner.COMMON_ZP - runner.FLUXCAL_ZP))
                        columns = [c for c in exact if c not in ("EXPNUM", "CCDNUM")]
                        exact[columns] *= unit
                        (args.out / "scene").mkdir(exist_ok=True)
                        exact.to_parquet(args.out / "scene" / f"{name}_{band}.parquet")
        finally:
            runner._load_run_one_object = original
        print(name, f"{time.time() - start:.0f} s", flush=True)


def stars(args):
    """Per epoch of each star: shift (px per axis) and fractional width error that best explain the residuals of the fit
    of flux and sky at the star's position, with errors from the pixel noise."""
    rows = []
    for name in names_of(args.names_file)[args.part::args.parts]:
        stampset, intervals, _ = load(name)
        overrides = {"photometry.campari.grid_options.type": "none"}
        for band in args.bands:
            sub = stampset.band(band)
            if not len(sub):
                continue
            with runner.campari_config(overrides=overrides) as cfg:
                opt = cfg.value("photometry.campari")
                sub, _, arguments = runner._fit_arguments(sub, band, intervals, float(stampset.attrs["ra"]),
                                                          float(stampset.attrs["dec"]), opt, "star", 1)
                problem, _ = runner._load_run_one_object()(**arguments, prepare_only=True, reweightable=True)
                epochs = runner._image_epochs(problem, sub)
                solution = problem.evaluate((0.0, 0.0), 0.02)
            for i, image in enumerate(problem.images):
                if i < problem.num_dark:
                    continue
                w = problem.weights[i]
                use = w > 0
                if use.sum() < 100:
                    continue
                transient, _, _, sky = problem.components(solution, i)
                T = transient.reshape(image.image_shape)
                gy, gx = np.gradient(T)
                lap = np.zeros_like(T)
                lap[1:-1, 1:-1] = T[2:, 1:-1] + T[:-2, 1:-1] + T[1:-1, 2:] + T[1:-1, :-2] - 4 * T[1:-1, 1:-1]
                s2 = (float(epochs["fwhm_px"][i]) / 2.3548) ** 2
                photon = 10 ** (0.4 * (runner.COMMON_ZP - image.get_zeropoint())) / float(epochs["gain"][i])
                var = 1 / np.where(use, w, 1) + photon * np.maximum(transient, 0)
                X = np.column_stack([transient, np.ones(T.size), -gx.ravel(), -gy.ravel(), s2 * lap.ravel()])
                Xw = (X / np.sqrt(var)[:, None])[use]
                r = ((problem.data[i] - transient - sky) / np.sqrt(var))[use]
                cov = np.linalg.pinv(Xw.T @ Xw)
                x = cov @ (Xw.T @ r)
                centre = np.argsort(-T.ravel())[:5]
                rows.append({"name": name, "band": band, "MJD": float(epochs["mjd"][i]),
                             "AIRMASS": float(epochs["airmass"][i]), "FWHM": float(epochs["fwhm_px"][i]),
                             "snr": float(solution.flux[i - problem.num_dark] / solution.flux_sigma[i - problem.num_dark]),
                             "dx": x[2], "dy": x[3], "width": x[4], "e_dx": cov[2, 2] ** .5, "e_dy": cov[3, 3] ** .5,
                             "e_width": cov[4, 4] ** .5, "chi2_before": np.mean(r ** 2),
                             "chi2_after": np.mean((r - Xw @ x) ** 2),
                             "core_fraction": float(np.mean(((problem.data[i] - transient - sky) / T.max())[centre])),
                             "core_noise": float(np.sqrt(np.mean(var[centre]) / 5) / T.max())})
        print(name, flush=True)
    pd.DataFrame(rows).to_parquet(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("what", choices=("fakes", "stars"))
    parser.add_argument("--names-file", required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--variants", default=",".join(VARIANTS))
    parser.add_argument("--scene", action="store_true")
    parser.add_argument("--part", type=int, default=0)
    parser.add_argument("--parts", type=int, default=1)
    args = parser.parse_args()
    load.windows = fb.read_windows(WINDOWS).set_index("name")
    {"fakes": fakes, "stars": stars}[args.what](args)


if __name__ == "__main__":
    main()

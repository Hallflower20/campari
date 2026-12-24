"""Collect what the offline tests of the error model need from the pilot's fits of fakes and blank positions.

One file per band, holding one pickled dict per fit after another (see read_cache), so that no step has a whole band in
memory: the per-epoch table (all epochs, with the truth of the fake), the covariance of the fit and its position part.
For errors_offline.py and the other errors_*.py here. No supernova candidate is read.

    python errors_cache.py --out /pscratch/.../dev/errors2/cache [--fits DIR] [--names-file LIST]
"""
import argparse
import pathlib
import pickle

import numpy as np
import pandas as pd

from campari.decam import gates

REPO = pathlib.Path(__file__).resolve().parents[3]
RUN = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3")
COLUMNS = ["MJD", "NIGHT", "EXPNUM", "CCDNUM", "band", "IN_WINDOW", "ZP", "FWHM", "AIRMASS", "CHI2", "NPIX", "USED",
           "REJECT", "N_BAD", "PSF_FRAC", "SKY_FIT", "PSF_SKYERR", "HOST_FLUX", "HOST_GRAD", "HOST_PHOTERR", "DARK_FLUX",
           "FLUX_FLAG", "FLUXERR_POS", "FLUXCAL", "FLUXCALERR", "FLUXERR_FIT", "FLUXERR_SRC", "FLUXERR_HOST",
           "FLUXERR_ZP", "FLUXERR_REG", "FLUXERR_SCALE", "FLUXERR_SCENE", "REG_PX", "FLUXCALERR_RAW"]


def read_cache(path):
    """Iterate over the fits in one file of the cache."""
    with open(path, "rb") as f:
        while True:
            try:
                fit = pickle.load(f)
            except EOFError:
                return
            for key in ("flux_cov", "flux_cov_position"):
                fit[key] = fit[key].astype(float)
            yield fit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fits", type=pathlib.Path, default=RUN / "fits")
    parser.add_argument("--truth", type=pathlib.Path, default=RUN / "shards/fakes")
    parser.add_argument("--shards", type=pathlib.Path, default=RUN / "shards")
    parser.add_argument("--targets", type=pathlib.Path, default=REPO / "decam_runs/pilot_s1_c3/v2/targets_all.csv")
    parser.add_argument("--plan", type=pathlib.Path, default=REPO / "decam_runs/pilot_s1_c3/v2/fakes/fakes.parquet")
    parser.add_argument("--names-file", type=pathlib.Path)
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    targets = gates.read_targets(args.targets)
    targets = targets[targets["kind"].isin(["fake", "blank"])]
    if args.names_file:
        targets = targets[targets["name"].isin(args.names_file.read_text().split())]
    plan = pd.read_parquet(args.plan).set_index("name")
    quality_path = args.out.parent / "quality.parquet"
    if not quality_path.exists():
        everyone = gates.read_targets(args.targets)
        everyone = set(everyone.loc[everyone["kind"].isin(["fake", "blank"]), "name"])
        gates.read_epoch_quality(args.shards, everyone)[["name", "EXPNUM", "CCDNUM", "SKY_SIGMA", "ASTRMS", "PLVER"]] \
            .to_parquet(quality_path)
    quality = dict(list(pd.read_parquet(quality_path).groupby("name")))
    truth_path = args.out.parent / "truth.parquet"
    if not truth_path.exists():
        gates.read_truth(args.truth, set(plan.index)).to_parquet(truth_path)
    truth = pd.read_parquet(truth_path, columns=["name", "expnum", "ccdnum", "status", "fluxcal", "host_sb_fluxcal"])
    truth = truth[truth["name"].isin(targets["name"])]
    truth = dict(list(truth.rename(columns={"expnum": "EXPNUM", "ccdnum": "CCDNUM", "status": "truth_status",
                                            "fluxcal": "true_flux"}).groupby("name")))
    print("read truth and quality", flush=True)

    for band in args.bands:
        f, count = open(args.out / f"{band}.pkl", "wb"), 0
        for name, kind in zip(targets["name"], targets["kind"]):
            path = args.fits / f"{name}_{band}.parquet"
            cov_path = args.fits / f"{name}_{band}_cov.npz"
            if not (path.exists() and cov_path.exists()):
                continue
            table = pd.read_parquet(path)
            table = table[[c for c in COLUMNS if c in table]]
            key = ["EXPNUM", "CCDNUM"]
            table = table.merge(quality[name].drop(columns="name"), on=key, how="left")
            if kind == "fake":
                table = table.merge(truth[name].drop(columns="name"), on=key, how="left")
            else:
                table = table.assign(truth_status="zero_flux", true_flux=0.0, host_sb_fluxcal=np.nan)
            table = table.assign(name=name, kind=kind)
            with np.load(cov_path) as c:
                covs = {k: c[k].astype(np.float32) for k in ("flux_cov", "flux_cov_position")}
            info = {"position": "blanksky", "field": name.split("_")[1]}
            if kind == "fake":
                info = plan.loc[name, ["position", "field", "offset_arcsec", "offset_radii", "host_mag_r", "inject",
                                       "lightcurve", "mag_peak"]].to_dict()
            sb = gates.add_object_host_sb(table)["host_sb_obj_mag"].median() if kind == "fake" else np.inf
            pickle.dump({"name": name, "kind": kind, "band": band, "table": table, "sb": sb, **info, **covs}, f,
                        protocol=5)
            count += 1
        f.close()
        print(band, count, flush=True)


if __name__ == "__main__":
    main()

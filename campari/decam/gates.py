"""Validation gates of the DECam scene-model fits: calibration stars, blank sky and injected fakes.

    python -m campari.decam.gates --fits <dir> --targets targets.csv [--stars targets_star.csv]
        [--fake-truth <dir>] [--zpstars <dir>] [--shards <dir>] [--out-dir <dir>]
    python -m campari.decam.gates --compare label=<dir> label=<dir> ... --targets targets.csv --fake-truth <dir>
        [--plan fakes.parquet] [--shards <dir>] --out-dir <dir>

Only targets of kind "star", "blank" and "fake" are ever read. Fit files are opened by the name of such a target,
never by listing the directory, so supernova outputs in the same directory are not touched.

Gates (Brout et al. 2019, arXiv:1811.02378; Sanchez et al. 2024, arXiv:2406.05046)

1. stars         repeatability floor, offset from the catalogue, trends, pull width, outliers
2. zero flux     pulls on blank positions and on fake epochs without light
3. fakes         bias and pull width against magnitude and host surface brightness; covariance-weighted per object
4. completeness  targets attempted, fitted, flagged and failed

Diagnostics written beside the gates: where the 5-sigma star epochs come from (stars_outlier_breakdown), what
epoch-quality cuts defined without any flux selection achieve on the stars (stars_quality_cuts, with --shards), how the
outlier fraction depends on the error definition (stars_outlier_definitions), robust per-object statistics of the
zero-flux light curves (zero_flux_object_summary) and fitted epochs whose chi2 shows an artefact in the pixels
(zero_flux_bad_epochs; a single such anchor epoch offsets a whole light curve, so these fits should be redone).

Host surface brightness is one value per (object, band), the mean of the truth table's per-epoch measurements over
the epochs outside the fit window (add_object_host_sb). The per-epoch value is measured on the same pixels as the flux
of that epoch, so binning by it sorts epochs by their own noise; tables binned that way are kept as *_epoch.

--compare evaluates several fits of the same targets on the identical set of epochs (compare_variants).

Every figure of merit is written with its uncertainty (bootstrap over objects) and a verdict:

    fail               |value - nominal| - 2 sigma > target
    pass               |value - nominal| <= target and sigma <= target / 2
    insufficient data  otherwise, or fewer than MIN_OBJECTS objects

Fractions of outliers use the two-sided 95 per cent Clopper-Pearson interval instead: fail if the lower limit is above
the target, pass if the upper limit is below it. "info" marks numbers without a target.

Conventions: FLUXCAL has zeropoint 27.5 in the natural system of the exposure. A bias is a fraction of the true flux
expressed in mmag (x 1085.7), positive when the fit is too bright. A catalogue offset is a magnitude difference,
fit - catalogue, positive when the fit is too faint.
"""

import argparse
import json
import pathlib
from dataclasses import dataclass, field

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import beta

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BANDS = ("g", "r", "i", "z")
KINDS = ("star", "blank", "fake")
FLUXCAL_ZP = 27.5
MMAG = 2500.0 / np.log(10)          # mmag per unit fractional flux (1085.7)
MADN = 1.482602                     # median |z| of a unit normal is 1 / MADN
CLIP = 5.0                          # outlier threshold in sigma
MIN_OBJECTS = 5
MIN_STAR_EPOCHS = 3

TARGET_FLOOR = 6.0                  # mmag, bright stars (DES)
TARGET_OFFSET = 2.0                 # mmag
TARGET_BIAS = 3.0                   # mmag, fakes of 19-24 mag (DES)
TARGET_PULL = 0.1                   # |pull width - 1| and |mean pull|; our tolerance, the papers say "near 1"
TARGET_OUTLIERS = 2e-4              # DES: 0.02 per cent
BRIGHT_STAR_MAG = 18.5
STAR_MAG_EDGES = np.arange(17.0, 22.01, 0.5)
FAKE_MAG_EDGES = np.arange(19.0, 25.01, 1.0)
GATE_MAG = (19.0, 24.0)
SB_EDGES = np.arange(20.0, 27.01, 1.0)   # mag / arcsec^2
FAINT_HOST = 24.0

FIT_COLUMNS = ("MJD", "NIGHT", "EXPNUM", "CCDNUM", "DETPOS", "band", "IN_WINDOW", "ZP", "EZP", "FWHM", "AIRMASS",
               "SKY_FIT", "CHI2", "NPIX", "PSF_FRAC", "FLUX_FLAG", "FLUXCAL", "FLUXCALERR", "FLUXERR_FIT",
               "FLUXERR_SRC", "FLUXERR_HOST", "FLUXERR_ZP")
TRUTH_USED = ("name", "expnum", "ccdnum", "inject", "status", "core_masked", "fluxcal", "fluxcal_cat", "donor_id",
              "host_sb_fluxcal", "host_sb_mag")
CCD_SHAPE = (2048, 4096)            # x, y pixels of a DECam CCD
# Expected chi2/pixel of a point source when the fit weights hold sky noise only: 1 + CHI2_SOURCE (SRC/FIT)^2
# (photon noise) + CHI2_MODEL (flux/FIT)^2 (PSF model error). Fitted to the S1+C3 smoke-run stars.
CHI2_SOURCE, CHI2_MODEL = 0.079, 2.4e-6
BAD_EPOCH_CHI2 = 10.0               # chi2/pixel of a sky-dominated target that marks an artefact
STAR_POSITION_TOLERANCE = 0.1       # arcsec between the forced and the Gaia position
HOST_APERTURE_PIXELS = np.pi * (1.3 / 0.263) ** 2     # aperture of the truth's host surface brightness
# DES error scale / zero-flux pull RMS against host surface brightness, read by eye from published figures.
DES_BROUT_2019 = {20.5: "3.5-4.5", 22.5: "2-3", 24.5: "1.3-1.5", 26.5: "1.1-1.25"}     # arXiv:1811.02378, Fig. 5
DES_SANCHEZ_2024_I = {21.0: "2.8", 22.0: "1.6", 26.0: "1.0"}                             # arXiv:2406.05046, Fig. 3
VARIANT_COVERAGE = 0.99             # a variant with fewer of the reference's fits is left out of a comparison
QUALITY_COLUMNS = ("SKY_SIGMA", "EXPTIME", "SKY_LEVEL", "ASTRMS", "ZP_ERR", "ZP_NSTAR", "ZP_SCATTER", "PLVER", "XC", "YC")
# An epoch is removed if any condition holds. None of them uses the flux of the target except through CHI2_RATIO,
# which compares the goodness of fit with what that flux predicts.
RECOMMENDED_CUT = (("ZP_SCATTER", ">", 0.04), ("ZP_ERR", ">", 0.005), ("FWHM", ">", 10.45), ("CHI2_RATIO", ">", 3.0))
DEFAULT_CUTS = {
    "none": (),
    "ZP residual scatter > 0.04 mag": (("ZP_SCATTER", ">", 0.04),),
    "zeropoint stars < 30": (("ZP_NSTAR", "<", 30),),
    "zeropoint error > 0.005 mag": (("ZP_ERR", ">", 0.005),),
    "seeing > 10.45 pixel (2.75 arcsec)": (("FWHM", ">", 10.45),),
    "registration RMS > 0.08 arcsec": (("ASTRMS", ">", 0.08),),
    "usable PSF fraction < 0.95": (("PSF_FRAC", "<", 0.95),),
    "within 100 pixel of a CCD edge": (("EDGE_PX", "<", 100),),
    "exposure < 15 s": (("EXPTIME", "<", 15),),
    "chi2 ratio > 3": (("CHI2_RATIO", ">", 3.0),),
    "chi2 ratio > 5": (("CHI2_RATIO", ">", 5.0),),
    "recommended": RECOMMENDED_CUT,
}
BREAKDOWN = {"name": None, "EXPNUM": None, "DETPOS": None, "band": None, "season": None, "PLVER": None,
             "sign": None,
             "mag_cat": (0, 18.5, 20, 30), "FWHM": (0, 3, 4, 5, 6, 8, 10.45, 100), "EXPTIME": (0, 15, 100, 200, 1e4),
             "ZP_SCATTER": (0, 0.012, 0.02, 0.04, 9), "ZP_NSTAR": (0, 30, 50, 70, 1e4),
             "ZP_ERR": (0, 0.002, 0.005, 9), "ASTRMS": (0, 0.02, 0.05, 0.08, 9),
             "SKY_LEVEL": (-1e9, 500, 1000, 3000, 5000, 1e9), "PSF_FRAC": (0, 0.95, 0.99, 0.999, 2),
             "EDGE_PX": (-1e9, 100, 200, 500, 1e9), "CHI2_RATIO": (0, 1.5, 3, 5, 10, 1e12),
             "POS_OFFSET": (-1, 0.02, 0.05, 0.1, 0.2, 1e9)}
TRENDS = (("FWHM", "FWHM (pixel)"), ("AIRMASS", "airmass"), ("CCDNUM", "CCD number"), ("x", "CCD x (pixel)"),
          ("y", "CCD y (pixel)"), ("season", "observing season (start year)"),
          ("SKY_FIT", "fitted sky offset (ADU/pixel)"))


@dataclass
class Data:
    """What the loader assembles. records holds one row per fitted epoch of a star, blank or fake."""

    targets: pd.DataFrame
    records: pd.DataFrame
    status: pd.DataFrame
    covariances: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)


# ----------------------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------------------
def read_targets(paths, stars=None):
    """name, kind (star, blank, fake) and, for stars, catalogue magnitudes and default_use."""
    paths = [paths] if isinstance(paths, (str, pathlib.Path)) else list(paths)
    table = pd.concat([pd.read_csv(p, usecols=["name", "kind"], dtype=str) for p in paths], ignore_index=True)
    if stars is not None:
        wanted = {"name", "kind", "fgcm_id", "default_use", *(f"mag_{b}" for b in BANDS),
                  *(f"magerr_{b}" for b in BANDS), "ra", "dec", "gaia_ra", "gaia_dec", "gaia_ref_epoch", "pmra",
                  "pmdec"}
        cat = pd.read_csv(stars, usecols=lambda c: c in wanted, dtype={"name": str, "fgcm_id": str, "kind": str})
        if "kind" not in cat:
            cat["kind"] = "star"
        cat = cat[cat["kind"] == "star"]
        extra = cat.loc[~cat["name"].isin(table["name"]), ["name", "kind"]]
        table = pd.concat([table, extra], ignore_index=True)
    table = table[table["kind"].isin(KINDS)].drop_duplicates("name").reset_index(drop=True)
    if stars is not None:
        table = table.merge(cat.drop(columns="kind").drop_duplicates("name"), on="name", how="left")
    if "default_use" not in table:
        table["default_use"] = True
    table["default_use"] = [str(v).strip().lower() not in ("false", "0") for v in table["default_use"]]
    return table


def read_fits(fits_dir, targets, bands=BANDS):
    """Per-epoch tables, covariances and fit status of the listed targets.

    The layout is that of campari.decam.fit_batch: <name>_<band>.parquet, _cov.npz and .json.
    """
    fits_dir = pathlib.Path(fits_dir)
    if not fits_dir.is_dir():
        raise FileNotFoundError(f"No fits directory {fits_dir}")
    frames, status, covariances = [], [], {}
    for name, kind in zip(targets["name"], targets["kind"]):
        for band in bands:
            base = f"{name}_{band}"
            table_path, marker_path = fits_dir / f"{base}.parquet", fits_dir / f"{base}.json"
            state, message = "not_run", ""
            if marker_path.exists():
                try:
                    marker = json.loads(marker_path.read_text())
                    state, message = str(marker.get("status", "failed")), str(marker.get("message", ""))
                except json.JSONDecodeError:
                    state, message = "failed", "unreadable marker"
            elif table_path.exists():
                state = "done"
            if state == "done" and not table_path.exists():
                state, message = "failed", "marker says done but there is no table"
            if state == "done":
                table = pd.read_parquet(table_path, columns=list(FIT_COLUMNS))
                table.insert(0, "name", name)
                table.insert(1, "kind", kind)
                table["band"] = band
                frames.append(table)
                cov_path = fits_dir / f"{base}_cov.npz"
                if cov_path.exists():
                    with np.load(cov_path) as f:
                        covariances[(name, band)] = {k: f[k] for k in ("flux_cov", "flux_cov_total", "expnum",
                                                                       "ccdnum") if k in f.files}
            status.append((name, kind, band, state, message))
    records = (pd.concat(frames, ignore_index=True) if frames
               else pd.DataFrame(columns=["name", "kind", *FIT_COLUMNS]))
    status = pd.DataFrame(status, columns=["name", "kind", "band", "status", "message"])
    return records, status, covariances


def read_truth(directory, names):
    """Rows of the named fakes from every faketruth_<expnum>.parquet below a directory."""
    paths = sorted(pathlib.Path(directory).rglob("faketruth_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No faketruth_*.parquet below {directory}")
    parts = []
    for path in paths:
        part = pd.read_parquet(path, columns=list(TRUTH_USED))
        parts.append(part[part["name"].isin(names)])
    truth = pd.concat(parts, ignore_index=True)
    key = ["name", "expnum", "ccdnum"]
    if truth.duplicated(key).any():
        n = int(truth.duplicated(key).sum())
        raise ValueError(f"{n} truth rows repeat a (fake, exposure, CCD); point --fake-truth at one staging run")
    return truth


def read_zpstars(directory):
    """Gray term and position of the calibration stars of every exposure."""
    paths = sorted(pathlib.Path(directory).rglob("zpstars_*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No zpstars_*.parquet below {directory}")
    columns = ["survey", "ref_id", "expnum", "detpos", "gi", "gray_term", "x", "y"]
    return pd.concat([pd.read_parquet(p, columns=columns) for p in paths], ignore_index=True)


def read_epoch_quality(directory, names):
    """Per (target, exposure, CCD) observing conditions of the named targets, from the exposure shards.

    Reads /epochs and the per-CCD ledger attribute of every shard_<expnum>.h5 below a directory; no pixels.
    """
    import h5py

    paths = sorted(pathlib.Path(directory).rglob("shard_*.h5"))
    if not paths:
        raise FileNotFoundError(f"No shard_*.h5 below {directory}")
    wanted = np.array(sorted(n.encode() for n in names))
    parts = []
    for path in paths:
        with h5py.File(path, "r") as f:
            epochs = f["epochs"][()]
            ledger = json.loads(f.attrs.get("ledger", "{}")).get("ccds", {})
        epochs = epochs[np.isin(epochs["name"], wanted)]
        if not len(epochs):
            continue
        ccd = [ledger.get(d.decode(), {}) for d in epochs["detpos"]]
        parts.append(pd.DataFrame({
            "name": np.char.decode(epochs["name"]), "EXPNUM": epochs["expnum"].astype(int),
            "CCDNUM": epochs["ccdnum"].astype(int), "SKY_SIGMA": epochs["sky_sigma"].astype(float),
            "EXPTIME": epochs["exptime"].astype(float),
            "SKY_LEVEL": epochs["sky_level"].astype(float), "ASTRMS": epochs["astrms"].astype(float),
            "ZP_ERR": epochs["zp_err"].astype(float), "ZP_NSTAR": epochs["zp_nstar"].astype(float),
            "ZP_SCATTER": [float(c.get("zp_scatter", np.nan)) for c in ccd],
            "PLVER": np.char.decode(epochs["plver"]), "XC": epochs["xc"].astype(float),
            "YC": epochs["yc"].astype(float)}))
    if not parts:
        return pd.DataFrame(columns=["name", "EXPNUM", "CCDNUM", *QUALITY_COLUMNS])
    return pd.concat(parts, ignore_index=True).drop_duplicates(["name", "EXPNUM", "CCDNUM"])


def position_offset(records):
    """Distance (arcsec) between the forced position of a star and its Gaia position at the date of each epoch.

    NaN for targets without a Gaia counterpart. The forced position is the ra, dec of the star list.
    """
    needed = ["ra", "dec", "gaia_ra", "gaia_dec", "gaia_ref_epoch", "pmra", "pmdec"]
    if not set(needed) <= set(records.columns):
        return np.full(len(records), np.nan)
    v = {c: pd.to_numeric(records[c], errors="coerce").to_numpy(float) for c in needed}
    years = 2000.0 + (records["MJD"].to_numpy(float) - 51544.5) / 365.25 - v["gaia_ref_epoch"]
    east = ((v["gaia_ra"] - v["ra"]) * 3600 * np.cos(np.radians(v["dec"]))
            + np.nan_to_num(v["pmra"]) / 1000 * np.nan_to_num(years))
    north = (v["gaia_dec"] - v["dec"]) * 3600 + np.nan_to_num(v["pmdec"]) / 1000 * np.nan_to_num(years)
    return np.hypot(east, north)


def add_quality(records, quality=None):
    """Columns that epoch-quality cuts act on: chi2 per pixel and its ratio to expectation, and shard metadata."""
    out = records.copy()
    if quality is not None:
        out = out.drop(columns=[c for c in QUALITY_COLUMNS if c in out])
        out = out.merge(quality, on=["name", "EXPNUM", "CCDNUM"], how="left")
    for column in QUALITY_COLUMNS:
        if column not in out:
            out[column] = np.nan
    with np.errstate(invalid="ignore", divide="ignore"):
        fit = out["FLUXERR_FIT"].to_numpy(float)
        flux = np.clip(np.nan_to_num(out["FLUXCAL"].to_numpy(float)), 0, None)
        source = np.nan_to_num((out["FLUXERR_SRC"].to_numpy(float) / fit) ** 2)
        model = np.nan_to_num((flux / fit) ** 2)
        out["CHI2_DOF"] = out["CHI2"].to_numpy(float) / out["NPIX"].to_numpy(float)
        out["CHI2_RATIO"] = out["CHI2_DOF"] / (1 + CHI2_SOURCE * source + CHI2_MODEL * model)
    x, y = out["XC"].to_numpy(float), out["YC"].to_numpy(float)
    out["EDGE_PX"] = np.minimum.reduce([x, CCD_SHAPE[0] - 1 - x, y, CCD_SHAPE[1] - 1 - y])
    out["POS_OFFSET"] = position_offset(out)
    return out


def add_object_host_sb(records):
    """One host surface brightness per (object, band), from epochs that do not enter the flux being binned.

    The value is the inverse-variance mean of the per-epoch host_sb_fluxcal over the epochs outside the fit window
    (no supernova flux is fitted there, and they are never binned). An object without such epochs gets, for each epoch,
    the mean of its other epochs. Epoch noise is the aperture noise expected from SKY_SIGMA and ZP (from the shards),
    or equal weights without them; values more than 10 times that noise from the median are artefacts and left out.

    Adds host_sb_obj_fluxcal (FLUXCAL per arcsec^2), host_sb_obj_err (from the weighted scatter of the epochs used),
    host_sb_obj_mag (inf for a measurement that is zero or negative, NaN without a measurement) and host_sb_obj_n.
    """
    out = records.copy()
    value = out["host_sb_fluxcal"].to_numpy(float)
    key = [out["name"].to_numpy(), out["band"].to_numpy()]
    codes = pd.Series(np.arange(len(out))).groupby(key, sort=False).ngroup().to_numpy()
    n_groups = codes.max() + 1 if len(codes) else 0

    noise = np.full(len(out), np.nan)
    if "SKY_SIGMA" in out:
        scale = 10 ** (-0.4 * (out["ZP"].to_numpy(float) - FLUXCAL_ZP))
        noise = (out["SKY_SIGMA"].to_numpy(float) * scale * np.sqrt(HOST_APERTURE_PIXELS)
                 / (HOST_APERTURE_PIXELS * 0.263 ** 2))
    median = pd.Series(value).groupby(codes).transform("median").to_numpy()
    mad = MADN * pd.Series(np.abs(value - median)).groupby(codes).transform("median").to_numpy()
    known = np.isfinite(noise) & (noise > 0)
    with np.errstate(invalid="ignore"):
        good = np.isfinite(value) & (np.abs(value - median) <= 10 * np.where(known, noise, np.maximum(mad, 1e-9)))
        weight = np.where(good, np.where(known, 1 / np.where(known, noise, 1.0) ** 2, 1.0), 0.0)
    x = np.where(good, value, 0.0)

    def total(w):
        return np.bincount(codes, w, n_groups)[codes]

    dark = weight * ~out["IN_WINDOW"].to_numpy(bool)
    has_dark = total(dark) > 0
    w = np.where(has_dark, dark, weight)
    own = np.where(has_dark, 0.0, weight)          # leave the epoch itself out of the fallback
    with np.errstate(invalid="ignore", divide="ignore"):
        norm = total(w) - own
        norm = np.where(norm > 1e-12 * total(w), norm, np.nan)
        mean = (total(w * x) - own * x) / norm
        spread = total(w ** 2 * x ** 2) - 2 * mean * total(w ** 2 * x) + mean ** 2 * total(w ** 2)
        spread = spread - (own * (x - mean)) ** 2
        count = total((w > 0).astype(float)) - (own > 0)
        error = np.sqrt(np.clip(spread, 0, None) * count / np.maximum(count - 1, 1)) / norm
        mag = np.where(mean > 0, FLUXCAL_ZP - 2.5 * np.log10(np.where(mean > 0, mean, 1.0)),
                       np.where(np.isfinite(mean), np.inf, np.nan))
    out["host_sb_obj_fluxcal"], out["host_sb_obj_mag"] = mean, mag
    out["host_sb_obj_err"] = np.where(count > 1, error, np.nan)
    out["host_sb_obj_n"] = count
    return out


def add_gray_terms(records, zpstars):
    """gray_term, x, y of each star epoch; gray_source says where the gray term came from.

    exact   the star is in the zeropoint table of that exposure and CCD
    colour  linear fit of gray term against g - i over the standards of that exposure and CCD
    none    neither
    """
    out = records.assign(gray_term=np.nan, x=np.nan, y=np.nan, gray_source="none")
    star = (out["kind"] == "star").to_numpy()
    if zpstars is None or not star.any():
        return out
    if "fgcm_id" not in out:
        out["fgcm_id"] = ""
    zp = zpstars[zpstars["survey"].astype(str).str.startswith("DES")].copy()
    zp["ref_id"] = zp["ref_id"].astype(str)
    index = out.index[star]
    keys = out.loc[index, ["fgcm_id", "EXPNUM", "DETPOS"]].rename(columns={"EXPNUM": "expnum", "DETPOS": "detpos"})
    keys["ref_id"] = keys.pop("fgcm_id").astype(str)
    exact = zp.drop_duplicates(["ref_id", "expnum", "detpos"])
    found = keys.merge(exact[["ref_id", "expnum", "detpos", "gray_term", "x", "y"]], how="left",
                       on=["ref_id", "expnum", "detpos"])
    for column in ("gray_term", "x", "y"):
        out.loc[index, column] = found[column].to_numpy()
    out.loc[index[found["gray_term"].notna().to_numpy()], "gray_source"] = "exact"

    missing = index[found["gray_term"].isna().to_numpy()]
    if len(missing) and {"mag_g", "mag_i"} <= set(out.columns):
        groups = {key: g for key, g in zp.groupby(["expnum", "detpos"])}
        for key, rows in out.loc[missing].groupby(["EXPNUM", "DETPOS"]):
            ref = groups.get(key)
            if ref is None:
                continue
            ref = ref[np.isfinite(ref["gi"]) & np.isfinite(ref["gray_term"])]
            if len(ref) < 10:
                continue
            slope, level = np.polyfit(ref["gi"], ref["gray_term"], 1)
            term = level + slope * (rows["mag_g"] - rows["mag_i"])
            out.loc[rows.index, "gray_term"] = term
            out.loc[rows.index[term.notna()], "gray_source"] = "colour"
    return out


def assemble(records, targets, truth=None, zpstars=None):
    """Join fit rows with the target list, the fake truth and the zeropoint-star tables."""
    notes = []
    extra = [c for c in targets.columns if c not in ("kind",)]
    records = records.merge(targets[extra], on="name", how="left")
    records["mag_cat"] = np.nan
    records["magerr_cat"] = np.nan
    for band in BANDS:
        sel = records["band"] == band
        if f"mag_{band}" in records:
            records.loc[sel, "mag_cat"] = records.loc[sel, f"mag_{band}"]
        if f"magerr_{band}" in records:
            records.loc[sel, "magerr_cat"] = records.loc[sel, f"magerr_{band}"]

    if truth is not None:
        truth = truth.rename(columns={"expnum": "EXPNUM", "ccdnum": "CCDNUM", "status": "truth_status",
                                      "fluxcal": "true_flux", "fluxcal_cat": "true_flux_cat"})
        records = records.merge(truth, on=["name", "EXPNUM", "CCDNUM"], how="left")
    else:
        for column in ("inject", "truth_status", "donor_id"):
            records[column] = None
        for column in ("core_masked", "true_flux", "true_flux_cat", "host_sb_fluxcal", "host_sb_mag"):
            records[column] = np.nan

    fake = records["kind"] == "fake"
    unmatched = fake & records["truth_status"].isna()
    if unmatched.any():
        notes.append(f"{int(unmatched.sum())} fitted fake epochs have no truth row and are not used")
    dropped = fake & records["truth_status"].isin(["no_donor", "no_zeropoint"])
    if dropped.any():
        notes.append(f"{int(dropped.sum())} fake epochs with status no_donor or no_zeropoint dropped")
        records = records[~dropped]
    lit = records["kind"].eq("fake") & records["truth_status"].isin(["injected", "masked"])
    outside = lit & ~records["IN_WINDOW"].astype(bool)
    if outside.any():
        notes.append(f"WARNING: {int(outside.sum())} fake epochs with light lie outside the fit window")

    records = add_gray_terms(records.reset_index(drop=True), zpstars)
    star = records["kind"] == "star"
    if star.any():
        counts = records.loc[star, "gray_source"].value_counts().to_dict()
        notes.append(f"gray term of star epochs: {counts}")
    return records, notes


def load(fits_dir, targets, stars=None, fake_truth=None, zpstars=None, bands=BANDS, shards=None):
    """Everything the gates need. targets and stars are csv paths; fake_truth, zpstars and shards directories."""
    table = read_targets(targets, stars)
    records, status, covariances = read_fits(fits_dir, table, bands)
    truth = None
    if fake_truth is not None:
        truth = read_truth(fake_truth, set(table.loc[table["kind"] == "fake", "name"]))
    zp = read_zpstars(zpstars) if zpstars is not None else None
    records, notes = assemble(records, table, truth, zp)
    quality = read_epoch_quality(shards, set(records["name"])) if shards is not None else None
    records = add_object_host_sb(add_quality(records, quality))
    if truth is not None:
        counts = truth["status"].value_counts().to_dict()
        notes.append(f"truth status counts (all rows of the listed fakes): {counts}")
    return Data(table, records, status, covariances, notes)


# ----------------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------------
def usable(records):
    """Epochs with an identified flux and a finite positive error."""
    flux, error = records["FLUXCAL"].to_numpy(float), records["FLUXCALERR"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        return (records["IN_WINDOW"].to_numpy(bool) & np.isfinite(flux) & np.isfinite(error) & (error > 0)
                & ~(records["FLUX_FLAG"].to_numpy(float) > 0))


def bootstrap(objects, statistic, n_boot=200, seed=0):
    """Standard error of statistic(row indices) when whole objects are resampled. NaN below two objects."""
    codes = pd.factorize(np.asarray(objects))[0]
    n = codes.max() + 1 if len(codes) else 0
    if n < 2:
        return np.nan
    rows = np.split(np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    values = [statistic(np.concatenate([rows[k] for k in rng.integers(0, n, n)])) for _ in range(n_boot)]
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    return float(values.std(ddof=1)) if len(values) > 1 else np.nan


def verdict(value, error, target, n_objects, nominal=0.0):
    if n_objects < MIN_OBJECTS or not np.isfinite(value) or not np.isfinite(error):
        return "insufficient data"
    off = abs(value - nominal)
    if off - 2 * error > target:
        return "fail"
    return "pass" if off <= target and error <= target / 2 else "insufficient data"


def fraction_verdict(k, n, target, n_objects):
    """Clopper-Pearson interval of k of n, and the verdict against an upper limit."""
    low = beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    high = beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    if n_objects < MIN_OBJECTS or n == 0:
        status = "insufficient data"
    else:
        status = "fail" if low > target else "pass" if high <= target else "insufficient data"
    return float(low), float(high), status


def gate_line(gate, quantity, value, error, target, status, n=0, n_objects=0, unit=""):
    return {"gate": gate, "quantity": quantity, "value": value, "error": error, "target": target, "unit": unit,
            "status": status, "n": int(n), "n_objects": int(n_objects)}


def pull_summary(z, objects, n_boot=200, seed=0):
    """Mean, RMS and robust width of pulls. Mean and RMS leave out |z| >= CLIP, which are counted separately."""
    z = np.asarray(z, float)
    objects = np.asarray(objects)
    keep = np.abs(z) < CLIP

    def clipped(i, function):
        v = z[i][keep[i]]
        return function(v) if len(v) else np.nan

    stats = {"mean": np.mean, "rms": lambda v: np.sqrt(np.mean(v ** 2))}
    every = np.arange(len(z))
    out = {"n": len(z), "n_objects": len(np.unique(objects)), "n_outliers": int((~keep).sum()),
           "rms_unclipped": float(np.sqrt(np.mean(z ** 2))) if len(z) else np.nan}
    for name, function in stats.items():
        out[name] = float(clipped(every, function))
        out[f"{name}_err"] = bootstrap(objects, lambda i: clipped(i, function), n_boot, seed)
    out["width"] = float(MADN * np.median(np.abs(z))) if len(z) else np.nan
    out["width_err"] = bootstrap(objects, lambda i: MADN * np.median(np.abs(z[i])), n_boot, seed)
    return out


def error_at_flux(records, flux, group):
    """Total variance with the source term evaluated at a reference flux instead of the fitted one.

    The source photon variance grows with flux, so weights built from the fitted flux favour downward fluctuations.
    Every other term of FLUXCALERR is kept as it is, those of the error model and of a fitted position included.
    group : labels sharing one source-variance-per-flux constant (object and band)
    """
    fitted = records["FLUXCAL"].to_numpy(float)
    src = records["FLUXERR_SRC"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(fitted > 0, src ** 2 / fitted, np.nan)
    k = pd.Series(k).groupby(np.asarray(group)).transform("median").fillna(0.0).to_numpy()
    # An undetermined flux has an infinite FLUXCALERR and a rejected epoch none; both stay so.
    fixed = records["FLUXCALERR"].to_numpy(float) ** 2 - np.nan_to_num(src) ** 2
    return fixed + k * np.clip(np.asarray(flux, float), 0, None)


# ----------------------------------------------------------------------------------------------------
# Gate 1: stars treated as supernovae
# ----------------------------------------------------------------------------------------------------
def _star_residuals(flux, variance, group, n_groups, floor, median=None):
    """Fractional residuals from each star's weighted mean and their pulls, for an added floor (fraction).

    flux and variance are divided by the star's median flux beforehand.
    """
    v = variance + floor ** 2
    if median is None:
        median = _group_median(flux, group)
    used = np.abs(flux - median[group]) < CLIP * np.sqrt(v)
    weight = np.where(used, 1 / v, 0.0)
    total = np.bincount(group, weight, n_groups)
    # A star with every epoch clipped falls back to plain weights.
    empty = total[group] == 0
    weight = np.where(empty, 1 / v, weight)
    total = np.bincount(group, weight, n_groups)
    mean = np.bincount(group, weight * flux, n_groups) / total
    residual = flux / mean[group] - 1
    # Variance of a residual from a mean that it does, or does not, enter.
    spread = np.where(weight > 0, v - 1 / total[group], v + 1 / total[group])
    with np.errstate(invalid="ignore", divide="ignore"):
        pull = (flux - mean[group]) / np.sqrt(spread)
    return residual, pull, mean


def _group_median(values, group):
    return pd.Series(values).groupby(group).median().to_numpy()


def solve_floor(flux, variance, group, n_groups):
    """Smallest added scatter (fraction of the flux) that brings the robust pull width to 1. 0 if already <= 1."""
    def width(s):
        pull = _star_residuals(flux, variance, group, n_groups, s, median)[1]
        return MADN * np.median(np.abs(pull[np.isfinite(pull)]))

    if len(flux) == 0:
        return np.nan
    median = _group_median(flux, group)          # the same for every trial floor
    if width(0.0) <= 1:
        return 0.0
    low, high = 0.0, 1.0
    if width(high) > 1:
        return np.nan
    for _ in range(24):
        mid = 0.5 * (low + high)
        low, high = (mid, high) if width(mid) > 1 else (low, mid)
    return 0.5 * (low + high)


def _floor_with_error(sel, n_boot, seed):
    """(floor, error) in mmag for a set of star epochs; stars are resampled, each draw counting as its own star."""
    if len(sel) == 0:
        return np.nan, np.nan
    flux, variance = sel["f"].to_numpy(), sel["v"].to_numpy()
    codes = pd.factorize(sel["name"])[0]
    n = codes.max() + 1
    value = solve_floor(flux, variance, codes, n)
    rows = [np.flatnonzero(codes == k) for k in range(n)]
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(n_boot if n > 1 else 0):
        pick = rng.integers(0, n, n)
        index = np.concatenate([rows[k] for k in pick])
        group = np.repeat(np.arange(n), [len(rows[k]) for k in pick])
        draws.append(solve_floor(flux[index], variance[index], group, n))
    draws = np.asarray(draws, float)
    draws = draws[np.isfinite(draws)]
    return MMAG * value, MMAG * float(draws.std(ddof=1)) if len(draws) > 1 else np.nan


def _clipped_mean(values, sigma=3.0):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    for _ in range(3):
        if len(v) < 3:
            break
        centre, width = np.median(v), MADN * np.median(np.abs(v - np.median(v)))
        keep = np.abs(v - centre) <= sigma * width
        if width == 0 or keep.all():
            break
        v = v[keep]
    return float(v.mean()) if len(v) else np.nan


def _trend(epochs, column, n_bins, n_boot, seed):
    """Median residual in bins of a column, with errors from resampling stars."""
    values = epochs[column].to_numpy(float)
    finite = np.isfinite(values)
    if not finite.any():
        return []
    unique = np.unique(values[finite])
    if column in ("CCDNUM", "season") or len(unique) <= n_bins:
        index = np.searchsorted(unique, values)
        labels = range(len(unique))
    else:
        edges = np.unique(np.quantile(values[finite], np.linspace(0, 1, n_bins + 1)))
        index = np.clip(np.searchsorted(edges, values, side="right") - 1, 0, len(edges) - 2)
        labels = range(len(edges) - 1)
    rows = []
    for k in labels:
        sel = finite & (index == k)
        if not sel.any():
            continue
        r = epochs["resid_mmag"].to_numpy()[sel]
        rows.append({"variable": column, "x": float(np.median(values[sel])), "median_mmag": float(np.median(r)),
                     "err_mmag": bootstrap(epochs["name"].to_numpy()[sel], lambda i: np.median(r[i]), n_boot, seed),
                     "n": int(sel.sum()), "n_objects": int(epochs.loc[sel, "name"].nunique())})
    return rows


def gate_stars(records, n_boot=200, seed=0):
    """Gate 1. Returns dict of tables: star, floor, offset, trend, pull, epochs, and the gate lines."""
    sel = records[(records["kind"] == "star") & records["default_use"].astype(bool) & usable(records)].copy()
    sel = sel[sel.groupby(["name", "band"])["FLUXCAL"].transform("size") >= MIN_STAR_EPOCHS]
    lines, star_rows, floor_rows, offset_rows, trend_rows, pull_rows, epoch_parts = [], [], [], [], [], [], []
    for band in BANDS:
        b = sel[sel["band"] == band].reset_index(drop=True)
        if len(b):
            median = b.groupby("name")["FLUXCAL"].transform("median")
            b = b[median > 0].reset_index(drop=True)
        if not len(b):
            continue
        median = b.groupby("name")["FLUXCAL"].transform("median").to_numpy()
        b["f"] = b["FLUXCAL"] / median
        b["v"] = error_at_flux(b, median, b["name"]) / median ** 2
        codes, names = pd.factorize(b["name"])
        mag = b.groupby("name")["mag_cat"].first().reindex(names).to_numpy(float)

        # Repeatability floor against magnitude.
        star_mag = b["mag_cat"].to_numpy(float)
        groups = [("bright", star_mag < BRIGHT_STAR_MAG), ("all", np.ones(len(b), bool))]
        groups += [(f"{lo:.1f}-{hi:.1f}", (star_mag >= lo) & (star_mag < hi))
                   for lo, hi in zip(STAR_MAG_EDGES[:-1], STAR_MAG_EDGES[1:])]
        floor_of = np.full(len(b), np.nan)
        for label, use in groups:
            if not use.any():
                continue
            value, error = _floor_with_error(b[use], n_boot, seed)
            n_star = int(b.loc[use, "name"].nunique())
            floor_rows.append({"band": band, "bin": label, "mag": float(np.nanmedian(star_mag[use]))
                               if np.isfinite(star_mag[use]).any() else np.nan,
                               "floor_mmag": value, "floor_err_mmag": error, "n": int(use.sum()),
                               "n_objects": n_star})
            if label == "all":
                floor_of[np.isnan(floor_of)] = value
            elif label != "bright":
                floor_of[use] = value
            if label == "bright":
                lines.append(gate_line("stars", f"{band} repeatability floor, mag < {BRIGHT_STAR_MAG}", value,
                                       error, TARGET_FLOOR, verdict(value, error, TARGET_FLOOR, n_star),
                                       use.sum(), n_star, "mmag"))
        if not any(r["band"] == band and r["bin"] == "bright" for r in floor_rows):
            lines.append(gate_line("stars", f"{band} repeatability floor, mag < {BRIGHT_STAR_MAG}", np.nan, np.nan,
                                   TARGET_FLOOR, "insufficient data", unit="mmag"))

        # Per-epoch residuals and pulls, with the floor of each star's magnitude bin.
        floor_frac = np.nan_to_num(floor_of) / MMAG
        residual, pull, mean = _star_residuals(b["f"].to_numpy(), b["v"].to_numpy(), codes, len(names), floor_frac)
        b["resid_mmag"], b["pull"] = MMAG * residual, pull
        stat_pull = _star_residuals(b["f"].to_numpy(), b["v"].to_numpy(), codes, len(names), 0.0)[1]
        b["pull_stat"] = stat_pull
        b["season"] = _season(b["MJD"])

        # Per star: scatter, floor and mean magnitude on the catalogue system.
        std = b["FLUXCAL"] * 10 ** (-0.4 * b["gray_term"])
        weight = 1 / (b["v"] * median ** 2 + (floor_frac * median) ** 2)
        for k, name in enumerate(names):
            one = codes == k
            r = residual[one]
            group = np.zeros(one.sum(), int)
            s = solve_floor(b["f"].to_numpy()[one], b["v"].to_numpy()[one], group, 1)
            with_term = one & np.isfinite(std.to_numpy())
            offset = np.nan
            if with_term.any():
                clean = with_term & (np.abs(np.nan_to_num(pull)) < CLIP)
                clean = clean if clean.any() else with_term
                average = np.average(std[clean], weights=weight[clean])
                if average > 0:
                    offset = 1000 * (FLUXCAL_ZP - 2.5 * np.log10(average) - mag[k])
            star_rows.append({"name": name, "band": band, "mag_cat": mag[k], "n": int(one.sum()),
                              "n_with_gray_term": int(with_term.sum()),
                              "scatter_mmag": float(MMAG * MADN * np.median(np.abs(r - np.median(r)))),
                              "floor_mmag": MMAG * s,
                              "median_stat_mmag": float(MMAG * np.median(np.sqrt(b["v"].to_numpy()[one]))),
                              "offset_mmag": offset})

        # Offset from the catalogue.
        stars = pd.DataFrame([r for r in star_rows if r["band"] == band])
        have_terms = b["gray_term"].notna().any()
        subsets = [("all", stars), ("bright", stars[stars["mag_cat"] < BRIGHT_STAR_MAG])]
        subsets += [(f"{lo:.1f}-{hi:.1f}", stars[(stars["mag_cat"] >= lo) & (stars["mag_cat"] < hi)])
                    for lo, hi in zip(STAR_MAG_EDGES[:-1], STAR_MAG_EDGES[1:])]
        for label, part in subsets:
            values = part["offset_mmag"].dropna().to_numpy()
            value = _clipped_mean(values)
            error = bootstrap(np.arange(len(values)), lambda i: _clipped_mean(values[i]), n_boot, seed)
            if len(values):
                offset_rows.append({"band": band, "bin": label, "mag": float(part["mag_cat"].median()),
                                    "offset_mmag": value, "err_mmag": error, "n_objects": len(values)})
            if label == "all":
                status = (verdict(value, error, TARGET_OFFSET, len(values)) if have_terms
                          else "insufficient data")
                lines.append(gate_line("stars", f"{band} mean fit - catalogue magnitude", value, error,
                                       TARGET_OFFSET, status, len(values), len(values), "mmag"))

        # Trends.
        for column, _ in TRENDS:
            if column in b:
                trend_rows += [{"band": band, **row} for row in _trend(b, column, 8, n_boot, seed)]

        # Pulls and outliers.
        finite = np.isfinite(b["pull"].to_numpy())
        objects = b["name"].to_numpy()[finite]
        total = pull_summary(b["pull"].to_numpy()[finite], objects, n_boot, seed)
        statistical = pull_summary(b["pull_stat"].to_numpy()[np.isfinite(b["pull_stat"])],
                                   b["name"].to_numpy()[np.isfinite(b["pull_stat"])], n_boot, seed)
        pull_rows.append({"band": band, "errors": "statistical + floor", **total})
        pull_rows.append({"band": band, "errors": "statistical", **statistical})
        lines.append(gate_line("stars", f"{band} robust pull width, statistical errors only", statistical["width"],
                               statistical["width_err"], np.nan, "info", statistical["n"],
                               statistical["n_objects"]))
        lines.append(gate_line("stars", f"{band} pull RMS with floor (|z| < 5)", total["rms"], total["rms_err"],
                               TARGET_PULL, verdict(total["rms"], total["rms_err"], TARGET_PULL,
                                                    total["n_objects"], 1.0), total["n"], total["n_objects"]))
        low, high, status = fraction_verdict(total["n_outliers"], total["n"], TARGET_OUTLIERS, total["n_objects"])
        lines.append(gate_line("stars", f"{band} fraction of 5-sigma epochs (95% {low:.2g} to {high:.2g})",
                               total["n_outliers"] / total["n"], (high - low) / 3.92, TARGET_OUTLIERS, status,
                               total["n"], total["n_objects"]))
        epoch_parts.append(b.drop(columns=["f", "v"]))

    columns = ["name", "band", "EXPNUM", "CCDNUM", "MJD", "mag_cat", "resid_mmag", "pull", "pull_stat", "gray_term",
               "gray_source"]
    return {"star": pd.DataFrame(star_rows), "floor": pd.DataFrame(floor_rows), "offset": pd.DataFrame(offset_rows),
            "trend": pd.DataFrame(trend_rows), "pull": pd.DataFrame(pull_rows),
            "epochs": pd.concat(epoch_parts)[columns] if epoch_parts else pd.DataFrame(columns=columns),
            "lines": lines}


def _season(mjd):
    """Start year of the July-June observing season."""
    date = pd.to_datetime(np.asarray(mjd, float) + 2400000.5, unit="D", origin="julian")
    return (date.year - (date.month < 7)).to_numpy(float)


# ----------------------------------------------------------------------------------------------------
# Where the star outliers come from
# ----------------------------------------------------------------------------------------------------
def apply_cut(records, conditions):
    """Boolean array, True for epochs that any (column, "<" or ">", threshold) condition removes.

    A condition on a column that is missing or NaN removes nothing.
    """
    removed = np.zeros(len(records), bool)
    for column, operator, threshold in conditions:
        if column not in records:
            continue
        values = records[column].to_numpy(float)
        with np.errstate(invalid="ignore"):
            removed |= values > threshold if operator == ">" else values < threshold
    return removed


def selected_stars(records):
    """True for epochs of stars whose forced position is a Gaia position to within STAR_POSITION_TOLERANCE.

    A catalogue criterion, independent of the fits. Everything is kept when there is no astrometry at all.
    """
    offset = records["POS_OFFSET"] if "POS_OFFSET" in records else pd.Series(np.nan, index=records.index)
    if not offset.notna().any():
        return np.ones(len(records), bool)
    worst = offset.fillna(np.inf).groupby(records["name"]).transform("max")
    return (worst <= STAR_POSITION_TOLERANCE).to_numpy()


def _fraction(flag, objects, n_boot, seed):
    flag = np.asarray(flag, float)
    value = float(flag.mean()) if len(flag) else np.nan
    return value, bootstrap(objects, lambda i: flag[i].mean(), n_boot, seed)


def quality_cuts(records, cuts=None, n_boot=100, seed=0):
    """What each epoch-quality cut removes from the star epochs and what remains: outliers, floor and offset.

    One row per cut, star set ("all" or "selected", see selected_stars) and band ("all" for the outliers only).
    """
    cuts = DEFAULT_CUTS if cuts is None else cuts
    stars = records[(records["kind"] == "star") & records["default_use"].astype(bool) & usable(records)]
    stars = stars.reset_index(drop=True)
    rows = []
    if not len(stars):
        return pd.DataFrame(rows)
    for star_set, chosen in (("all", np.ones(len(stars), bool)), ("selected", selected_stars(stars))):
        base = stars[chosen].reset_index(drop=True)
        for label, conditions in cuts.items():
            if any(c not in base or not base[c].notna().any() for c, _, _ in conditions):
                continue
            removed = apply_cut(base, conditions)
            result = gate_stars(base[~removed], max(n_boot // 4, 20), seed)
            epochs, floor, offset = result["epochs"], result["floor"], result["offset"]
            for band in (*BANDS, "all"):
                in_band = base["band"] == band if band != "all" else np.ones(len(base), bool)
                part = epochs[epochs["band"] == band] if band != "all" else epochs
                if not len(part):
                    continue
                out = np.abs(part["pull"].to_numpy(float)) >= CLIP
                value, error = _fraction(out, part["name"], n_boot, seed)
                row = {"cut": label, "stars": star_set, "band": band, "n_before": int(in_band.sum()),
                       "n_after": len(part), "frac_removed": float(removed[in_band].mean()),
                       "n_outliers": int(out.sum()), "outlier_frac": value, "outlier_frac_err": error,
                       "n_stars": int(part["name"].nunique())}
                if band != "all":
                    # Either table is empty, without columns, when no star has what it needs.
                    for name, table, label_bin, columns in (
                            ("floor", floor, "bright", ("floor_mmag", "floor_err_mmag")),
                            ("offset", offset, "all", ("offset_mmag", "err_mmag"))):
                        if len(table):
                            table = table[(table["band"] == band) & (table["bin"] == label_bin)]
                        row[f"{name}_mmag"] = table[columns[0]].iloc[0] if len(table) else np.nan
                        row[f"{name}_err_mmag"] = table[columns[1]].iloc[0] if len(table) else np.nan
                rows.append(row)
    return pd.DataFrame(rows)


def outlier_definitions(records, epochs, floors, n_boot=100, seed=0):
    """Fraction of 5-sigma star epochs for three error floors, by magnitude class and star set.

    none    FLUXCALERR only
    bright  the floor fitted to the bright stars of the band, added to every star
    bin     the floor fitted in each star's magnitude bin (the one the gate uses)
    """
    if not len(epochs):
        return pd.DataFrame()
    stars = records[(records["kind"] == "star") & usable(records)]
    info = stars[["name", "band", "EXPNUM", "CCDNUM", "FLUXCAL", "FLUXCALERR", "FLUXERR_SRC"]]
    table = epochs.merge(info, on=["name", "band", "EXPNUM", "CCDNUM"], how="left")
    median = table.groupby(["name", "band"])["FLUXCAL"].transform("median").to_numpy()
    group = table["name"].astype(str) + "|" + table["band"].astype(str)
    variance = error_at_flux(table, median, group) / median ** 2
    codes = pd.factorize(group)[0]
    bright = floors[floors["bin"] == "bright"].set_index("band")["floor_mmag"]
    floor = np.nan_to_num(table["band"].map(bright).to_numpy(float)) / MMAG
    flux = table["FLUXCAL"].to_numpy(float) / median
    pulls = {"none": table["pull_stat"].to_numpy(float),
             "bright": _star_residuals(flux, variance, codes, codes.max() + 1, floor)[1],
             "bin": table["pull"].to_numpy(float)}
    selected = set(records.loc[(records["kind"] == "star"), "name"][
        selected_stars(records[records["kind"] == "star"])])
    mag = table["mag_cat"].to_numpy(float)
    classes = {"all": np.ones(len(table), bool), "bright (<18.5)": mag < BRIGHT_STAR_MAG,
               "middle (18.5-20)": (mag >= BRIGHT_STAR_MAG) & (mag < 20), "faint (>=20)": mag >= 20}
    rows = []
    for star_set in ("all", "selected"):
        in_set = np.ones(len(table), bool) if star_set == "all" else table["name"].isin(selected).to_numpy()
        for definition, pull in pulls.items():
            for label, use in classes.items():
                part = in_set & use
                if not part.any():
                    continue
                out = np.abs(pull[part]) >= CLIP
                value, error = _fraction(out, table["name"].to_numpy()[part], n_boot, seed)
                rows.append({"stars": star_set, "floor": definition, "magnitude": label, "n": int(part.sum()),
                             "n_outliers": int(out.sum()), "outlier_frac": value, "outlier_frac_err": error})
    return pd.DataFrame(rows)


def outlier_breakdown(records, epochs, n_boot=100, seed=0, top=20):
    """5-sigma star epochs by star, exposure, CCD, observing conditions, fit quality and sign.

    For star names and exposures only the `top` values with the most outliers are listed.
    """
    if not len(epochs):
        return pd.DataFrame()
    key = ["name", "band", "EXPNUM", "CCDNUM"]
    info = records.drop(columns=[c for c in epochs.columns if c in records and c not in key])
    table = epochs.merge(info, on=key, how="left")
    table["season"] = _season(table["MJD"])
    table["sign"] = np.where(table["resid_mmag"] > 0, "too bright", "too faint")
    out = (np.abs(table["pull"].to_numpy(float)) >= CLIP)
    rows = []
    for variable, edges in BREAKDOWN.items():
        if variable not in table or not table[variable].notna().any():
            continue
        values = table[variable]
        if edges is not None:
            values = pd.cut(values.astype(float), edges)
        counts = pd.DataFrame({"value": values, "out": out}).groupby("value", observed=True)["out"].agg(
            ["sum", "size"])
        if variable in ("name", "EXPNUM"):
            counts = counts[counts["sum"] > 0].sort_values("sum", ascending=False).head(top)
        if variable == "sign":                   # the split of the outliers, not a rate
            counts["size"] = int(out.sum())
        for value, row in counts.iterrows():
            use = (values == value).to_numpy()
            fraction = row["sum"] / row["size"] if row["size"] else np.nan
            error = np.nan if variable in ("name", "sign") else _fraction(out[use], table["name"].to_numpy()[use],
                                                                         n_boot, seed)[1]
            rows.append({"variable": variable, "value": str(value), "n": int(row["size"]),
                         "n_outliers": int(row["sum"]), "outlier_frac": float(fraction), "outlier_frac_err": error})
    return pd.DataFrame(rows)


def bad_epochs(records, threshold=BAD_EPOCH_CHI2):
    """Fitted epochs of blank positions and fakes, anchors included, with chi2 per pixel above the threshold."""
    sel = records[records["kind"].isin(["blank", "fake"])]
    chi2 = sel["CHI2"].to_numpy(float) / sel["NPIX"].to_numpy(float)
    out = sel.assign(chi2_dof=chi2)[chi2 > threshold]
    return out[["name", "band", "EXPNUM", "CCDNUM", "MJD", "IN_WINDOW", "chi2_dof"]].reset_index(drop=True)


def object_summary(objects, n_boot=200, seed=0):
    """Per band: RMS of the per-light-curve pull, its robust width, and the RMS without |pull| >= CLIP."""
    rows = []
    for band in (*BANDS, "all"):
        part = objects if band == "all" else objects[objects["band"] == band]
        if not len(part):
            continue
        pull, names = part["pull"].to_numpy(float), part["name"].to_numpy()
        keep = np.abs(pull) < CLIP

        def width(i):
            return MADN * np.median(np.abs(pull[i]))

        def clipped(i):
            v = pull[i][keep[i]]
            return np.sqrt(np.mean(v ** 2)) if len(v) else np.nan

        every = np.arange(len(part))
        rows.append({"band": band, "n": len(part), "n_objects": int(part["name"].nunique()),
                     "rms": float(np.sqrt(np.mean(pull ** 2))), "width": float(width(every)),
                     "width_err": bootstrap(names, width, n_boot, seed), "rms_clipped": float(clipped(every)),
                     "rms_clipped_err": bootstrap(names, clipped, n_boot, seed), "n_clipped": int((~keep).sum()),
                     "clipped": " ".join(f"{n}:{b}" for n, b in zip(names[~keep], part["band"][~keep]))})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------
# Gate 2: true flux zero
# ----------------------------------------------------------------------------------------------------
def _host_sb(records):
    """host_sb_mag, with a measured non-positive surface brightness placed beyond the faintest bin."""
    mag = records["host_sb_mag"].to_numpy(float)
    flux = records["host_sb_fluxcal"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(mag) & (flux <= 0), np.inf, mag)


def _in_sb_bin(sb, low, high):
    """The faintest bin includes a host of zero or negative measured brightness (inf)."""
    with np.errstate(invalid="ignore"):
        return (sb >= low) & ((sb < high) | (high == np.inf))


def _sb_bins():
    edges = [-np.inf, *SB_EDGES, np.inf]
    labels = [f"<{SB_EDGES[0]:.0f}", *(f"{lo:.0f}-{hi:.0f}" for lo, hi in zip(SB_EDGES[:-1], SB_EDGES[1:])),
              f">{SB_EDGES[-1]:.0f}"]
    centres = [SB_EDGES[0] - 0.5, *(0.5 * (SB_EDGES[:-1] + SB_EDGES[1:])), SB_EDGES[-1] + 0.5]
    return list(zip(labels, centres, edges[:-1], edges[1:]))


def zero_flux_records(records):
    if "host_sb_obj_mag" not in records:
        records = add_object_host_sb(records)
    blank = records["kind"] == "blank"
    fake = (records["kind"] == "fake") & (records["truth_status"] == "zero_flux")
    out = records[(blank | fake) & usable(records)].copy()
    out["z"] = out["FLUXCAL"] / out["FLUXCALERR"]
    out["sb"] = out["host_sb_obj_mag"].to_numpy(float)
    out["sb_epoch"] = _host_sb(out) if len(out) else []
    return out


def gate_zero_flux(records, covariances=None, n_boot=200, seed=0):
    """Gate 2. Returns dict of tables: pull, host, object, epochs, and the gate lines."""
    sel = zero_flux_records(records)
    lines, rows, host_rows, epoch_rows = [], [], [], []
    faint = (sel["kind"] == "blank") | (sel["sb"] >= FAINT_HOST)
    subsets = {"all": np.ones(len(sel), bool), "faint": faint.to_numpy(bool),
               "blank": (sel["kind"] == "blank").to_numpy(), "fake": (sel["kind"] == "fake").to_numpy()}
    for band in (*BANDS, "all"):
        in_band = np.ones(len(sel), bool) if band == "all" else (sel["band"] == band).to_numpy()
        if not in_band.any():
            continue
        for label, use in subsets.items():
            part = sel[in_band & use]
            if len(part):
                rows.append({"band": band, "subset": label, **pull_summary(part["z"], part["name"], n_boot, seed)})
        part = sel[in_band & subsets["faint"]]
        s = pull_summary(part["z"], part["name"], n_boot, seed)
        for key, quantity, nominal in (("rms", "pull RMS on blank and faint hosts", 1.0),
                                       ("mean", "mean pull on blank and faint hosts", 0.0)):
            lines.append(gate_line("zero_flux", f"{band} {quantity}", s[key], s[f"{key}_err"], TARGET_PULL,
                                   verdict(s[key], s[f"{key}_err"], TARGET_PULL, s["n_objects"], nominal), s["n"],
                                   s["n_objects"]))
        fakes = sel[in_band & subsets["fake"]]
        for label, centre, lo, hi in _sb_bins():
            for column, target_rows in (("sb", host_rows), ("sb_epoch", epoch_rows)):
                part = fakes[_in_sb_bin(fakes[column], lo, hi)]
                if len(part):
                    target_rows.append({"band": band, "bin": label, "sb_mag": centre,
                                        **pull_summary(part["z"], part["name"], n_boot, seed)})

    objects = object_statistics(sel.assign(true_flux=0.0), covariances or {}, "true_flux", fractional=False)
    if len(objects):
        for band in (*BANDS, "all"):
            part = objects if band == "all" else objects[objects["band"] == band]
            if len(part) == 0:
                continue
            pulls = part["pull"].to_numpy()
            rms = float(np.sqrt(np.mean(pulls ** 2)))
            error = bootstrap(part["name"], lambda i: np.sqrt(np.mean(pulls[i] ** 2)), n_boot, seed)
            lines.append(gate_line("zero_flux", f"{band} RMS of per-object covariance-weighted mean-flux pull", rms,
                                   error, np.nan, "info", len(part), part["name"].nunique()))
    robust = object_summary(objects, n_boot, seed) if len(objects) else pd.DataFrame()
    for row in robust.to_dict("records"):
        lines.append(gate_line("zero_flux", f"{row['band']} robust width of per-object mean-flux pull", row["width"],
                               row["width_err"], np.nan, "info", row["n"], row["n_objects"]))
        lines.append(gate_line(
            "zero_flux", f"{row['band']} RMS of per-object mean-flux pull without |pull| >= 5 ({row['n_clipped']} "
            "clipped)", row["rms_clipped"], row["rms_clipped_err"], np.nan, "info", row["n"], row["n_objects"]))
    bad = bad_epochs(records)
    if len(bad):
        fits = len(bad[["name", "band"]].drop_duplicates())
        lines.append(gate_line("zero_flux", f"all blank and fake epochs with chi2/pixel > {BAD_EPOCH_CHI2:g}, in "
                               f"{fits} light curves", len(bad), np.sqrt(len(bad)), np.nan, "info", len(bad),
                               bad["name"].nunique()))
    return {"pull": pd.DataFrame(rows), "host": pd.DataFrame(host_rows), "host_epoch": pd.DataFrame(epoch_rows),
            "object": objects, "epochs": sel,
            "object_summary": robust, "bad_epochs": bad, "lines": lines}


# ----------------------------------------------------------------------------------------------------
# Covariance-weighted statistic per light curve
# ----------------------------------------------------------------------------------------------------
def object_covariance(part, covariances, name, band, variance_extra):
    """Covariance of the fluxes of the given epochs: fit covariance plus the independent source and host terms.

    For fits with the error model on (flux_cov_total in the covariance file) the elements off the diagonal are those of
    that matrix, with the errors that epochs share, and variance_extra must contain the added terms, as it does when
    it is computed from FLUXCALERR.

    part must have EXPNUM, CCDNUM and FLUXERR_FIT. Returns (matrix, True), or a diagonal matrix and False when
    there is no covariance for every row.
    """
    saved = covariances.get((name, band))
    if saved is not None:
        row_of = {(int(e), int(c)): i for i, (e, c) in enumerate(zip(saved["expnum"], saved["ccdnum"]))}
        index = [row_of.get((int(e), int(c))) for e, c in zip(part["EXPNUM"], part["CCDNUM"])]
        if all(i is not None for i in index):
            if "flux_cov_total" in saved:
                matrix = np.array(saved["flux_cov_total"], float)[np.ix_(index, index)]
                own = part["FLUXERR_FIT"].to_numpy(float) ** 2 + variance_extra
                matrix[np.diag_indices_from(matrix)] = np.where(np.isfinite(np.diag(matrix)), own, np.inf)
            else:
                matrix = np.array(saved["flux_cov"], float)[np.ix_(index, index)]
                matrix = matrix + np.diag(variance_extra)
            if np.all(np.isfinite(matrix)):
                return matrix, True
    return np.diag(part["FLUXERR_FIT"].to_numpy(float) ** 2 + variance_extra), False


def object_statistics(records, covariances, truth_column, fractional=True):
    """One row per (object, band): covariance-weighted mean residual and its pull.

    fractional : bias = t' C^-1 (f - t) / (t' C^-1 t), in mmag; otherwise the mean flux residual in FLUXCAL.
    The pull is the estimate divided by its standard error from the same covariance.
    """
    rows = []
    if not len(records):
        return pd.DataFrame(columns=["name", "band", "value", "error", "pull", "chi2_dof", "n", "full_covariance"])
    group = records["name"].astype(str) + "|" + records["band"].astype(str)
    truth = records[truth_column].to_numpy(float)
    extra = error_at_flux(records, truth, group) - records["FLUXERR_FIT"].to_numpy(float) ** 2
    records = records.assign(_extra=extra)
    for (name, band), part in records.groupby(["name", "band"], sort=True):
        matrix, full = object_covariance(part, covariances, name, band, part["_extra"].to_numpy())
        true = part[truth_column].to_numpy(float)
        residual = part["FLUXCAL"].to_numpy(float) - true
        model = true if fractional else np.ones_like(true)
        try:
            chol = np.linalg.cholesky(matrix)
        except np.linalg.LinAlgError:
            continue
        a, r = np.linalg.solve(chol, model), np.linalg.solve(chol, residual)
        norm = a @ a
        if not norm > 0:
            continue
        value, error = (a @ r) / norm, 1 / np.sqrt(norm)
        scale = MMAG if fractional else 1.0
        rows.append({"name": name, "band": band, "value": scale * value, "error": scale * error,
                     "pull": value / error, "chi2_dof": float(r @ r) / len(r), "n": len(r),
                     "full_covariance": full})
    return pd.DataFrame(rows, columns=["name", "band", "value", "error", "pull", "chi2_dof", "n",
                                       "full_covariance"])


# ----------------------------------------------------------------------------------------------------
# Gate 3: fakes with light
# ----------------------------------------------------------------------------------------------------
def fake_records(records, truth):
    """Usable epochs of fakes with light, with truth 'fluxcal' or 'fluxcal_cat' as t, and the true magnitude."""
    column = {"fluxcal": "true_flux", "fluxcal_cat": "true_flux_cat"}[truth]
    if "host_sb_obj_mag" not in records:
        records = add_object_host_sb(records)
    sel = records[(records["kind"] == "fake") & records["truth_status"].isin(["injected", "masked"])
                  & usable(records)].copy()
    sel["t"] = sel[column].astype(float)
    sel = sel[sel["t"] > 0]
    group = sel["name"].astype(str) + "|" + sel["band"].astype(str)
    sel["sigma"] = np.sqrt(error_at_flux(sel, sel["t"], group)) if len(sel) else []
    sel["true_mag"] = FLUXCAL_ZP - 2.5 * np.log10(sel["t"].astype(float))
    sel["z"] = (sel["FLUXCAL"] - sel["t"]) / sel["FLUXCALERR"]
    sel["z_fit"] = (sel["FLUXCAL"] - sel["t"]) / sel["FLUXERR_FIT"]
    sel["sb"] = sel["host_sb_obj_mag"].to_numpy(float)
    sel["sb_epoch"] = _host_sb(sel) if len(sel) else []
    return sel


def weighted_bias(part, n_boot=200, seed=0):
    """Best-fit fractional flux scale minus 1, in mmag, over epochs with |z| < CLIP."""
    part = part[np.abs(part["z"]) < CLIP]
    n_obj = part["name"].nunique()
    if not len(part):
        return {"bias_mmag": np.nan, "bias_err_mmag": np.nan, "n": 0, "n_objects": 0}
    f, t = part["FLUXCAL"].to_numpy(float), part["t"].to_numpy(float)
    w = 1 / part["sigma"].to_numpy(float) ** 2
    top, bottom = w * t * (f - t), w * t ** 2

    def stat(i):
        return MMAG * top[i].sum() / bottom[i].sum()

    return {"bias_mmag": float(stat(np.arange(len(part)))),
            "bias_err_mmag": bootstrap(part["name"], stat, n_boot, seed), "n": len(part), "n_objects": n_obj}


def gate_fakes(records, covariances=None, n_boot=200, seed=0):
    """Gate 3. Returns dict of tables: bias_mag, bias_host, pull_host, object, object_summary, and gate lines."""
    covariances = covariances or {}
    if "host_sb_obj_mag" not in records:
        records = add_object_host_sb(records)
    lines, mag_rows, host_rows, pull_rows, object_parts, summary_rows = [], [], [], [], [], []
    host_epoch_rows, pull_epoch_rows = [], []
    present = set(records.loc[records["kind"] == "fake", "band"])
    fake_bands = [*(b for b in BANDS if b in present), "all"]
    for truth in ("fluxcal", "fluxcal_cat"):
        sel = fake_records(records, truth)
        for inject in ("model", "transplant"):
            one = sel[sel["inject"] == inject]
            if truth == "fluxcal_cat" and inject == "model":
                continue
            tag = f"{inject} fakes, truth {truth}"
            gated = one[(one["true_mag"] >= GATE_MAG[0]) & (one["true_mag"] < GATE_MAG[1])]
            keys = {"inject": inject, "truth": truth}
            for band in fake_bands:
                part = one if band == "all" else one[one["band"] == band]
                in_gate = gated if band == "all" else gated[gated["band"] == band]
                stats = weighted_bias(in_gate, n_boot, seed)
                lines.append(gate_line(
                    "fakes", f"{band} bias {GATE_MAG[0]:.0f}-{GATE_MAG[1]:.0f} mag, {tag}", stats["bias_mmag"],
                    stats["bias_err_mmag"], TARGET_BIAS,
                    verdict(stats["bias_mmag"], stats["bias_err_mmag"], TARGET_BIAS, stats["n_objects"]),
                    stats["n"], stats["n_objects"], "mmag"))
                if not len(part):
                    continue
                for lo, hi in zip(FAKE_MAG_EDGES[:-1], FAKE_MAG_EDGES[1:]):
                    b = part[(part["true_mag"] >= lo) & (part["true_mag"] < hi)]
                    if len(b):
                        mag_rows.append({**keys, "band": band, "bin": f"{lo:.0f}-{hi:.0f}", "mag": 0.5 * (lo + hi),
                                         **weighted_bias(b, n_boot, seed)})
                for label, centre, lo, hi in _sb_bins():
                    for sb, bias_rows, width_rows in (("sb", host_rows, pull_rows),
                                                      ("sb_epoch", host_epoch_rows, pull_epoch_rows)):
                        b = part[_in_sb_bin(part[sb], lo, hi)]
                        if not len(b):
                            continue
                        bias_rows.append({**keys, "band": band, "bin": label, "sb_mag": centre,
                                          **weighted_bias(b, n_boot, seed)})
                        for errors, column in (("total", "z"), ("fit only", "z_fit")):
                            width_rows.append({**keys, "band": band, "bin": label, "sb_mag": centre,
                                               "errors": errors,
                                               **pull_summary(b[column], b["name"], n_boot, seed)})

                # Per light curve, with the covariance. Outlier epochs stay in: the statistic is per object.
                if band != "all" and len(in_gate):
                    objects = object_statistics(in_gate, covariances, "t")
                    object_parts.append(objects.assign(**keys))
            objects = [p for p in object_parts if len(p) and (p["inject"].iloc[0], p["truth"].iloc[0]) ==
                       (inject, truth)]
            objects = pd.concat(objects) if objects else pd.DataFrame()
            for band in fake_bands:
                if not len(objects):
                    break
                part = objects if band == "all" else objects[objects["band"] == band]
                if not len(part):
                    continue
                summary = _object_summary(part, n_boot, seed)
                summary_rows.append({**keys, "band": band, **summary})
                lines.append(gate_line(
                    "fakes", f"{band} covariance-weighted bias per light curve, {tag}", summary["bias_mmag"],
                    summary["bias_err_mmag"], TARGET_BIAS,
                    verdict(summary["bias_mmag"], summary["bias_err_mmag"], TARGET_BIAS, summary["n_objects"]),
                    summary["n"], summary["n_objects"], "mmag"))
                lines.append(gate_line("fakes", f"{band} RMS of per-light-curve pull, {tag}", summary["pull_rms"],
                                       summary["pull_rms_err"], np.nan, "info", summary["n"], summary["n_objects"]))
                clipped = f"{band} RMS of per-light-curve pull without |pull| >= {CLIP:g}, {tag}"
                lines.append(gate_line("fakes", clipped, summary["pull_rms_clipped"], np.nan, np.nan, "info",
                                       summary["n"], summary["n_objects"]))
                lines.append(gate_line("fakes", f"{band} robust width of per-light-curve pull, {tag}",
                                       summary["pull_width"], np.nan, np.nan, "info", summary["n"],
                                       summary["n_objects"]))

            if truth == "fluxcal":
                faint = one[one["sb"] >= FAINT_HOST]
                s = pull_summary(faint["z"], faint["name"], n_boot, seed)
                lines.append(gate_line("fakes", f"all pull RMS on faint hosts, {inject} fakes", s["rms"],
                                       s["rms_err"], TARGET_PULL,
                                       verdict(s["rms"], s["rms_err"], TARGET_PULL, s["n_objects"], 1.0), s["n"],
                                       s["n_objects"]))
                n, k = len(one), int((np.abs(one["z"]) >= CLIP).sum())
                n_obj = one["name"].nunique()
                if n:
                    low, high, status = fraction_verdict(k, n, TARGET_OUTLIERS, n_obj)
                    lines.append(gate_line("fakes", f"all fraction of 5-sigma epochs (95% {low:.2g} to {high:.2g}),"
                                           f" {inject} fakes", k / n, (high - low) / 3.92, TARGET_OUTLIERS, status,
                                           n, n_obj))
                else:
                    lines.append(gate_line("fakes", f"all fraction of 5-sigma epochs, {inject} fakes", np.nan,
                                           np.nan, TARGET_OUTLIERS, "insufficient data"))
    return {"bias_mag": pd.DataFrame(mag_rows), "bias_host": pd.DataFrame(host_rows),
            "pull_host": pd.DataFrame(pull_rows), "bias_host_epoch": pd.DataFrame(host_epoch_rows),
            "pull_host_epoch": pd.DataFrame(pull_epoch_rows),
            "object": pd.concat(object_parts) if object_parts else pd.DataFrame(),
            "object_summary": pd.DataFrame(summary_rows), "lines": lines}


def _object_summary(objects, n_boot, seed):
    """Inverse-variance mean of per-light-curve biases, leaving out |pull| >= CLIP; errors by resampling objects."""
    value, error = objects["value"].to_numpy(float), objects["error"].to_numpy(float)
    pull = objects["pull"].to_numpy(float)
    # Outliers about the typical object, not about zero, so that a real common bias is not clipped away.
    keep = np.abs(pull - np.median(value / error)) < CLIP
    weight = np.where(keep, 1 / error ** 2, 0.0)

    def mean(i):
        return (weight[i] * value[i]).sum() / weight[i].sum() if weight[i].sum() > 0 else np.nan

    def rms(i):
        return np.sqrt(np.mean(pull[i] ** 2))

    every = np.arange(len(objects))
    return {"bias_mmag": float(mean(every)), "bias_err_mmag": bootstrap(objects["name"], mean, n_boot, seed),
            "pull_rms": float(rms(every)), "pull_rms_err": bootstrap(objects["name"], rms, n_boot, seed),
            "pull_rms_clipped": float(np.sqrt(np.mean(pull[np.abs(pull) < CLIP] ** 2))) if len(pull) else np.nan,
            "pull_width": float(MADN * np.median(np.abs(pull))) if len(pull) else np.nan,
            "n_outlier_objects": int((~keep).sum()), "n": int(objects["n"].sum()),
            "n_objects": int(objects["name"].nunique()), "n_diagonal_only": int((~objects["full_covariance"]).sum())}


# ----------------------------------------------------------------------------------------------------
# Fakes and blanks: epoch cuts, the error budget on bright hosts, DES context
# ----------------------------------------------------------------------------------------------------
def control_epochs(records):
    """Usable in-window epochs of blanks and fakes, with the true flux t (0 without light) and object-level SB."""
    if "host_sb_obj_mag" not in records:
        records = add_object_host_sb(records)
    blank = records["kind"] == "blank"
    fake = (records["kind"] == "fake") & records["truth_status"].isin(["injected", "masked", "zero_flux"])
    sel = records[(blank | fake) & usable(records)].copy()
    sel["t"] = np.where(sel["kind"] == "blank", 0.0, sel["true_flux"].to_numpy(float))
    sel["set"] = np.where(sel["kind"] == "blank", "blank", sel["inject"].astype(str))
    sel["z"] = (sel["FLUXCAL"] - sel["t"]) / sel["FLUXCALERR"]
    sel["z_fit"] = (sel["FLUXCAL"] - sel["t"]) / sel["FLUXERR_FIT"]
    group = sel["name"].astype(str) + "|" + sel["band"].astype(str)
    sel["sigma"] = np.sqrt(error_at_flux(sel, sel["t"], group)) if len(sel) else []
    sel["sb"] = sel["host_sb_obj_mag"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        sel["true_mag"] = FLUXCAL_ZP - 2.5 * np.log10(sel["t"].where(sel["t"] > 0).astype(float))
    return sel


def _sb_subsets(sel):
    """(label, centre, mask) for all epochs and for every surface-brightness bin of the fakes."""
    yield "all", np.nan, np.ones(len(sel), bool)
    for label, centre, low, high in _sb_bins():
        yield label, centre, _in_sb_bin(sel["sb"].to_numpy(float), low, high)


def _epoch_numbers(part, n_boot, seed):
    """Bias, pull widths, zero-flux pulls and outlier fraction of a set of test epochs."""
    lit = part[(part["t"] > 0) & (part["true_mag"] >= GATE_MAG[0]) & (part["true_mag"] < GATE_MAG[1])]
    bias = weighted_bias(lit, n_boot, seed)
    total = pull_summary(part["z"], part["name"], n_boot, seed)
    fit = pull_summary(part["z_fit"], part["name"], n_boot, seed)
    zero = part[part["t"] == 0]
    dark = pull_summary(zero["z"], zero["name"], n_boot, seed)
    fraction, error = _fraction(np.abs(part["z"]) >= CLIP, part["name"], n_boot, seed)
    return {"n": len(part), "n_objects": part["name"].nunique(), "bias_mmag": bias["bias_mmag"],
            "bias_err_mmag": bias["bias_err_mmag"], "pull_rms": total["rms"], "pull_rms_err": total["rms_err"],
            "pull_rms_fit": fit["rms"], "pull_rms_fit_err": fit["rms_err"], "n_zero": len(zero),
            "zero_mean": dark["mean"], "zero_mean_err": dark["mean_err"], "zero_rms": dark["rms"],
            "zero_rms_err": dark["rms_err"], "outlier_frac": fraction, "outlier_frac_err": error,
            "n_outliers": int((np.abs(part["z"]) >= CLIP).sum())}


FAKE_CUTS = {"none": (), "recommended": RECOMMENDED_CUT, "chi2 ratio > 3": (("CHI2_RATIO", ">", 3.0),)}


def fake_quality_cuts(records, cuts=None, n_boot=100, seed=0):
    """The star-derived epoch cuts applied to fake and blank epochs, per set and host surface brightness."""
    if "CHI2_RATIO" not in records:
        records = add_quality(records)
    sel = control_epochs(records)
    rows = []
    for label, conditions in (FAKE_CUTS if cuts is None else cuts).items():
        removed = apply_cut(sel, conditions)
        for name in ("model", "transplant", "blank"):
            in_set = (sel["set"] == name).to_numpy()
            if not in_set.any():
                continue
            base = sel[in_set]
            gone = removed[in_set]
            for bin_label, centre, use in _sb_subsets(base):
                if name == "blank" and bin_label != "all":
                    continue
                if not (use & ~gone).any():
                    continue
                rows.append({"cut": label, "set": name, "bin": bin_label, "sb_mag": centre,
                             "frac_removed": float(gone[use].mean()),
                             **_epoch_numbers(base[use & ~gone], n_boot, seed)})
    return pd.DataFrame(rows)


def excess_error(records):
    """Where the scatter of fake pulls in excess of 1 sits, per host surface brightness. Epochs with |z| < CLIP.

    var_*        mean of the reported error terms and observed mean square residual, in units of the fit variance
    rms_within   pull RMS about each light curve's own mean pull: errors independent from epoch to epoch
    rms_common   RMS of the light curves' mean pulls, their white-noise share removed: errors common to a light curve,
                 such as that of the static scene (host photon noise entering through other epochs)
    extra_frac   error to add in quadrature for a pull RMS of 1, divided by the median host flux in one square
                 arcsec (hosts brighter than FAINT_HOST - 1 only)
    """
    sel = control_epochs(records)
    sel = sel[(sel["kind"] == "fake") & (np.abs(sel["z"]) < CLIP)]
    rows = []
    for name in ("model", "transplant"):
        base = sel[sel["set"] == name]
        for label, centre, use in _sb_subsets(base):
            part = base[use]
            if len(part) < 2:
                continue
            fit2 = part["FLUXERR_FIT"].to_numpy(float) ** 2
            residual = (part["FLUXCAL"] - part["t"]).to_numpy(float)
            total2 = part["FLUXCALERR"].to_numpy(float) ** 2
            z = part["z"].to_numpy(float)
            codes = pd.factorize(part["name"].astype(str) + "|" + part["band"].astype(str))[0]
            count = np.bincount(codes)
            mean = np.bincount(codes, z) / count
            freedom = (count - 1).sum()
            within = np.sum((z - mean[codes]) ** 2) / freedom if freedom else np.nan
            several = count[codes] > 1
            common = (np.mean(mean[codes][several] ** 2 - within / count[codes][several]) if several.any()
                      else np.nan)
            host = part["host_sb_obj_fluxcal"].to_numpy(float)
            rms_total = float(np.sqrt(np.mean(z ** 2)))
            positive = host[host > 0]
            bright = label != "all" and centre < FAINT_HOST - 1 and len(positive)
            missing = np.sqrt(max(rms_total ** 2 - 1, 0.0)) * np.sqrt(np.median(total2))
            rows.append({"set": name, "bin": label, "sb_mag": centre, "n": len(part),
                         "rms_total": rms_total,
                         "rms_fit": float(np.sqrt(np.mean(residual ** 2 / fit2))),
                         "var_fit": 1.0, "var_src": float(np.mean(part["FLUXERR_SRC"] ** 2 / fit2)),
                         "var_host": float(np.mean(part["FLUXERR_HOST"] ** 2 / fit2)),
                         "var_observed": float(np.mean(residual ** 2 / fit2)),
                         "rms_within": float(np.sqrt(within)) if within >= 0 else np.nan,
                         "rms_common": float(np.sqrt(max(common, 0.0))) if np.isfinite(common) else np.nan,
                         "extra_frac": float(missing / np.median(positive)) if bright else np.nan})
    return pd.DataFrame(rows)


def des_context(records, n_boot=100, seed=0):
    """Our pull RMS of fake epochs within 0.5 mag of each DES surface-brightness point, beside the DES values."""
    sel = control_epochs(records)
    sel = sel[sel["kind"] == "fake"]
    rows = []
    for point in sorted(set(DES_BROUT_2019) | set(DES_SANCHEZ_2024_I)):
        with np.errstate(invalid="ignore"):
            near = (sel["sb"] >= point - 0.5) & (sel["sb"] < point + 0.5)
        row = {"sb_mag": point, "des_brout2019_S": DES_BROUT_2019.get(point, ""),
               "des_sanchez2024_smp_i": DES_SANCHEZ_2024_I.get(point, "")}
        for label, part in (("all", sel[near]), ("i", sel[near & (sel["band"] == "i")])):
            s = pull_summary(part["z"], part["name"], n_boot, seed)
            row |= {f"ours_{label}": s["rms"], f"ours_{label}_err": s["rms_err"], f"n_{label}": s["n"]}
        rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------
# Comparison of fit variants
# ----------------------------------------------------------------------------------------------------
def variant_coverage(directories, targets, reference, bands=BANDS, min_coverage=VARIANT_COVERAGE):
    """Fraction of the reference's finished blank and fake fits that each directory has finished (or given up on)."""
    listed = targets[targets["kind"].isin(["blank", "fake"])]

    def states(directory):
        found = {}
        for name in listed["name"]:
            for band in bands:
                path = pathlib.Path(directory) / f"{name}_{band}.json"
                if path.exists():
                    try:
                        found[(name, band)] = json.loads(path.read_text()).get("status", "failed")
                    except json.JSONDecodeError:
                        pass
        return found

    done = {key for key, state in states(directories[reference]).items() if state == "done"}
    rows = []
    for label, directory in directories.items():
        state = states(directory)
        fraction = len(done & set(state)) / len(done) if done else np.nan
        rows.append({"variant": label, "directory": str(directory),
                     "fits_done": sum(v == "done" for v in state.values()), "coverage": fraction,
                     "complete": bool(fraction >= VARIANT_COVERAGE), "used": bool(fraction >= min_coverage)})
    return pd.DataFrame(rows)


EPOCH_KEY = ["name", "band", "EXPNUM", "CCDNUM"]


def common_epochs(variants):
    """The epochs of each variant's control_epochs that are present and usable in all of them, in one order."""
    keys = None
    for table in variants.values():
        index = pd.MultiIndex.from_frame(table[EPOCH_KEY])
        keys = index if keys is None else keys.intersection(index)
    return {label: table.set_index(EPOCH_KEY, drop=False).loc[keys].reset_index(drop=True)
            for label, table in variants.items()}


def compare_variants(records, covariances, reference, plan=None, n_boot=100, seed=0):
    """Compare fits of the same targets on identical epochs.

    records : {label: per-epoch records of one fit directory, joined with the truth}
    covariances : {label: {(name, band): covariance}}
    reference : label that error ratios and paired differences refer to
    plan : fake plan with columns name, position and offset_arcsec, for the gradient set

    The host surface brightness of every variant is the reference's, so that all bins hold the same epochs.
    Returns {table name: DataFrame}.
    """
    reference_records = records[reference]
    if "host_sb_obj_mag" not in reference_records:
        reference_records = add_object_host_sb(reference_records)
    host = reference_records[["name", "band", "host_sb_obj_mag", "host_sb_obj_fluxcal"]].drop_duplicates(
        ["name", "band"])
    tables = {}
    for label, table in records.items():
        table = table.drop(columns=[c for c in host.columns[2:] if c in table]).merge(host, on=["name", "band"],
                                                                                     how="left")
        tables[label] = control_epochs(table)
    tables = common_epochs(tables)
    base = tables[reference]

    gradient = {}
    if plan is not None:
        chosen = plan[plan["position"] == "gradient"]
        gradient = dict(zip(chosen["name"].astype(str), chosen["offset_arcsec"].astype(float)))

    out = {name: [] for name in ("numbers", "bias_mag", "bias_host", "pull_host", "objects", "error_ratio", "paired",
                                 "gradient")}
    for label, sel in tables.items():
        covs = covariances.get(label, {})
        for name in ("model", "transplant", "blank"):
            in_set = (sel["set"] == name).to_numpy()
            if not in_set.any():
                continue
            part = sel[in_set]
            keys = {"variant": label, "set": name}
            for bin_label, centre, use in _sb_subsets(part):
                if name == "blank" and bin_label != "all":
                    continue
                if not use.any():
                    continue
                b = part[use]
                row = {**keys, "bin": bin_label, "sb_mag": centre}
                out["numbers"].append({**row, **_epoch_numbers(b, n_boot, seed)})
                if name != "blank":
                    lit = b[b["t"] > 0]
                    out["bias_host"].append({**row, **weighted_bias(
                        lit[(lit["true_mag"] >= GATE_MAG[0]) & (lit["true_mag"] < GATE_MAG[1])], n_boot, seed)})
                    for errors, column in (("total", "z"), ("fit only", "z_fit")):
                        out["pull_host"].append({**row, "errors": errors,
                                                 **pull_summary(b[column], b["name"], n_boot, seed)})
                ref = base[in_set][use]
                ratio = b["FLUXCALERR"].to_numpy(float) / ref["FLUXCALERR"].to_numpy(float)
                ratio_fit = b["FLUXERR_FIT"].to_numpy(float) / ref["FLUXERR_FIT"].to_numpy(float)
                out["error_ratio"].append({**row, "n": len(b), "error_ratio": float(np.median(ratio)),
                                           "fit_error_ratio": float(np.median(ratio_fit))})
                if label != reference:
                    d = ((b["FLUXCAL"].to_numpy(float) - ref["FLUXCAL"].to_numpy(float))
                         / ref["FLUXCALERR"].to_numpy(float))
                    s = pull_summary(d, b["name"], n_boot, seed)
                    out["paired"].append({**row, "n": s["n"], "mean": s["mean"], "mean_err": s["mean_err"],
                                          "rms": s["rms"], "rms_err": s["rms_err"], "n_outliers": s["n_outliers"]})
            if name != "blank":
                for lo, hi in zip(FAKE_MAG_EDGES[:-1], FAKE_MAG_EDGES[1:]):
                    b = part[(part["true_mag"] >= lo) & (part["true_mag"] < hi)]
                    if len(b):
                        out["bias_mag"].append({**keys, "bin": f"{lo:.0f}-{hi:.0f}", "mag": 0.5 * (lo + hi),
                                                **weighted_bias(b, n_boot, seed)})
            # Covariance-weighted pulls per light curve: mean flux without light, and fractional bias with light.
            for quantity, epochs, truth, fractional in (("zero-flux mean", part[part["t"] == 0], "t", False),
                                                        ("lit bias", part[part["t"] > 0], "t", True)):
                objects = object_statistics(epochs, covs, truth, fractional=fractional)
                if len(objects):
                    summary = object_summary(objects, n_boot, seed).set_index("band").loc["all"]
                    out["objects"].append({**keys, "quantity": quantity, **summary.drop("clipped").to_dict()})

        offset = sel["name"].map(gradient)
        for inject in ("model", "transplant", "both"):
            for value in sorted(set(gradient.values())):
                use = (offset == value) & (sel["kind"] == "fake") & ((sel["set"] == inject) | (inject == "both"))
                if use.any():
                    numbers = _epoch_numbers(sel[use], n_boot, seed)
                    out["gradient"].append({"variant": label, "set": inject, "offset_arcsec": value, **numbers})
    result = {name: pd.DataFrame(rows) for name, rows in out.items()}
    result["common"] = pd.DataFrame([{"n_epochs": len(base), "n_light_curves": len(base[["name", "band"]]
                                     .drop_duplicates()), "n_objects": base["name"].nunique()}])
    return result


def _variant_figure(table, x, y, yerr, nominal, xlabel, ylabel, path, made, panel="set"):
    panels = list(dict.fromkeys(table[panel]))
    variants = list(dict.fromkeys(table["variant"]))
    fig, axes = _grid(1, len(panels), 4.2, 3.2)
    for k, value in enumerate(panels):
        for j, variant in enumerate(variants):
            part = table[(table[panel] == value) & (table["variant"] == variant)]
            shift = 0.06 * (j - (len(variants) - 1) / 2)
            axes[0, k].errorbar(part[x] + shift, part[y], yerr=part[yerr], fmt="o", ms=3, capsize=2, color=f"C{j}",
                                label=str(variant))
        axes[0, k].axhline(nominal, color="black", lw=0.6)
        numbers = table[(table[panel] == value) & (table["variant"] == variants[0])]
        _panel(axes[0, k], str(value), f"N epochs = {numbers['n'].sum()}", xlabel, ylabel)
        axes[0, k].legend(fontsize=7, loc="upper right", title="variant", title_fontsize=7)
    _save(fig, path, made)


def write_comparison(result, coverage, out_dir, notes=(), figures=True):
    """Tables (parquet and CSV), a short text file and figures of compare_variants."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tables = {"coverage": coverage, **result}
    for name, table in tables.items():
        if len(table.columns):
            table.to_parquet(out_dir / f"variants_{name}.parquet", index=False)
            table.to_csv(out_dir / f"variants_{name}.csv", index=False)
    lines = ["Fit variants on identical epochs", ""] + [f"note: {n}" for n in notes]
    for name, table in tables.items():
        if name in ("coverage", "common", "objects"):
            lines += [f"\n{name}", table.drop(columns="directory", errors="ignore").to_string(index=False)]
        elif name in ("numbers", "paired") and len(table):
            lines += [f"\n{name} (all epochs of each set)", table[table["bin"] == "all"].to_string(index=False)]
    (out_dir / "variants_summary.txt").write_text("\n".join(lines) + "\n")
    if not figures or not len(result["pull_host"]):
        return
    made = []
    with matplotlib.rc_context():
        matplotlib.rcdefaults()
        label = "host surface brightness (mag/arcsec$^2$)"
        for errors, name in (("total", "total"), ("fit only", "fit")):
            part = result["pull_host"]
            part = part[(part["errors"] == errors) & (part["bin"] != "all")]
            _variant_figure(part, "sb_mag", "rms", "rms_err", 1.0, label, f"pull RMS, {errors} error",
                            out_dir / f"variants_pull_host_{name}.png", made)
        part = result["bias_host"]
        _variant_figure(part[part["bin"] != "all"], "sb_mag", "bias_mmag", "bias_err_mmag", 0.0, label,
                        "flux bias (mmag)", out_dir / "variants_bias_host.png", made)
        if len(result["gradient"]):
            part = result["gradient"][result["gradient"]["set"] != "both"]
            for y, err, nominal, text, name in (("pull_rms", "pull_rms_err", 1.0, "pull RMS", "pull"),
                                                ("bias_mmag", "bias_err_mmag", 0.0, "flux bias (mmag)", "bias")):
                _variant_figure(part, "offset_arcsec", y, err, nominal, "offset from galaxy centre (arcsec)", text,
                                out_dir / f"variants_gradient_{name}.png", made)


def run_comparison(directories, targets, fake_truth, out_dir, plan=None, shards=None, reference=None, bands=BANDS,
                   n_boot=100, seed=0, figures=True, min_coverage=VARIANT_COVERAGE):
    """Load several fit directories, compare the complete ones on their common epochs and write the results.

    directories : {label: fit directory}; the first is the reference unless one is named
    min_coverage : below VARIANT_COVERAGE this admits an unfinished directory, and every variant is then compared on the
        smaller set it shares with it, which need not be representative
    """
    reference = next(iter(directories)) if reference is None else reference
    table = read_targets(targets)
    table = table[table["kind"].isin(["blank", "fake"])].reset_index(drop=True)
    coverage = variant_coverage(directories, table, reference, bands, min_coverage)
    used = {r["variant"]: directories[r["variant"]] for r in coverage.to_dict("records") if r["used"]}
    truth = read_truth(fake_truth, set(table.loc[table["kind"] == "fake", "name"]))
    loaded = {label: read_fits(directory, table, bands) for label, directory in used.items()}
    quality = None
    if shards is not None:
        quality = read_epoch_quality(shards, set().union(*(set(v[0]["name"]) for v in loaded.values())))
    records, covariances, notes = {}, {}, []
    for label, (fits, _, covs) in loaded.items():
        joined, said = assemble(fits, table, truth)
        records[label], covariances[label] = add_quality(joined, quality), covs
        notes += [f"{label}: {n}" for n in said]
    records[reference] = add_object_host_sb(records[reference])
    plan_table = None
    if plan is not None:
        plan_table = pd.read_parquet(plan, columns=["name", "position", "offset_arcsec"])
    result = compare_variants(records, covariances, reference, plan_table, n_boot, seed)
    left_out = [r["variant"] for r in coverage.to_dict("records") if not r["used"]]
    partial = [r["variant"] for r in coverage.to_dict("records") if r["used"] and not r["complete"]]
    if partial:
        notes.append(f"PARTIAL: {', '.join(partial)} unfinished; all numbers are on the smaller common set")
    if left_out:
        notes.append(f"left out as incomplete: {', '.join(left_out)}")
    write_comparison(result, coverage, out_dir, notes, figures)
    return result, coverage


# ----------------------------------------------------------------------------------------------------
# Gate 4: completeness
# ----------------------------------------------------------------------------------------------------
def gate_completeness(status, records):
    """Gate 4. One row per kind and band: targets by outcome and the distribution of usable epochs."""
    good = records[usable(records)] if len(records) else records
    n_usable = good.groupby(["name", "band"]).size() if len(good) else pd.Series(dtype=int)
    flagged = (records[records["FLUX_FLAG"].to_numpy(float) > 0].groupby(["name", "band"]).size()
               if len(records) else pd.Series(dtype=int))
    rows, lines = [], []
    for (kind, band), part in status.groupby(["kind", "band"], sort=True):
        done = part[part["status"] == "done"]
        keys = pd.MultiIndex.from_arrays([done["name"], done["band"]])
        epochs = np.array([n_usable.get(k, 0) for k in keys], float)
        flags = np.array([flagged.get(k, 0) for k in keys], float)
        quantile = (lambda q: float(np.quantile(epochs, q))) if len(epochs) else (lambda q: np.nan)
        row = {"kind": kind, "band": band, "listed": len(part), "attempted": int((part["status"] != "not_run").sum()),
               "fitted": len(done), "failed": int((part["status"] == "failed").sum()),
               "skipped": int((part["status"] == "skipped").sum()),
               "not_run": int((part["status"] == "not_run").sum()),
               "targets_with_flags": int((flags > 0).sum()), "flagged_epochs": int(flags.sum()),
               "usable_min": quantile(0), "usable_p16": quantile(0.16), "usable_median": quantile(0.5),
               "usable_p84": quantile(0.84), "usable_max": quantile(1)}
        rows.append(row)
        if row["attempted"]:
            low, high, _ = fraction_verdict(row["failed"], row["attempted"], 0.0, row["attempted"])
            lines.append(gate_line("completeness",
                                   f"{band} {kind}: failed fraction of attempted ({row['fitted']} fitted, "
                                   f"{row['skipped']} skipped, {row['targets_with_flags']} flagged, "
                                   f"{row['not_run']} not run, median usable epochs {row['usable_median']:.0f})",
                                   row["failed"] / row["attempted"], (high - low) / 3.92, np.nan, "info",
                                   row["attempted"], row["attempted"]))
    return {"completeness": pd.DataFrame(rows), "lines": lines}


# ----------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------
def _grid(rows, columns, width=3.4, height=2.7):
    fig, axes = plt.subplots(rows, columns, figsize=(width * columns, height * rows), squeeze=False,
                             constrained_layout=True)
    for ax in axes.flat:
        ax.grid(False)
        for spine in ax.spines.values():
            spine.set_visible(True)
    return fig, axes


def _panel(ax, title, n_text, xlabel, ylabel):
    ax.set_title(title, fontsize=9)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel(ylabel, fontsize=8)
    ax.tick_params(labelsize=7)
    ax.text(0.03, 0.95, n_text, transform=ax.transAxes, va="top", fontsize=7)


def _points(ax, x, y, err, target=(), band_around=None):
    ax.errorbar(x, y, yerr=err, fmt="o", ms=4, color="C0", capsize=2)
    err = np.asarray(err, float)
    if err.ndim == 1:                   # open symbols: one object only, so no error is available
        alone = np.isnan(err)
        ax.plot(np.asarray(x)[alone], np.asarray(y, float)[alone], "o", ms=4, color="C0", mfc="white")
    for value in target:
        ax.axhline(value, color="C3", lw=1, ls="--")
    if band_around is not None:
        ax.axhline(band_around, color="black", lw=0.6)


def _save(fig, path, made):
    fig.savefig(path, dpi=130)
    plt.close(fig)
    made.append(path)


def _histogram(ax, values, title, xlabel):
    values = np.asarray(values, float)
    values = values[np.isfinite(values)]
    bins = np.linspace(-6, 6, 49)
    counts, _ = np.histogram(np.clip(values, -5.99, 5.99), bins)
    centres = 0.5 * (bins[1:] + bins[:-1])
    ax.errorbar(centres, counts, yerr=np.sqrt(counts), fmt="o", ms=2.5, color="C0")
    ax.plot(centres, len(values) * 0.25 * np.exp(-centres ** 2 / 2) / np.sqrt(2 * np.pi), color="C3", lw=1)
    _panel(ax, title, f"N = {len(values)}", xlabel, "epochs per 0.25")


def make_figures(results, out_dir):
    """Write the figures of the results of all gates. Returns the paths."""
    out_dir = pathlib.Path(out_dir)
    made = []
    stars, zero, fakes = results["stars"], results["zero_flux"], results["fakes"]

    if len(stars["floor"]):
        bands = [b for b in BANDS if b in set(stars["floor"]["band"])]
        fig, axes = _grid(2, len(bands))
        for k, band in enumerate(bands):
            floor = stars["floor"][(stars["floor"]["band"] == band) & ~stars["floor"]["bin"].isin(["all", "bright"])]
            _points(axes[0, k], floor["mag"], floor["floor_mmag"], floor["floor_err_mmag"], [TARGET_FLOOR])
            _panel(axes[0, k], f"{band}: repeatability floor", f"N stars = {floor['n_objects'].sum()}",
                   "catalogue magnitude (mag)", "floor (mmag)")
            if len(stars["offset"]):
                off = stars["offset"][(stars["offset"]["band"] == band)
                                      & ~stars["offset"]["bin"].isin(["all", "bright"])]
                _points(axes[1, k], off["mag"], off["offset_mmag"], off["err_mmag"],
                        [TARGET_OFFSET, -TARGET_OFFSET], 0)
                _panel(axes[1, k], f"{band}: fit - catalogue", f"N stars = {off['n_objects'].sum()}",
                       "catalogue magnitude (mag)", "offset (mmag)")
        _save(fig, out_dir / "stars_floor_offset.png", made)

        for column, label in TRENDS:
            trend = stars["trend"][stars["trend"]["variable"] == column] if len(stars["trend"]) else []
            if not len(trend):
                continue
            fig, axes = _grid(1, len(bands))
            for k, band in enumerate(bands):
                part = trend[trend["band"] == band]
                _points(axes[0, k], part["x"], part["median_mmag"], part["err_mmag"], (), 0)
                _panel(axes[0, k], f"{band}: star residuals", f"N epochs = {part['n'].sum()}", label,
                       "median residual (mmag)")
            _save(fig, out_dir / f"stars_trend_{column}.png", made)

        fig, axes = _grid(1, len(bands))
        for k, band in enumerate(bands):
            _histogram(axes[0, k], stars["epochs"].loc[stars["epochs"]["band"] == band, "pull"],
                       f"{band}: stars", "pull (statistical + floor)")
        _save(fig, out_dir / "stars_pull.png", made)

    if len(zero["epochs"]):
        bands = [b for b in BANDS if b in set(zero["epochs"]["band"])]
        fig, axes = _grid(2, len(bands))
        for k, band in enumerate(bands):
            _histogram(axes[0, k], zero["epochs"].loc[zero["epochs"]["band"] == band, "z"],
                       f"{band}: true flux zero", "flux / error")
            if len(zero["host"]):
                part = zero["host"][zero["host"]["band"] == band]
                _points(axes[1, k], part["sb_mag"], part["rms"], part["rms_err"], [1.0])
                _panel(axes[1, k], f"{band}: fakes without light", f"N epochs = {part['n'].sum()}",
                       "host surface brightness (mag/arcsec$^2$)", "pull RMS")
        _save(fig, out_dir / "zero_flux_pull.png", made)

    if len(fakes["bias_mag"]):
        for name, table, x, xlabel in (("fakes_bias_mag", fakes["bias_mag"], "mag", "true magnitude (mag)"),
                                       ("fakes_bias_host", fakes["bias_host"], "sb_mag",
                                        "host surface brightness (mag/arcsec$^2$)")):
            _fake_figure(table, x, "bias_mmag", "bias_err_mmag", [TARGET_BIAS, -TARGET_BIAS], 0, xlabel,
                         "flux bias (mmag)", out_dir / f"{name}.png", made)
        pulls = fakes["pull_host"]
        for errors, name in (("total", "fakes_pull_host_total"), ("fit only", "fakes_pull_host_fit")):
            part = pulls[pulls["errors"] == errors] if len(pulls) else []
            if len(part):
                _fake_figure(part, "sb_mag", "rms", "rms_err", [1.0], None,
                             "host surface brightness (mag/arcsec$^2$)", f"pull RMS, {errors} error",
                             out_dir / f"{name}.png", made)
        if len(fakes["object"]):
            combos = fakes["object"][["inject", "truth"]].drop_duplicates().itertuples(index=False)
            combos = list(combos)
            fig, axes = _grid(1, len(combos))
            for k, (inject, truth) in enumerate(combos):
                o = fakes["object"]
                values = o.loc[(o["inject"] == inject) & (o["truth"] == truth), "pull"]
                _histogram(axes[0, k], values, f"{inject}, {truth}", "pull of light-curve bias")
                axes[0, k].set_ylabel("light curves per 0.25", fontsize=8)
            _save(fig, out_dir / "fakes_object_pull.png", made)

    table = results["completeness"]["completeness"]
    if len(table):
        kinds = sorted(table["kind"].unique())
        fig, axes = _grid(1, len(kinds))
        for k, kind in enumerate(kinds):
            part = table[table["kind"] == kind]
            x = np.arange(len(part))
            low = part["usable_median"] - part["usable_p16"]
            high = part["usable_p84"] - part["usable_median"]
            _points(axes[0, k], x, part["usable_median"], np.nan_to_num([low, high]))
            axes[0, k].set_xticks(x, part["band"])
            _panel(axes[0, k], f"{kind}: usable epochs (16-84%)", f"N fits = {part['fitted'].sum()}", "band",
                   "usable epochs per fit")
        _save(fig, out_dir / "completeness_epochs.png", made)
    return made


def _fake_figure(table, x, y, yerr, targets, zero, xlabel, ylabel, path, made):
    combos = list(table[["inject", "truth"]].drop_duplicates().itertuples(index=False))
    bands = [b for b in (*BANDS, "all") if b in set(table["band"])]
    fig, axes = _grid(len(combos), len(bands))
    for i, (inject, truth) in enumerate(combos):
        for k, band in enumerate(bands):
            part = table[(table["inject"] == inject) & (table["truth"] == truth) & (table["band"] == band)]
            _points(axes[i, k], part[x], part[y], part[yerr], targets, zero)
            _panel(axes[i, k], f"{band}: {inject}, {truth}", f"N epochs = {part['n'].sum()}", xlabel, ylabel)
    _save(fig, path, made)


# ----------------------------------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------------------------------
def run_gates(data, n_boot=200, seed=0, cuts=True):
    """All gates on loaded Data. Returns {gate: dict of tables and "lines"}.

    cuts : also evaluate DEFAULT_CUTS on the stars (reruns gate 1 once per cut)
    """
    records = data.records
    if "CHI2_RATIO" not in records:
        records = add_quality(records)
    stars = gate_stars(records, n_boot, seed)
    stars["outlier_breakdown"] = outlier_breakdown(records, stars["epochs"], min(n_boot, 100), seed)
    stars["outlier_definitions"] = outlier_definitions(records, stars["epochs"], stars["floor"], min(n_boot, 100), seed)
    if cuts:
        stars["quality_cuts"] = quality_cuts(records, n_boot=min(n_boot, 100), seed=seed)
    if "host_sb_obj_mag" not in records:
        records = add_object_host_sb(records)
    fakes = gate_fakes(records, data.covariances, n_boot, seed)
    if (records["kind"] == "fake").any():
        fakes["excess_error"] = excess_error(records)
        fakes["des_context"] = des_context(records, min(n_boot, 100), seed)
        if cuts:
            fakes["quality_cuts"] = fake_quality_cuts(records, n_boot=min(n_boot, 100), seed=seed)
    return {"stars": stars,
            "zero_flux": gate_zero_flux(records, data.covariances, n_boot, seed),
            "fakes": fakes,
            "completeness": gate_completeness(data.status, records)}


def summary_table(results):
    return pd.DataFrame([line for result in results.values() for line in result["lines"]])


def format_summary(summary, notes=()):
    """One line per gate quantity: measured value, uncertainty, target, verdict."""
    out = ["DECam SMP validation gates", ""]
    counts = summary["status"].value_counts().to_dict() if len(summary) else {}
    out.append("verdicts: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    out += [f"note: {n}" for n in notes] + [""]
    for row in summary.to_dict("records"):
        unit = f" {row['unit']}" if row["unit"] else ""
        if np.isfinite(row["target"]):
            nominal = "1 +/- " if ("RMS" in row["quantity"] and row["gate"] != "completeness") else ""
            target = f"target {nominal}{row['target']:g}{unit}"
        else:
            target = "no target"
        out.append(f"[{row['status']}] {row['gate']}: {row['quantity']}: {row['value']:.4g} +/- "
                   f"{row['error']:.2g}{unit}; {target}; n={row['n']}, objects={row['n_objects']}")
    return "\n".join(out) + "\n"


def write_results(data, results, out_dir, figures=True):
    """Write every table as parquet and CSV, gates_summary.txt and the figures. Returns the summary table."""
    out_dir = pathlib.Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = summary_table(results)
    tables = {"gates_summary": summary}
    for gate, result in results.items():
        for name, table in result.items():
            if name == "lines" or (name == "epochs" and gate == "zero_flux"):
                continue
            label = name if name == gate else f"{gate}_{name}"
            tables[label] = table
    for name, table in tables.items():
        if not len(table.columns):
            continue
        table = table.reset_index(drop=True)
        table.to_parquet(out_dir / f"{name}.parquet", index=False)
        table.to_csv(out_dir / f"{name}.csv", index=False)
    (out_dir / "gates_summary.txt").write_text(format_summary(summary, data.notes))
    if figures:
        with matplotlib.rc_context():
            matplotlib.rcdefaults()
            make_figures(results, out_dir)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m campari.decam.gates", description="Validation gates of SMP fits.")
    parser.add_argument("--fits", help="directory written by campari.decam.fit_batch")
    parser.add_argument("--compare", nargs="+", metavar="LABEL=DIR", help="compare fit directories instead")
    parser.add_argument("--reference", help="label the comparison refers to; default the first")
    parser.add_argument("--plan", help="fakes.parquet of the plan, for the gradient set")
    parser.add_argument("--min-coverage", type=float, default=VARIANT_COVERAGE,
                        help="smallest finished fraction of a compared directory")
    parser.add_argument("--targets", required=True, nargs="+", help="csv files with columns name and kind")
    parser.add_argument("--stars", help="star list with catalogue magnitudes")
    parser.add_argument("--fake-truth", help="directory holding faketruth_<expnum>.parquet")
    parser.add_argument("--zpstars", help="directory holding zpstars_<expnum>.parquet (gray terms)")
    parser.add_argument("--shards", help="directory of shard_<expnum>.h5 (observing conditions for quality cuts)")
    parser.add_argument("--no-cuts", action="store_true", help="skip the epoch-quality cut table")
    parser.add_argument("--out-dir", help="default <fits>/gates")
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    if args.compare:
        if not (args.out_dir and args.fake_truth):
            parser.error("--compare needs --out-dir and --fake-truth")
        directories = dict(item.split("=", 1) for item in args.compare)
        _, coverage = run_comparison(directories, args.targets, args.fake_truth, args.out_dir, args.plan, args.shards,
                                     args.reference, tuple(args.bands), min(args.n_boot, 100), args.seed,
                                     figures=not args.no_figures, min_coverage=args.min_coverage)
        print((pathlib.Path(args.out_dir) / "variants_summary.txt").read_text())
        return 0 if coverage["used"].any() else 1
    if not args.fits:
        parser.error("--fits or --compare is required")
    data = load(args.fits, args.targets, args.stars, args.fake_truth, args.zpstars, tuple(args.bands), args.shards)
    if not len(data.records):
        print(f"no fitted stars, blanks or fakes in {args.fits}")
        return 1
    results = run_gates(data, args.n_boot, args.seed, cuts=not args.no_cuts)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(args.fits) / "gates"
    write_results(data, results, out_dir, figures=not args.no_figures)
    print((out_dir / "gates_summary.txt").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

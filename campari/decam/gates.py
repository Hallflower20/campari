"""Validation gates of the DECam scene-model fits: calibration stars, blank sky and injected fakes.

    python -m campari.decam.gates --fits <dir> --targets targets.csv [--stars targets_star.csv]
        [--fake-truth <dir>] [--zpstars <dir>] [--out-dir <dir>]

Only targets of kind "star", "blank" and "fake" are ever read. Fit files are opened by the name of such a target,
never by listing the directory, so supernova outputs in the same directory are not touched.

Gates (Brout et al. 2019, arXiv:1811.02378; Sanchez et al. 2024, arXiv:2406.05046)

1. stars         repeatability floor, offset from the catalogue, trends, pull width, outliers
2. zero flux     pulls on blank positions and on fake epochs without light
3. fakes         bias and pull width against magnitude and host surface brightness; covariance-weighted per object
4. completeness  targets attempted, fitted, flagged and failed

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
                  *(f"magerr_{b}" for b in BANDS)}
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
                        covariances[(name, band)] = {k: f[k] for k in ("flux_cov", "expnum", "ccdnum")}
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


def load(fits_dir, targets, stars=None, fake_truth=None, zpstars=None, bands=BANDS):
    """Everything the gates need. targets and stars are csv paths; fake_truth and zpstars directories."""
    table = read_targets(targets, stars)
    records, status, covariances = read_fits(fits_dir, table, bands)
    truth = None
    if fake_truth is not None:
        truth = read_truth(fake_truth, set(table.loc[table["kind"] == "fake", "name"]))
    zp = read_zpstars(zpstars) if zpstars is not None else None
    records, notes = assemble(records, table, truth, zp)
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
    group : labels sharing one source-variance-per-flux constant (object and band)
    """
    fitted = records["FLUXCAL"].to_numpy(float)
    src = records["FLUXERR_SRC"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        k = np.where(fitted > 0, src ** 2 / fitted, np.nan)
    k = pd.Series(k).groupby(np.asarray(group)).transform("median").fillna(0.0).to_numpy()
    fixed = records["FLUXERR_FIT"].to_numpy(float) ** 2 + records["FLUXERR_HOST"].to_numpy(float) ** 2
    return fixed + k * np.clip(np.asarray(flux, float), 0, None)


# ----------------------------------------------------------------------------------------------------
# Gate 1: stars treated as supernovae
# ----------------------------------------------------------------------------------------------------
def _star_residuals(flux, variance, group, n_groups, floor):
    """Fractional residuals from each star's weighted mean and their pulls, for an added floor (fraction).

    flux and variance are divided by the star's median flux beforehand.
    """
    v = variance + floor ** 2
    median = pd.Series(flux).groupby(group).median().to_numpy()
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


def solve_floor(flux, variance, group, n_groups):
    """Smallest added scatter (fraction of the flux) that brings the robust pull width to 1. 0 if already <= 1."""
    def width(s):
        pull = _star_residuals(flux, variance, group, n_groups, s)[1]
        return MADN * np.median(np.abs(pull[np.isfinite(pull)]))

    if len(flux) == 0:
        return np.nan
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
# Gate 2: true flux zero
# ----------------------------------------------------------------------------------------------------
def _host_sb(records):
    """host_sb_mag, with a measured non-positive surface brightness placed beyond the faintest bin."""
    mag = records["host_sb_mag"].to_numpy(float)
    flux = records["host_sb_fluxcal"].to_numpy(float)
    with np.errstate(invalid="ignore"):
        return np.where(np.isnan(mag) & (flux <= 0), np.inf, mag)


def _sb_bins():
    edges = [-np.inf, *SB_EDGES, np.inf]
    labels = [f"<{SB_EDGES[0]:.0f}", *(f"{lo:.0f}-{hi:.0f}" for lo, hi in zip(SB_EDGES[:-1], SB_EDGES[1:])),
              f">{SB_EDGES[-1]:.0f}"]
    centres = [SB_EDGES[0] - 0.5, *(0.5 * (SB_EDGES[:-1] + SB_EDGES[1:])), SB_EDGES[-1] + 0.5]
    return list(zip(labels, centres, edges[:-1], edges[1:]))


def zero_flux_records(records):
    blank = records["kind"] == "blank"
    fake = (records["kind"] == "fake") & (records["truth_status"] == "zero_flux")
    out = records[(blank | fake) & usable(records)].copy()
    out["z"] = out["FLUXCAL"] / out["FLUXCALERR"]
    out["sb"] = _host_sb(out) if len(out) else []
    return out


def gate_zero_flux(records, covariances=None, n_boot=200, seed=0):
    """Gate 2. Returns dict of tables: pull, host, object, epochs, and the gate lines."""
    sel = zero_flux_records(records)
    lines, rows, host_rows = [], [], []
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
            # The faintest bin includes a host of zero or negative measured brightness (inf).
            part = fakes[(fakes["sb"] >= lo) & ((fakes["sb"] < hi) | (hi == np.inf))]
            if len(part):
                host_rows.append({"band": band, "bin": label, "sb_mag": centre,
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
    return {"pull": pd.DataFrame(rows), "host": pd.DataFrame(host_rows), "object": objects, "epochs": sel,
            "lines": lines}


# ----------------------------------------------------------------------------------------------------
# Covariance-weighted statistic per light curve
# ----------------------------------------------------------------------------------------------------
def object_covariance(part, covariances, name, band, variance_extra):
    """Covariance of the fluxes of the given epochs: fit covariance plus the independent source and host terms.

    part must have EXPNUM, CCDNUM and FLUXERR_FIT. Returns (matrix, True), or a diagonal matrix and False when
    there is no covariance for every row.
    """
    saved = covariances.get((name, band))
    if saved is not None:
        row_of = {(int(e), int(c)): i for i, (e, c) in enumerate(zip(saved["expnum"], saved["ccdnum"]))}
        index = [row_of.get((int(e), int(c))) for e, c in zip(part["EXPNUM"], part["CCDNUM"])]
        if all(i is not None for i in index):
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
    sel = records[(records["kind"] == "fake") & records["truth_status"].isin(["injected", "masked"])
                  & usable(records)].copy()
    sel["t"] = sel[column].astype(float)
    sel = sel[sel["t"] > 0]
    group = sel["name"].astype(str) + "|" + sel["band"].astype(str)
    sel["sigma"] = np.sqrt(error_at_flux(sel, sel["t"], group)) if len(sel) else []
    sel["true_mag"] = FLUXCAL_ZP - 2.5 * np.log10(sel["t"].astype(float))
    sel["z"] = (sel["FLUXCAL"] - sel["t"]) / sel["FLUXCALERR"]
    sel["z_fit"] = (sel["FLUXCAL"] - sel["t"]) / sel["FLUXERR_FIT"]
    sel["sb"] = _host_sb(sel) if len(sel) else []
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
    lines, mag_rows, host_rows, pull_rows, object_parts, summary_rows = [], [], [], [], [], []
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
                    b = part[(part["sb"] >= lo) & ((part["sb"] < hi) | (hi == np.inf))]
                    if not len(b):
                        continue
                    host_rows.append({**keys, "band": band, "bin": label, "sb_mag": centre,
                                      **weighted_bias(b, n_boot, seed)})
                    for errors, column in (("total", "z"), ("fit only", "z_fit")):
                        pull_rows.append({**keys, "band": band, "bin": label, "sb_mag": centre, "errors": errors,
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
            "pull_host": pd.DataFrame(pull_rows),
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
            "n_outlier_objects": int((~keep).sum()), "n": int(objects["n"].sum()),
            "n_objects": int(objects["name"].nunique()), "n_diagonal_only": int((~objects["full_covariance"]).sum())}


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
def run_gates(data, n_boot=200, seed=0):
    """All gates on loaded Data. Returns {gate: dict of tables and "lines"}."""
    records = data.records
    return {"stars": gate_stars(records, n_boot, seed),
            "zero_flux": gate_zero_flux(records, data.covariances, n_boot, seed),
            "fakes": gate_fakes(records, data.covariances, n_boot, seed),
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
    parser.add_argument("--fits", required=True, help="directory written by campari.decam.fit_batch")
    parser.add_argument("--targets", required=True, nargs="+", help="csv files with columns name and kind")
    parser.add_argument("--stars", help="star list with catalogue magnitudes")
    parser.add_argument("--fake-truth", help="directory holding faketruth_<expnum>.parquet")
    parser.add_argument("--zpstars", help="directory holding zpstars_<expnum>.parquet (gray terms)")
    parser.add_argument("--out-dir", help="default <fits>/gates")
    parser.add_argument("--bands", default="griz")
    parser.add_argument("--n-boot", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-figures", action="store_true")
    args = parser.parse_args(argv)

    data = load(args.fits, args.targets, args.stars, args.fake_truth, args.zpstars, tuple(args.bands))
    if not len(data.records):
        print(f"no fitted stars, blanks or fakes in {args.fits}")
        return 1
    results = run_gates(data, args.n_boot, args.seed)
    out_dir = pathlib.Path(args.out_dir) if args.out_dir else pathlib.Path(args.fits) / "gates"
    write_results(data, results, out_dir, figures=not args.no_figures)
    print((out_dir / "gates_summary.txt").read_text())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

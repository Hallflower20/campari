"""Score DECam supernova photometry against DES-SN5YR scene-modelling fluxes, on identical epochs.

The recipe is the one behind the published ``decam_cosmology`` (SFFT) versus DES SMP comparison
(5 seasons, 10 fields, cosmology SNe Ia). It was recovered numerically from that run's tables:

* rows: cosmology-list supernovae with ``PRED_SNR = F_LOO / E_REF_PRED > threshold``, where ``F_LOO`` is
  the leave-one-out prediction from DES fluxes and ``E_REF_PRED`` the DES error expected at that flux.
  No method's own flux enters the selection.
* offset: ``dm = 1085.7 (F_ref - F_method) / F_LOO`` in mmag (+ means the method is fainter).  The
  denominator is the prediction ``F_LOO``, not the epoch's own ``F_ref``.
* median: the lower median.
* magnitude slope: least squares of ``dm`` against ``27.5 - 2.5 log10(F_ref)`` over the rows with
  ``F_ref > 0`` and ``|dm - median(dm)| < 5 NMAD`` (one pass).
* uncertainties: bootstrap over whole supernovae.
* same-night colour: per (SN, band, night) inverse-variance mean of ``dm``, then ``dm(a) - dm(b)`` on
  (SN, night), with the ordinary median.

Other columns of the scores table:

* ``pull_width``: NMAD of ``(F_method - F_ref) / hypot(E_method, E_REF)``.  It is not the pull width of the
  method's errors: the two measurements use the same pixels, so most of their noise is shared and cancels in the
  difference while the denominator adds it twice.  A value near 0.5 is expected, not a sign of too large errors.
* ``iv_mmag``: flux scale ``sum(F_LOO F_method) / sum(F_LOO F_ref)`` in mmag, every epoch with weight 1.  An epoch
  therefore counts as flux squared and a few bright supernovae can set the value.  The published tables hold no such
  number; it was added here.

With ``extra_stats=True`` (``--extra-stats``) ``score_methods`` adds, each error from the supernova bootstrap:

* ``slope_loo``, ``slope_loo_err``: the magnitude slope against ``27.5 - 2.5 log10(F_LOO)``.  ``slope`` regresses
  ``dm`` on a magnitude of ``F_ref``, which also appears in ``dm``, so the DES noise of the epoch makes it negative
  even if there is no trend.  ``F_LOO`` comes from other nights.
* ``iv_err``, ``iv_half_sne``: error of ``iv_mmag``, and the smallest number of supernovae that carry half its
  weight ``sum(w F_LOO^2)``.
* ``iv_w_mmag``, ``iv_w_err``, ``iv_w_half_sne``: the same with ``w = 1 / E_REF_PRED^2``, the DES error expected at
  the predicted flux, which does not depend on the noise of either measurement at the epoch.  An epoch then counts
  as its predicted S/N squared, which still favours the bright ones.
* ``iv_cap_mmag``, ``iv_cap_err``, ``iv_cap_half_sne``: as ``iv_w``, without the epochs that the magnitude slope
  clips (``|dm - median(dm)| >= 5 NMAD``), and with the weights of a supernova scaled down so that its total is at
  most ``IV_SN_CAP`` times the median supernova's.  The cap limits what a bright supernova can do, the clip what a
  grossly wrong flux can do, to which the cap alone gives no protection.  The clip is per method, so this one column
  does not use identical epochs for all methods.

``decam_cosmology.validation.des_score.score_matched_epochs`` is not used for the statistics: it selects
on the scored method's own S/N and drops non-positive fluxes, so two methods would see different epochs.

SFFT fluxes. The authoritative SFFT light curves are the ``export_zp27.5/points.parquet`` tables, used with
``HAS_BASELINE == True``.  ``load_benchmark`` therefore takes ``F_SFFT``/``E_SFFT`` from the export next to
the matched-epoch table by default (``sfft="export"``); a benchmark row that is missing there or has no
baseline gets NaN and leaves the common set.  ``sfft="matched"`` uses the matched-epoch table's own copy,
which reproduces the published numbers by construction.  On the 2026-12-19 tables the two give identical
values on all 144,341 benchmark rows, all of which have a baseline.

DEBASS has no external reference, so ``score_pair`` compares two methods (SMP and SFFT) with each other.

Scene-modelling fits (``campari.decam.fit_batch``) enter through ``collect_fits``.  Where the other side is a
nightly value, the night's exposures are combined with their covariance: ``(1' C^-1 f) / (1' C^-1 1)``, with
variance ``1 / (1' C^-1 1)``.  ``C`` is the saved flux covariance with ``FLUXCALERR**2`` on its diagonal,
because the saved matrix holds the fit (and position) terms only, not the source and host photon noise.

Two options change the nightly combination; both are off by default.

* ``collect_fits(total_covariance=True)`` (``--total-covariance``) takes ``C`` from ``flux_cov_total``, which fits
  with the error model on hold next to ``flux_cov``.  It adds, off the diagonal, the errors that exposures share
  (``campari.decam.errors``: the scene, and the flux scale on the host); ``flux_cov`` has only their variances, on
  the diagonal of ``FLUXCALERR**2``.
* ``common_flux=True`` (``--common-source-flux``, with ``collect_fits(source_terms=True)``).  ``FLUXCALERR`` holds
  the supernova's own photon noise at the noisy fitted flux of each exposure, so an exposure that fluctuated low
  gets more weight and the nightly mean is biased low (faint).  The night is combined, the source term of every
  exposure is evaluated again at that mean, and the night is combined again.  The returned error is the second
  one.  The position term, which also grows with the fitted flux, is left as it is.

    python -m campari.decam.scoring des    --fits <dir> [--fields S1 C3] [--out <dir>] ...
    python -m campari.decam.scoring debass --fits <dir> [--ladder delve-ps1] [--out <dir>] ...

Both need the window table of the fits (``--windows``) and by default leave out every supernova that its blind
columns mark (see ``excluded_targets``); ``--include-flagged`` keeps them.

Both refuse to compare supernova fluxes without ``--i-confirm-settings-are-frozen <tag>``, which is recorded in
the output; ``--dry-run`` needs no tag and reads no fluxes, only fit markers, epoch keys and quality flags.
"""

# Standard Library
import argparse
import json
import sys
from pathlib import Path
from typing import NamedTuple

# Common Library
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Astronomy Library
from decam_cosmology.blinding import assert_blind_columns, assert_blind_path
from decam_cosmology.config import data_file
from decam_cosmology.photometry.snana_export import deduplicate_same_exposure_rows
from decam_cosmology.validation.des_score import (
    flux_ratio_to_mmag,
    iv_flux_scale_slope,
    leave_one_out_prediction,
)
from snappl.logger import SNLogger

from campari.decam.windows import read_windows

VALIDATION = Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation")
DEFAULT_BENCHMARK = VALIDATION / "des-5yr-harmonized-20261219" / "des10_5yr_2013_2017_matched_epochs.parquet"
EXPORT_POINTS = Path("export_zp27.5") / "points.parquet"
DEBASS_TREES = {
    "des-dr11-dr10-ps1": VALIDATION / "debass-560sn-complete-20261220",
    "delve-ps1": VALIDATION / "debass-560sn-delve-dr2-20261221",
}

# benchmark column -> name used here
BENCHMARK_COLUMNS = {
    "DES_SNID": "SNID",
    "band": "band",
    "FIELD": "FIELD",
    "night": "NIGHT",
    "EXPNUM": "EXPNUM",
    "CCDNUM": "CCDNUM",
    "MJD_des": "MJD",
    "kind": "kind",
    "match": "match",
    "n_exp": "n_exp",
    "FLUXCAL": "F_REF",
    "FLUXCALERR": "E_REF",
    "F_LOO": "F_LOO",
    "E_DES_P": "E_REF_PRED",
    "PRED_SNR": "PRED_SNR",
    "FLUX_OURS_BASESUB": "F_SFFT",
    "FLUXERR_OURS_BASESUB": "E_SFFT",
    # keys into the export table, whose SNID is the request id REQ
    "REQ": "REQ",
    "BATCH": "BATCH",
    "dir": "dir",
    "det": "det",
}
EXPORT_KEY = ["REQ", "BATCH", "band", "dir", "det"]
SFFT = ("F_SFFT", "E_SFFT")

MMAG = 2500.0 / np.log(10.0)
ZP_FLUXCAL = 27.5
BANDS = ("griz", "g", "r", "i", "z")
COLOURS = (("g", "r"), ("r", "i"), ("i", "z"), ("g", "i"), ("r", "z"))
THRESHOLDS = (5, 10)
SLOPE_CLIP_NMAD = 5.0
# Largest total weight of one supernova in ``iv_cap_mmag``, in units of the median supernova's.
IV_SN_CAP = 3.0
# Per-exposure columns that ``collect_fits(source_terms=True)`` adds: the source term of FLUXCALERR, and its variance
# per unit flux.
SOURCE_COLUMNS = ["FLUXERR_SRC", "SRC_PER_FLUX"]
N_BOOT = 1000
SEED = 20261208
# Two single exposures are the same one if their MJDs agree to this (DECam readout alone is ~2.3e-4 d).
MJD_TOLERANCE = 5e-4


def load_benchmark(table=DEFAULT_BENCHMARK, cid_list=None, sfft="export", export=None, psf_chromatic=False):
    """Load the cosmology-list rows of the matched-epoch table, reading only the columns needed.

    Parameters
    ----------
    table : path
        The matched-epoch parquet file.
    cid_list : path, optional
        DES-SN5YR identifier list (CID, IDSURVEY); default is the copy shipped with ``decam_cosmology``.
    sfft : {"export", "matched"}
        Where ``F_SFFT``/``E_SFFT`` come from (see the module docstring).
    export : path, optional
        Export points table; default ``export_zp27.5/points.parquet`` beside ``table``.
    psf_chromatic : bool
        Apply the star-calibrated chromatic PSF-shape correction symmetrically to ``F_SFFT``/``E_SFFT`` (evaluated on
        SFFT's own ``g - i`` fluxes with identical clamping) and store ``attrs["chrom_stats"]``.

    Returns
    -------
    DataFrame
        One row per benchmark epoch with the columns in ``BENCHMARK_COLUMNS`` (renamed).
    """
    columns = list(BENCHMARK_COLUMNS)
    if psf_chromatic:
        schema = set(pq.read_schema(assert_blind_path(table)).names)
        missing_chrom = {"AIRMASS", "FWHM"} - schema
        if missing_chrom:
            raise ValueError(f"{table} lacks {sorted(missing_chrom)} required for psf_chromatic=True")
        columns += ["AIRMASS", "FWHM"]
    frame = _des_field(_read_benchmark_columns(table, columns).rename(columns=BENCHMARK_COLUMNS))
    cid_path = assert_blind_path(cid_list or data_file("des_sn5yr_hd_cids.csv"))
    cids = pd.read_csv(cid_path, comment="#", dtype=str)
    assert_blind_columns(cids.columns)
    keep = set(cids.loc[cids["IDSURVEY"] == "10", "CID"].str.strip())
    frame["SNID"] = frame["SNID"].astype(str).str.strip()
    frame = frame.loc[frame["SNID"].isin(keep)].reset_index(drop=True)
    if sfft == "export":
        frame = _sfft_from_export(frame, export or Path(table).parent / EXPORT_POINTS)
    elif sfft != "matched":
        raise ValueError(f"sfft must be 'export' or 'matched', not {sfft!r}")
    out = frame.drop(columns=["dir"])
    if psf_chromatic:
        out, sfft_stats = _apply_table_psf_chromatic(out, flux_col="F_SFFT", err_col="E_SFFT", label="sfft")
        out = out.drop(columns=["AIRMASS", "FWHM"])
        out.attrs["chrom_stats"] = sfft_stats
    return out


# The DES field (C3, S1, ...) of every row. In the 2026-12-19 matched-epoch table the column FIELD holds the name of
# the pipeline's pointing for the seasons 2013 and 2014 ("P052648m28100-x2013-2014") and the DES field only from 2015
# on, so a cut on FIELD silently dropped two seasons.
DES_FIELD_COLUMN = "FIELD_des"


def _read_benchmark_columns(table, columns):
    """The named columns of a matched-epoch table, with the DES field column added if the table has one."""
    table = assert_blind_path(table)
    if DES_FIELD_COLUMN in pq.read_schema(table).names and DES_FIELD_COLUMN not in columns:
        columns = list(columns) + [DES_FIELD_COLUMN]
    assert_blind_columns(columns)
    return pq.read_table(table, columns=columns).to_pandas()


def _des_field(frame):
    """FIELD becomes the DES field; the table's own FIELD (a pointing name in some seasons) is kept as POINTING."""
    if DES_FIELD_COLUMN in frame:
        frame["POINTING"] = frame["FIELD"]
        frame["FIELD"] = frame.pop(DES_FIELD_COLUMN)
    return frame


def _sfft_from_export(frame, export):
    """Replace ``F_SFFT``/``E_SFFT`` by the export table's values where it has a baseline, NaN elsewhere."""
    columns = ["SNID", "BATCH", "band", "dir", "det", "FLUX_OURS_BASESUB", "FLUXERR_OURS_BASESUB", "HAS_BASELINE"]
    assert_blind_columns(columns)
    points = pq.read_table(
        assert_blind_path(export), columns=columns, filters=[("SNID", "in", sorted(set(frame["REQ"])))]
    ).to_pandas()
    points = points.loc[points["HAS_BASELINE"] == True].rename(columns={"SNID": "REQ"})  # noqa: E712
    values = frame[EXPORT_KEY].merge(
        points[EXPORT_KEY + ["FLUX_OURS_BASESUB", "FLUXERR_OURS_BASESUB"]],
        on=EXPORT_KEY,
        how="left",
        validate="many_to_one",
    )
    frame["F_SFFT"] = values["FLUX_OURS_BASESUB"].to_numpy(float)
    frame["E_SFFT"] = values["FLUXERR_OURS_BASESUB"].to_numpy(float)
    return frame


def night_of(mjd):
    """Observing night 'YYYY-MM-DD' (CTIO) of each MJD: the calendar date of ``floor(MJD - 0.5)``."""
    day = np.floor(np.asarray(mjd, dtype=float) - 0.5).astype("int64")
    return (np.datetime64("1858-11-17") + day.astype("timedelta64[D]")).astype(str)


class FitCollection(NamedTuple):
    """Scene-modelling fits read by ``collect_fits``.

    table : usable in-window epochs, one row per exposure: SNID, band, EXPNUM, CCDNUM, det, MJD, NIGHT, kind and
        (unless keys only) FLUXCAL, FLUXCALERR
    summary : one row per (target, band): status and the epochs kept and dropped by reason
    covariances : {(SNID, band): (flux_cov, expnum, ccdnum)}
    epochs : every epoch of every fit table with its ``reason`` ("kept" or why not)
    digests : the config digests of the fits
    excluded : {SNID: reasons} of the fitted supernovae left out of ``table`` (see ``excluded_targets``)
    """

    table: pd.DataFrame
    summary: pd.DataFrame
    covariances: dict
    epochs: pd.DataFrame
    digests: tuple
    excluded: dict
    chrom_stats: dict | None = None


# column of the window table -> the value that leaves a supernova out
EXCLUSION_FLAGS = {"has_pipeline_window": False, "coherent_dark_light": True, "dark_light_flag": True}
MOVING_STAR_COLUMNS = ("mstar_pm_flag", "MSTAR_PM_FLAG")


def excluded_targets(windows, exclude_moving_stars=False):
    """{name: "reason;reason"} of the supernovae of a window table that are left out of comparisons.

    Parameters
    ----------
    windows : path, DataFrame or list of them
        As written by ``campari.decam.windows``.
    exclude_moving_stars : bool
        Also exclude targets marked by a Gaia high-proper-motion neighbour column (``mstar_pm_flag`` or
        ``MSTAR_PM_FLAG``) when present in ``windows``.

    A supernova whose static scene holds its own light, or whose window sits on the wrong season, gets a biased
    scene-model flux through no fault of the method.  The exclusion is by these blind columns and nothing else:
    ``has_pipeline_window`` false, ``coherent_dark_light`` true, ``dark_light_flag`` true (and optionally
    ``mstar_pm_flag`` true, from Gaia proper motions only).  No DES or SMP flux and no comparison enters them.
    """
    table = read_windows(windows)
    missing = [column for column in EXCLUSION_FLAGS if column not in table]
    if missing:
        raise ValueError(f"window table lacks {missing}: build it with campari.decam.windows (or add the columns with "
                         "windows.dark_light), or include flagged targets explicitly")
    table = table[table["kind"] == "sn"]
    out = {}
    for column, bad in EXCLUSION_FLAGS.items():
        if table[column].isna().any():
            raise ValueError(f"window table has supernovae without a value of {column}")
        reason = f"no_{column[4:]}" if column == "has_pipeline_window" else column
        for name in table.loc[table[column].astype(bool) == bad, "name"]:
            out[name] = f"{out[name]};{reason}" if name in out else reason
    if exclude_moving_stars:
        pm_cols = [c for c in MOVING_STAR_COLUMNS if c in table]
        if not pm_cols:
            raise ValueError(f"exclude_moving_stars=True needs one of {MOVING_STAR_COLUMNS} in the window table "
                             "(build windows with --gaia-pm)")
        pm_flag = table[pm_cols[0]].fillna(False).astype(bool)
        for name in table.loc[pm_flag, "name"]:
            out[name] = f"{out[name]};mstar_pm_flag" if name in out else "mstar_pm_flag"
    return out


DROP_REASONS = ("out_of_window", "rejected", "flagged", "bad_flux", "bad_error")
FIT_KEYS = ["MJD", "EXPNUM", "CCDNUM", "DETPOS", "IN_WINDOW", "FLUX_FLAG"]


def collect_fits(fits_dirs, names=None, kinds=None, targets=None, bands="griz", keys_only=False,
                 allow_mixed_config=False, windows=None, include_flagged=False, total_covariance=False,
                 source_terms=False, exclude_moving_stars=False, psf_chromatic=False,
                 include_dark_epochs=False):
    """Read ``campari.decam.fit_batch`` outputs into the tables the scorer takes.

    Parameters
    ----------
    fits_dirs : path or list of paths
        Fit output directories.  A (target, band) may be in one of them only.
    names : list of str, optional
        Target names (the DES SNID as a string for DES).  Only their files are opened.  Default: every marker.
    kinds : list of str, optional
        Keep fits whose marker has one of these kinds ("sn", "star", "blank", "fake").
    targets : DataFrame or path to csv, optional
        A target list with a ``name`` column; restricts like ``names``.
    bands : str
        Band letters.
    keys_only : bool
        Read no flux or error column and no covariance; epochs are then judged by window and flags only.
    allow_mixed_config : bool
        Accept fits with different config digests.
    windows : path, DataFrame or list of them, optional
        The window table of the fits.  Required if any of the fits is of kind "sn", unless ``include_flagged``.
    include_flagged : bool
        Keep the supernovae that ``excluded_targets`` would leave out, and those not in the window table.
    total_covariance : bool
        Put ``flux_cov_total`` in ``covariances`` where the file has it (else ``flux_cov``, with a log message).
    source_terms : bool
        Add the columns ``SOURCE_COLUMNS`` to ``table`` and ``epochs``, for ``common_flux`` in ``combine_epochs``.
        ``SRC_PER_FLUX`` is ``FLUXERR_SRC^2 / FLUXCAL``, a constant of the exposure; where the fitted flux is not
        positive it is the median of the target and band.

    Returns
    -------
    FitCollection
        An epoch is usable if it is in the fit window, USED (when the column exists), has FLUX_FLAG <= 0
        (0 good, -1 the dense solver, which does not check), a finite flux and a positive finite error.
    """
    fits_dirs = [Path(d) for d in ([fits_dirs] if isinstance(fits_dirs, (str, Path)) else fits_dirs)]
    for directory in fits_dirs:
        if not directory.is_dir():
            raise FileNotFoundError(f"No fit directory {directory}")
    if targets is not None:
        if not isinstance(targets, pd.DataFrame):
            targets = pd.read_csv(targets, usecols=["name"], dtype=str)
        listed = list(targets["name"].astype(str).str.strip())
        names = listed if names is None else sorted(set(listed) & {str(n) for n in names})

    markers = {}
    for directory in fits_dirs:
        if names is None:
            paths = sorted(directory.glob("*_[a-zA-Z].json"))
        else:
            paths = [directory / f"{name}_{band}.json" for name in dict.fromkeys(map(str, names)) for band in bands]
        for path in paths:
            name, band = path.stem.rsplit("_", 1)
            if band not in bands or not path.exists():
                continue
            if (name, band) in markers:
                raise ValueError(f"{name} {band} is fitted in {markers[name, band][0]} and in {directory}")
            try:
                marker = json.loads(path.read_text())
            except json.JSONDecodeError:
                marker = {"status": "failed", "message": "unreadable marker"}
            markers[name, band] = (directory, marker)
    if kinds is not None:
        markers = {key: value for key, value in markers.items() if value[1].get("kind") in set(kinds)}

    digests = tuple(sorted({str(m["config_digest"]) for _, m in markers.values() if m.get("config_digest")}))
    if len(digests) > 1 and not allow_mixed_config:
        raise ValueError(f"fits with different config digests {digests}; pass allow_mixed_config to mix them")

    summary, parts, covariances = [], [], {}
    source_terms = source_terms and not keys_only
    without_total = 0
    for (name, band), (directory, marker) in markers.items():
        status, message = str(marker.get("status", "failed")), str(marker.get("message", ""))
        record = {"SNID": name, "band": band, "kind": marker.get("kind", ""), "status": status, "message": message,
                  "n_epochs": 0, "n_kept": 0, **{reason: 0 for reason in DROP_REASONS}}  # fmt: skip
        table_path = directory / f"{name}_{band}.parquet"
        if status == "done" and not table_path.exists():
            record["status"], record["message"] = "failed", "marker says done but there is no table"
        if record["status"] == "done":
            available = set(pq.read_schema(table_path).names)
            columns = FIT_KEYS + (["USED"] if "USED" in available else [])
            columns += [] if keys_only else ["FLUXCAL", "FLUXCALERR"]
            use_dark = bool(include_dark_epochs and (not keys_only) and {"DARK_FLUX", "DARK_FLUXERR"} <= available)
            if use_dark:
                columns += ["DARK_FLUX", "DARK_FLUXERR"]
            columns += ["FLUXERR_SRC"] if source_terms else []
            if psf_chromatic and not keys_only:
                missing_chrom = {"AIRMASS", "FWHM"} - available
                if missing_chrom:
                    raise ValueError(f"{table_path} lacks {sorted(missing_chrom)} required for psf_chromatic=True")
                columns += ["AIRMASS", "FWHM"]
            assert_blind_columns(columns)
            frame = pq.read_table(table_path, columns=columns).to_pandas()
            if use_dark:
                out_w = ~frame["IN_WINDOW"].to_numpy(bool)
                ok_d = out_w & np.isfinite(frame["DARK_FLUX"].to_numpy(float)) & (frame["DARK_FLUXERR"].to_numpy(float) > 0)
                if ok_d.any():
                    frame.loc[ok_d, "FLUXCAL"] = frame.loc[ok_d, "DARK_FLUX"]
                    frame.loc[ok_d, "FLUXCALERR"] = frame.loc[ok_d, "DARK_FLUXERR"]
                eff_in_win = frame["IN_WINDOW"].to_numpy(bool) | ok_d
            else:
                eff_in_win = frame["IN_WINDOW"].to_numpy(bool)
            if source_terms:
                frame["SRC_PER_FLUX"] = _source_per_flux(frame)
            conditions = [~eff_in_win]
            conditions.append(~frame["USED"].to_numpy(bool) if "USED" in frame else np.zeros(len(frame), bool))
            conditions.append(frame["FLUX_FLAG"].to_numpy(float) > 0)
            if not keys_only:
                conditions.append(~np.isfinite(frame["FLUXCAL"].to_numpy(float)))
                error = frame["FLUXCALERR"].to_numpy(float)
                conditions.append(~(np.isfinite(error) & (error > 0)))
            frame["reason"] = np.select(conditions, DROP_REASONS[: len(conditions)], "kept")
            frame["SNID"], frame["band"] = name, band
            parts.append(frame)
            counts = frame["reason"].value_counts()
            record.update(n_epochs=len(frame), n_kept=int(counts.get("kept", 0)))
            record.update({reason: int(counts.get(reason, 0)) for reason in DROP_REASONS})
            cov_path = directory / f"{name}_{band}_cov.npz"
            if not keys_only and cov_path.exists():
                with np.load(cov_path) as f:
                    matrix = "flux_cov_total" if total_covariance and "flux_cov_total" in f.files else "flux_cov"
                    without_total += total_covariance and matrix == "flux_cov"
                    covariances[name, band] = (f[matrix], f["expnum"], f["ccdnum"])
        summary.append(record)

    if without_total:
        SNLogger.warning(f"{without_total} of {len(covariances)} covariance files have no flux_cov_total; flux_cov used")

    excluded = {}
    supernovae = sorted({name for (name, _), (_, marker) in markers.items() if marker.get("kind") == "sn"})
    if supernovae and not include_flagged:
        if windows is None:
            raise ValueError("supernova fits need their window table to leave out flagged targets; give windows, or "
                             "include_flagged=True")
        flagged = excluded_targets(windows, exclude_moving_stars=exclude_moving_stars)
        listed = set(read_windows(windows)["name"])
        excluded = {n: flagged.get(n, "not_in_window_table") for n in supernovae if n in flagged or n not in listed}
    for name in dict.fromkeys(map(str, names or [])):
        for band in bands:
            if (name, band) not in markers and kinds is None:
                summary.append({"SNID": name, "band": band, "kind": "", "status": "missing", "message": "",
                                "n_epochs": 0, "n_kept": 0, **{reason: 0 for reason in DROP_REASONS}})  # fmt: skip

    fluxes = [] if keys_only else ["FLUXCAL", "FLUXCALERR"]
    fluxes += SOURCE_COLUMNS if source_terms else []
    chrom_cols = ["AIRMASS", "FWHM"] if (psf_chromatic and not keys_only) else []
    columns = ["SNID", "band", "EXPNUM", "CCDNUM", "det", "MJD", "NIGHT", "kind", *fluxes]
    if parts:
        epochs = pd.concat(parts, ignore_index=True).rename(columns={"DETPOS": "det"})
    else:
        epochs = pd.DataFrame(columns=["SNID", "band", "EXPNUM", "CCDNUM", "det", "MJD", "reason", *fluxes, *chrom_cols])
    epochs["NIGHT"] = night_of(epochs["MJD"])
    epochs["kind"] = "single"
    kept_mask = (epochs["reason"] == "kept") & ~epochs["SNID"].isin(list(excluded))
    chrom_stats = None
    if psf_chromatic and not keys_only:
        table_work = epochs.loc[kept_mask, [*columns, *chrom_cols]].reset_index(drop=True)
        table, covariances, chrom_stats = _apply_psf_chromatic(table_work, covariances, columns)
    else:
        table = epochs.loc[kept_mask, columns].reset_index(drop=True)
    summary_columns = ["SNID", "band", "kind", "status", "message", "n_epochs", "n_kept", *DROP_REASONS]
    summary = pd.DataFrame(summary, columns=summary_columns)
    summary["excluded"] = summary["SNID"].map(excluded).fillna("")
    return FitCollection(table, summary, covariances, epochs, digests, excluded, chrom_stats)


def _compute_psf_chromatic_correction(table, flux_col, err_col, label="smp"):
    """Evaluate star-calibrated chromatic PSF-shape correction (`PSFCOL2_20261214_REDO_AP5_FE`) and epoch counts.

    Provenance & caveats:
        Coefficients in `decam_cosmology.calibration.chromatic.PSF_CHROM_COEFFS` (`PSFCOL2_20261214_REDO_AP5_FE`) were
        fitted in `DECAM_FOLLOWUP_COSMOLOGY/scripts/psf_colour_refit.py` (`config/psf_colour_coeffs_20261214.json`,
        commit `3365efe2`) on `apstars.parquet` (`387,378` isolated, unsaturated, unflagged FGCM calibration stars with
        `17 <= mag_std < 20.5` and `0.2 < g - i < 3.2` across the 70% training exposure split; zero supernova data used)
        to forced-PSF minus 5-FWHM aperture residuals `D = 2500 * log10(fap5 / flux)`. Caveats documented in
        `RESULTS_batch1_redo_localbkg_2026-12-14.md` Sec. C: (1) on the 30% held-out exposure split, the model reduces
        the g-band PSF-minus-aperture slope (`-8.1..-15.9 -> -0.7..-5.6 mmag/mag`) without meeting the strict
        `|slope| <= 0.3 mmag/mag` per-cell target; (2) the lookup is star-keyed on broadband `g - i` (smooth stellar
        SEDs vs broad SN Ia spectral features) and leaves epochs without `S/N >= 5` `g` and `i` within 5 days
        uncorrected (`dm = 0`), with exact partition counts recorded in `stats`. Blue peak SNe Ia (`g - i < 0.2`) are
        clamped to the stellar calibration boundary `[0.2, 3.2]` rather than dropped.
    """
    from decam_cosmology.calibration.chromatic import (
        PSF_CHROM_COEFFS,
        PSF_CHROM_FLAG_LOW_SNR,
        PSF_CHROM_FLAG_NO_COLOUR,
        estimate_own_gi_colour,
        psf_shape_chromatic_mmag,
    )

    n_total = len(table)
    if n_total == 0:
        empty = np.zeros(0, dtype=float)
        stats = {"model_id": str(PSF_CHROM_COEFFS["version"]), "n_chrom_total": 0, "n_chrom_corrected": 0,
                 "n_chrom_unclamped": 0, "n_chrom_clamped_blue": 0, "n_chrom_clamped_other": 0,
                 "n_chrom_low_snr": 0, "n_chrom_no_colour": 0, "n_chrom_bad_input": 0}
        return empty, empty, stats

    work = table.assign(FLUX_OURS_BASESUB=table[flux_col], FLUXERR_OURS_BASESUB=table[err_col])
    gi, gie, _, flag = estimate_own_gi_colour(
        work, flux_col="FLUX_OURS_BASESUB", err_col="FLUXERR_OURS_BASESUB",
        object_col="SNID", band_col="band", mjd_col="MJD",
    )
    gi_lo, gi_hi = (float(x) for x in PSF_CHROM_COEFFS["gi_range"])
    tz_lo, tz_hi = (float(x) for x in PSF_CHROM_COEFFS["tanz_range"])
    fw_lo, fw_hi = (float(x) for x in PSF_CHROM_COEFFS["fwhm_as_range"])
    pixscale = float(PSF_CHROM_COEFFS["pixscale"])
    known_bands = set(PSF_CHROM_COEFFS["bands"])

    am = table["AIRMASS"].to_numpy(float)
    fw_as = table["FWHM"].to_numpy(float) * pixscale
    bands_arr = table["band"].astype(str).str.strip().to_numpy()
    known_band = np.isin(bands_arr, list(known_bands))

    no_colour = (flag & PSF_CHROM_FLAG_NO_COLOUR) != 0
    low_snr = (~no_colour) & ((flag & PSF_CHROM_FLAG_LOW_SNR) != 0)
    has_colour = (~no_colour) & (~low_snr)
    valid = has_colour & np.isfinite(gi) & np.isfinite(am) & (am >= 1.0) & np.isfinite(fw_as) & known_band
    bad_input = has_colour & (~valid)

    with np.errstate(invalid="ignore"):
        tanz = np.where(np.isfinite(am) & (am >= 1.0), np.sqrt(np.maximum(am * am - 1.0, 0.0)), np.nan)
    clamped_blue = valid & (gi < gi_lo)
    clamped_other = valid & ((gi > gi_hi) | (tanz < tz_lo) | (tanz > tz_hi) | (fw_as < fw_lo) | (fw_as > fw_hi))

    gi_clamped = np.clip(gi, gi_lo, gi_hi)
    am_clamped = np.clip(am, max(1.0, float(np.hypot(1.0, tz_lo))), float(np.hypot(1.0, tz_hi)))
    fw_clamped = np.clip(fw_as, fw_lo, fw_hi)

    dm = np.zeros(n_total, dtype=float)
    dm_err = np.zeros(n_total, dtype=float)
    for band in pd.unique(bands_arr):
        sel = (bands_arr == band) & valid
        if not sel.any():
            continue
        v_mmag, e_mmag = psf_shape_chromatic_mmag(
            str(band), gi_clamped[sel], am_clamped[sel], fwhm_arcsec=fw_clamped[sel],
            g_minus_i_err=np.nan_to_num(gie[sel], nan=0.0), enforce_range=False,
        )
        dm[sel] = np.nan_to_num(np.asarray(v_mmag, float) / 1000.0, nan=0.0)
        dm_err[sel] = np.nan_to_num(np.asarray(e_mmag, float) / 1000.0, nan=0.0)

    stats = {
        "model_id": str(PSF_CHROM_COEFFS["version"]),
        "n_chrom_total": int(n_total),
        "n_chrom_corrected": int(valid.sum()),
        "n_chrom_unclamped": int((valid & ~clamped_blue & ~clamped_other).sum()),
        "n_chrom_clamped_blue": int(clamped_blue.sum()),
        "n_chrom_clamped_other": int(clamped_other.sum()),
        "n_chrom_low_snr": int(low_snr.sum()),
        "n_chrom_no_colour": int(no_colour.sum()),
        "n_chrom_bad_input": int(bad_input.sum()),
    }
    SNLogger.info(
        f"psf_chromatic ({label}, {stats['model_id']}): total={stats['n_chrom_total']} "
        f"corrected={stats['n_chrom_corrected']} (unclamped={stats['n_chrom_unclamped']}, "
        f"clamped_blue={stats['n_chrom_clamped_blue']}, clamped_other={stats['n_chrom_clamped_other']}) "
        f"uncorrected_low_snr={stats['n_chrom_low_snr']} uncorrected_no_colour={stats['n_chrom_no_colour']} "
        f"bad_input={stats['n_chrom_bad_input']}"
    )
    return dm, dm_err, stats


def _apply_table_psf_chromatic(table, flux_col="FLUXCAL", err_col="FLUXCALERR", label="sfft"):
    """Apply `_compute_psf_chromatic_correction` to `(flux_col, err_col)` of a method DataFrame."""
    dm, dm_err, stats = _compute_psf_chromatic_correction(table, flux_col, err_col, label=label)
    scale = 10.0 ** (0.4 * dm)
    flux_corr = table[flux_col].to_numpy(float) * scale
    err_corr = np.hypot(table[err_col].to_numpy(float) * scale,
                        (0.4 * np.log(10.0)) * np.abs(flux_corr) * dm_err)
    out = table.copy()
    out[flux_col] = flux_corr
    out[err_col] = err_corr
    return out, stats


def _apply_psf_chromatic(table, covariances, keep_columns):
    """Apply star-calibrated chromatic PSF-shape correction from campari's own observed g-i light-curve colours."""
    dm, dm_err, stats = _compute_psf_chromatic_correction(table, "FLUXCAL", "FLUXCALERR", label="smp")
    scale = 10.0 ** (0.4 * dm)
    flux_corr = table["FLUXCAL"].to_numpy(float) * scale
    err_corr = np.hypot(table["FLUXCALERR"].to_numpy(float) * scale,
                        (0.4 * np.log(10.0)) * np.abs(flux_corr) * dm_err)
    updated_cov = dict(covariances)
    if updated_cov:
        scaled = table.assign(_scale=scale)
        for (snid, band), grp in scaled.groupby(["SNID", "band"], sort=False):
            entry = updated_cov.get((snid, band))
            if entry is None:
                continue
            mat, expnum, ccdnum = entry
            s_map = {(int(e), int(c)): float(s) for e, c, s in zip(grp["EXPNUM"], grp["CCDNUM"], grp["_scale"])}
            vec = np.array([s_map.get((int(e), int(c)), 1.0) for e, c in zip(expnum, ccdnum)], dtype=float)
            updated_cov[snid, band] = (mat * np.outer(vec, vec), expnum, ccdnum)
    out = table.copy()
    out["FLUXCAL"] = flux_corr
    out["FLUXCALERR"] = err_corr
    if "SRC_PER_FLUX" in out:
        out["FLUXERR_SRC"] = out["FLUXERR_SRC"].to_numpy(float) * scale
        out["SRC_PER_FLUX"] = out["SRC_PER_FLUX"].to_numpy(float) * scale
    return out[keep_columns].reset_index(drop=True), updated_cov, stats


def _source_per_flux(frame):
    """FLUXERR_SRC^2 / FLUXCAL of each epoch of one fit table; its median where the flux is not positive."""
    flux, source = frame["FLUXCAL"].to_numpy(float), frame["FLUXERR_SRC"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where((flux > 0) & np.isfinite(source), source**2 / flux, np.nan)
    known = ratio[np.isfinite(ratio)]
    return np.where(np.isfinite(ratio), ratio, np.median(known) if len(known) else 0.0)


def _night_covariance(group, covariances, variance=None):
    """Covariance of the rows of ``group`` (one SN and band), or None if it cannot be had.

    ``variance`` replaces ``FLUXCALERR**2`` on the diagonal.
    """
    entry = covariances.get((group["SNID"].iloc[0], group["band"].iloc[0]))
    if entry is None:
        return None
    matrix, expnum, ccdnum = entry
    index = {key: i for i, key in enumerate(zip(expnum.tolist(), ccdnum.tolist()))}
    try:
        rows = [index[key] for key in zip(group["EXPNUM"].astype(int), group["CCDNUM"].astype(int))]
    except KeyError:
        return None
    covariance = matrix[np.ix_(rows, rows)].astype(float)
    np.fill_diagonal(covariance, group["FLUXCALERR"].to_numpy(float) ** 2 if variance is None else variance)
    return covariance if np.all(np.isfinite(covariance)) else None


def combine_epochs(group, covariances=None, common_flux=False):
    """Minimum-variance mean of the fluxes of one SN, band and night.

    Parameters
    ----------
    group : DataFrame
        SNID, band, FLUXCAL, FLUXCALERR, and EXPNUM and CCDNUM if ``covariances`` is given.
    covariances : dict, optional
        ``FitCollection.covariances``.  None means the epochs are independent (inverse-variance mean).
    common_flux : bool
        Evaluate the source photon noise of all exposures at the mean flux of the night (two passes, see the module
        docstring).  Needs the columns ``SOURCE_COLUMNS``; single epochs are returned as they are.

    Returns
    -------
    flux, err, weighting
        ``weighting`` is "single" (one epoch), "covariance", "diagonal" (no covariances given) or
        "diagonal_fallback" (covariances given but none usable for these epochs: missing, or not positive
        definite).
    """
    flux = group["FLUXCAL"].to_numpy(float)
    variance = group["FLUXCALERR"].to_numpy(float) ** 2
    if len(flux) == 1:
        return float(flux[0]), float(np.sqrt(variance[0])), "single"
    first = _weighted_mean(group, flux, variance, covariances)
    if not common_flux:
        return first
    missing = [column for column in SOURCE_COLUMNS if column not in group]
    if missing:
        raise ValueError(f"common_flux needs the columns {missing}: use collect_fits(source_terms=True)")
    source = np.nan_to_num(group["FLUXERR_SRC"].to_numpy(float)) ** 2
    per_flux = np.nan_to_num(group["SRC_PER_FLUX"].to_numpy(float))
    variance = np.maximum(variance - source, 0.0) + per_flux * max(first[0], 0.0)
    if not np.all(variance > 0):  # nothing but source noise, and a night without flux: keep the first pass
        return first
    return _weighted_mean(group, flux, variance, covariances, replace_diagonal=True)


def _weighted_mean(group, flux, variance, covariances, replace_diagonal=False):
    """(flux, error, weighting) of several epochs with the given variances (see ``combine_epochs``)."""
    weighting = "diagonal"
    if covariances is not None:
        weighting = "diagonal_fallback"
        covariance = _night_covariance(group, covariances, variance if replace_diagonal else None)
        if covariance is not None:
            try:
                np.linalg.cholesky(covariance)
            except np.linalg.LinAlgError:
                pass
            else:
                solved = np.linalg.solve(covariance, np.ones(len(flux)))
                return float(solved @ flux / solved.sum()), float(np.sqrt(1.0 / solved.sum())), "covariance"
    weight = 1.0 / variance
    return float(weight @ flux / weight.sum()), float(np.sqrt(1.0 / weight.sum())), weighting


def combine_nightly(table, covariances=None, key=("SNID", "band", "NIGHT", "CCDNUM"), common_flux=False):
    """One row per ``key``: FLUXCAL, FLUXCALERR, n (exposures) and weighting (see ``combine_epochs``)."""
    key = list(key)
    records = [
        (*index, *combine_epochs(group, covariances, common_flux), len(group))
        for index, group in table.groupby(key, sort=True)
    ]
    out = pd.DataFrame(records, columns=[*key, "FLUXCAL", "FLUXCALERR", "weighting", "n"])
    fallback = int((out["weighting"] == "diagonal_fallback").sum())
    if fallback:
        SNLogger.warning(f"{fallback} of {len(out)} nightly means have no usable covariance; diagonal weights used")
    return out


def align_method(bench, table, covariances=None, details=False, common_flux=False):
    """Put a method's per-exposure fluxes on the benchmark rows.

    Parameters
    ----------
    bench : DataFrame
        From ``load_benchmark``.
    table : DataFrame
        Columns SNID (DES identifier), band, EXPNUM, CCDNUM, MJD, FLUXCAL, FLUXCALERR (zeropoint 27.5),
        one row per exposure.
    covariances : dict, optional
        ``FitCollection.covariances``, for the nightly means.
    details : bool
        Also return the weighting of every row (see ``combine_epochs``; "" where unmatched).
    common_flux : bool
        For the nightly means, see ``combine_epochs``.

    Returns
    -------
    flux, err, n_used[, weighting] : arrays aligned with ``bench``
        ``same_exposure`` rows are matched on (SNID, band, EXPNUM, CCDNUM).  ``same_night`` rows (DES
        nightly values) take the combination of the method's exposures on (SNID, band, night, CCDNUM);
        CCDNUM keeps overlapping pointings apart.  Unmatched rows are NaN.
    """
    columns = ["SNID", "band", "EXPNUM", "CCDNUM", "MJD", "FLUXCAL", "FLUXCALERR"]
    if common_flux:
        columns += [c for c in SOURCE_COLUMNS if c in table]
    work = table[columns].copy()
    work["SNID"] = work["SNID"].astype(str).str.strip()
    good = np.isfinite(work["FLUXCAL"]) & np.isfinite(work["FLUXCALERR"]) & (work["FLUXCALERR"] > 0)
    work = work.loc[good]
    exposure_key = ["SNID", "band", "EXPNUM", "CCDNUM"]
    if work.duplicated(exposure_key).any():
        raise ValueError(f"method table has repeated rows for {exposure_key}")
    work["NIGHT"] = night_of(work["MJD"])

    night_key = ["SNID", "band", "NIGHT", "CCDNUM"]
    single = (bench["match"] == "same_exposure").to_numpy()
    wanted = bench.loc[~single, night_key].drop_duplicates()
    nightly = combine_nightly(work.merge(wanted, on=night_key), covariances, night_key, common_flux)
    by_night = bench[night_key].merge(nightly, on=night_key, how="left", validate="many_to_one")
    by_exposure = bench[exposure_key].merge(
        work[exposure_key + ["FLUXCAL", "FLUXCALERR"]], on=exposure_key, how="left", validate="many_to_one"
    )

    flux = np.where(single, by_exposure["FLUXCAL"], by_night["FLUXCAL"]).astype(float)
    err = np.where(single, by_exposure["FLUXCALERR"], by_night["FLUXCALERR"]).astype(float)
    n_used = np.where(single, np.isfinite(flux).astype(float), by_night["n"].fillna(0)).astype(int)
    if not details:
        return flux, err, n_used
    weighting = np.where(single, np.where(np.isfinite(flux), "single", ""), by_night["weighting"].fillna(""))
    return flux, err, n_used, weighting.astype(str)


def lower_median(values):
    """The lower of the two middle values for an even count (the published estimator)."""
    k = (len(values) - 1) // 2
    return float(np.partition(values, k)[k])


def nmad(values):
    """1.4826 times the median absolute deviation from the median."""
    return float(1.4826 * np.median(np.abs(values - np.median(values))))


def magnitude_slope(mag, dm):
    """Slope of ``dm`` against ``mag`` after one 5-NMAD clip about the median of ``dm``."""
    ok = np.isfinite(mag) & np.isfinite(dm)
    mag, dm = mag[ok], dm[ok]
    if len(dm) < 3:
        return float("nan")
    keep = np.abs(dm - np.median(dm)) < SLOPE_CLIP_NMAD * nmad(dm)
    x, y = mag[keep], dm[keep]
    if len(x) < 3 or np.ptp(x) == 0:
        return float("nan")
    x = x - x.mean()
    return float(np.dot(x, y) / np.dot(x, x))


def cluster_bootstrap(groups, statistic, n_boot=N_BOOT, seed=SEED):
    """Standard deviation of ``statistic(row_indices)`` over resamples of whole groups (supernovae)."""
    codes, unique = pd.factorize(groups)
    if len(unique) < 3 or n_boot < 2:
        return float("nan")
    order = np.argsort(codes, kind="stable")
    members = np.split(order, np.cumsum(np.bincount(codes))[:-1])
    rng = np.random.default_rng(seed)
    draws = [
        statistic(np.concatenate([members[i] for i in rng.integers(0, len(unique), len(unique))]))
        for _ in range(n_boot)
    ]
    return np.std(np.asarray(draws), axis=0, ddof=1)


def _resolve(bench, methods, common_flux=False):
    """{name: (flux, err)} aligned with ``bench`` and the mask of rows where every method is usable."""
    if not methods:
        raise ValueError("no methods given")
    arrays = {}
    common = np.isfinite(bench["F_REF"]) & np.isfinite(bench["F_LOO"]) & (bench["F_LOO"] > 0)
    common = common.to_numpy()
    for name, source in methods.items():
        if isinstance(source, FitCollection):
            flux, err, _ = align_method(bench, source.table, source.covariances, common_flux=common_flux)
        elif isinstance(source, pd.DataFrame):
            flux, err, _ = align_method(bench, source, common_flux=common_flux)
        else:
            flux, err = (bench[column].to_numpy(float) for column in source)
        arrays[name] = (flux, err)
        common &= np.isfinite(flux) & np.isfinite(err) & (err > 0)
    return arrays, common


def _offsets(bench, flux):
    return MMAG * (bench["F_REF"].to_numpy(float) - flux) / bench["F_LOO"].to_numpy(float)


def flux_scale_weights(snid, f_loo, e_pred, sn_cap=None):
    """Weights ``1 / e_pred^2`` of the flux-scale slope; with ``sn_cap``, a supernova's total ``w f_loo^2`` is held
    to at most ``sn_cap`` times the median supernova's."""
    f_loo, e_pred = np.asarray(f_loo, float), np.asarray(e_pred, float)
    with np.errstate(invalid="ignore", divide="ignore"):
        weight = np.where(np.isfinite(e_pred) & (e_pred > 0), 1.0 / e_pred**2, 0.0)
    if sn_cap is None:
        return weight
    codes = pd.factorize(snid)[0]
    total = np.bincount(codes, weight * f_loo**2)
    median = np.median(total[total > 0]) if np.any(total > 0) else 0.0
    scale = np.minimum(1.0, np.divide(sn_cap * median, total, out=np.ones_like(total), where=total > 0))
    return weight * scale[codes]


def supernovae_with_half_the_weight(snid, leverage):
    """Smallest number of supernovae whose summed ``leverage`` reaches half of the total."""
    codes = pd.factorize(snid)[0]
    total = np.sort(np.bincount(codes, np.nan_to_num(leverage)))[::-1]
    return int(np.searchsorted(np.cumsum(total), 0.5 * total.sum()) + 1)


def _extra_statistics(sn, flux, f_ref, f_loo, e_pred, dm, n_boot, seed):
    """The columns of ``score_methods(extra_stats=True)`` for one selection of rows."""
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = ZP_FLUXCAL - 2.5 * np.log10(f_loo)
    weights = {
        "iv": np.ones(len(flux)),
        "iv_w": flux_scale_weights(sn, f_loo, e_pred),
        "iv_cap": flux_scale_weights(sn, f_loo, e_pred, IV_SN_CAP),
    }

    spread = SLOPE_CLIP_NMAD * nmad(dm)
    if spread > 0:  # the clip of magnitude_slope, for the capped estimate only
        weights["iv_cap"] = np.zeros(len(flux))
        kept = np.abs(dm - np.median(dm)) < spread
        weights["iv_cap"][kept] = flux_scale_weights(sn[kept], f_loo[kept], e_pred[kept], IV_SN_CAP)

    def statistic(i):
        slopes = [flux_ratio_to_mmag(iv_flux_scale_slope(flux[i], f_ref[i], f_loo[i], w[i])) for w in weights.values()]
        return (magnitude_slope(mag[i], dm[i]), *slopes)

    values = statistic(np.arange(len(flux)))
    errors = np.broadcast_to(cluster_bootstrap(sn, statistic, n_boot, seed), len(values))
    out = {"slope_loo": values[0], "slope_loo_err": errors[0]}
    for (name, weight), value, error in zip(weights.items(), values[1:], errors[1:]):
        if name != "iv":  # iv_mmag is already in the table
            out[f"{name}_mmag"] = value
        out[f"{name}_err"] = error
        out[f"{name}_half_sne"] = supernovae_with_half_the_weight(sn, weight * f_loo**2)
    return out


def score_methods(bench, methods, thresholds=THRESHOLDS, bands=BANDS, fields=None, n_boot=N_BOOT, seed=SEED,
                  common_flux=False, extra_stats=False):
    """Score one or more methods against DES on the identical set of epochs.

    Parameters
    ----------
    bench : DataFrame
        From ``load_benchmark``.
    methods : dict
        name -> ``FitCollection``, per-exposure DataFrame (see ``align_method``) or (flux column, error column)
        of ``bench``;
        the SFFT pipeline is ``{"sfft": SFFT}``.
    thresholds : sequence of float
        Cuts on ``PRED_SNR``.
    bands : sequence of str
        Each entry is a set of band letters pooled together.
    fields : sequence of str, optional
        Restrict to these DES fields.
    n_boot, seed : int
        Supernova bootstrap.  Methods share the same draws.
    common_flux : bool
        Nightly means with the source noise at the night's flux, see ``combine_epochs``.
    extra_stats : bool
        Add the columns of the module docstring (``slope_loo``, ``iv_w_mmag``, ``iv_cap_mmag``, errors).

    Returns
    -------
    scores, differences : DataFrame, DataFrame
        ``scores``: one row per (method, threshold, band).  ``differences``: one row per method pair,
        for the per-epoch ``dm(a) - dm(b)`` and the difference of the two medians.
    """
    arrays, common = _resolve(bench, methods, common_flux)
    f_ref, e_ref = bench["F_REF"].to_numpy(float), bench["E_REF"].to_numpy(float)
    f_loo = bench["F_LOO"].to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mag = np.where(f_ref > 0, ZP_FLUXCAL - 2.5 * np.log10(f_ref), np.nan)
    offsets = {name: _offsets(bench, flux) for name, (flux, _) in arrays.items()}
    in_field = np.ones(len(bench), bool) if fields is None else bench["FIELD"].isin(fields).to_numpy()

    scores, differences = [], []
    for threshold in thresholds:
        selected = common & in_field & (bench["PRED_SNR"].to_numpy(float) > threshold)
        for band in bands:
            rows = np.flatnonzero(selected & bench["band"].isin(list(band)).to_numpy())
            if len(rows) == 0:
                continue
            sn = bench["SNID"].to_numpy()[rows]
            base = {"snr_min": threshold, "band": band, "n_epochs": len(rows), "n_sne": len(np.unique(sn))}
            for name, (flux, err) in arrays.items():
                dm = offsets[name][rows]
                x = mag[rows]
                median_err, slope_err = np.broadcast_to(
                    cluster_bootstrap(
                        sn, lambda i: (lower_median(dm[i]), magnitude_slope(x[i], dm[i])), n_boot, seed
                    ),
                    2,
                )
                pull = (flux[rows] - f_ref[rows]) / np.hypot(err[rows], e_ref[rows])
                iv = iv_flux_scale_slope(flux[rows], f_ref[rows], f_loo[rows])
                scores.append(
                    {
                        "method": name,
                        **base,
                        "median_mmag": lower_median(dm),
                        "median_err": median_err,
                        "slope": magnitude_slope(x, dm),
                        "slope_err": slope_err,
                        "nmad_mmag": nmad(dm),
                        "pull_width": nmad(pull[np.isfinite(pull)]),
                        "iv_mmag": flux_ratio_to_mmag(iv),
                    }
                )
                if extra_stats:
                    e_pred = bench["E_REF_PRED"].to_numpy(float)[rows]
                    scores[-1].update(
                        _extra_statistics(sn, flux[rows], f_ref[rows], f_loo[rows], e_pred, dm, n_boot, seed)
                    )
            names = list(arrays)
            for k, a in enumerate(names):
                for b in names[k + 1 :]:
                    da, db = offsets[a][rows], offsets[b][rows]
                    delta = da - db
                    delta_err, medians_err = np.broadcast_to(
                        cluster_bootstrap(
                            sn,
                            lambda i: (lower_median(delta[i]), lower_median(da[i]) - lower_median(db[i])),
                            n_boot,
                            seed,
                        ),
                        2,
                    )
                    differences.append(
                        {
                            "pair": f"{a} - {b}",
                            **base,
                            "median_delta_mmag": lower_median(delta),
                            "median_delta_err": delta_err,
                            "nmad_delta_mmag": nmad(delta),
                            "delta_of_medians_mmag": lower_median(da) - lower_median(db),
                            "delta_of_medians_err": medians_err,
                        }
                    )
    return pd.DataFrame(scores), pd.DataFrame(differences)


def score_colours(bench, methods, thresholds=THRESHOLDS, fields=None, n_boot=N_BOOT, seed=SEED,
                  common_flux=False):
    """Same-night colour offsets ``dm(a) - dm(b)`` for each method on the identical epochs.

    Parameters are those of ``score_methods``.

    Returns
    -------
    DataFrame
        One row per (method, threshold, colour) with the paired median, its supernova-bootstrap error,
        the number of pairs and of supernovae.
    """
    arrays, common = _resolve(bench, methods, common_flux)
    in_field = np.ones(len(bench), bool) if fields is None else bench["FIELD"].isin(fields).to_numpy()
    out = []
    for threshold in thresholds:
        selected = common & in_field & (bench["PRED_SNR"].to_numpy(float) > threshold)
        for name, (flux, err) in arrays.items():
            sigma = MMAG * np.hypot(err, bench["E_REF_PRED"].to_numpy(float)) / bench["F_LOO"].to_numpy(float)
            weight = 1.0 / sigma**2
            rows = pd.DataFrame(
                {
                    "SNID": bench["SNID"],
                    "NIGHT": bench["NIGHT"],
                    "band": bench["band"],
                    "w": weight,
                    "wd": weight * _offsets(bench, flux),
                }
            )[selected]
            rows = rows[np.isfinite(rows["w"]) & np.isfinite(rows["wd"])]
            night = rows.groupby(["SNID", "NIGHT", "band"])[["w", "wd"]].sum()
            table = (night["wd"] / night["w"]).unstack("band")
            for a, b in COLOURS:
                if a not in table or b not in table:
                    continue
                pairs = (table[a] - table[b]).dropna()
                if pairs.empty:
                    continue
                values = pairs.to_numpy()
                sn = pairs.index.get_level_values("SNID").to_numpy()
                out.append(
                    {
                        "method": name,
                        "snr_min": threshold,
                        "colour": f"{a}-{b}",
                        "median_mmag": float(np.median(values)),
                        "median_err": float(cluster_bootstrap(sn, lambda i: np.median(values[i]), n_boot, seed)),
                        "n_pairs": len(values),
                        "n_sne": len(np.unique(sn)),
                    }
                )
    return pd.DataFrame(out)


def load_debass_sfft(ladder="des-dr11-dr10-ps1", points=None, keys_only=False, psf_chromatic=False):
    """Load the baselined, de-duplicated DEBASS SFFT light curves.

    Parameters
    ----------
    ladder : {"des-dr11-dr10-ps1", "delve-ps1"}
        Zeropoint reference ladder; selects the validation tree.
    points : path, optional
        Export points table, overriding the one selected by ``ladder``.
    keys_only : bool
        Read no flux or error column (no FLUXCAL/FLUXCALERR in the result), for coverage checks.
    psf_chromatic : bool
        Include ``AIRMASS`` and ``FWHM`` (when ``not keys_only``) so ``_run_debass`` can apply the identical clamped
        PSF-shape chromatic correction symmetrically to SFFT after filtering to the comparison target set.

    Returns
    -------
    DataFrame
        SNID (the target name, TARGET_SNID), REQ (request id), band, MJD, NIGHT, kind ("single" or
        "nightly"), det (CCD position), dir (CP exposure or nightly product), FLUXCAL, FLUXCALERR (zeropoint
        27.5).  The export has no exposure-number or CCD-number column.  ``attrs["counts"]`` holds the row
        and SN counts before and after each step.
    """
    if points is None:
        points = DEBASS_TREES[ladder] / EXPORT_POINTS
    columns = [
        "TARGET_SNID", "REQ", "band", "kind", "MJD", "dir", "det", "E_OURS", "X_DIFF", "Y_DIFF",
        "FLUX_OURS_BASESUB", "FLUXERR_OURS_BASESUB", "HAS_BASELINE",
    ]  # fmt: skip
    if keys_only:
        columns = [c for c in columns if not c.startswith(("FLUX", "E_OURS"))]
    elif psf_chromatic:
        schema = set(pq.read_schema(assert_blind_path(points)).names)
        missing_chrom = {"AIRMASS", "FWHM"} - schema
        if missing_chrom:
            raise ValueError(f"{points} lacks {sorted(missing_chrom)} required for psf_chromatic=True")
        columns += ["AIRMASS", "FWHM"]
    assert_blind_columns(columns)
    frame = pq.read_table(assert_blind_path(points), columns=columns).to_pandas()
    counts = {"export": (len(frame), frame["REQ"].nunique())}
    frame = frame.loc[frame["HAS_BASELINE"] == True]  # noqa: E712
    counts["has_baseline"] = (len(frame), frame["REQ"].nunique())
    frame, _ = deduplicate_same_exposure_rows(frame)
    counts["deduplicated"] = (len(frame), frame["REQ"].nunique())
    frame = frame.rename(
        columns={"TARGET_SNID": "SNID", "FLUX_OURS_BASESUB": "FLUXCAL", "FLUXERR_OURS_BASESUB": "FLUXCALERR"}
    )
    frame["SNID"] = frame["SNID"].astype(str).str.strip()
    frame["NIGHT"] = night_of(frame["MJD"])
    keep = ["SNID", "REQ", "band", "MJD", "NIGHT", "kind", "det", "dir", "FLUXCAL", "FLUXCALERR"]
    extra = ["AIRMASS", "FWHM"] if (psf_chromatic and not keys_only) else []
    frame = frame[(keep[:-2] if keys_only else keep) + extra].reset_index(drop=True)
    frame.attrs["counts"] = counts
    return frame


def _method_table(table):
    """Normalise a method table: finite rows with positive errors, NIGHT from MJD, kind default 'single'."""
    wanted = ("SNID", "band", "MJD", "kind", "det", "EXPNUM", "CCDNUM", "FLUXCAL", "FLUXCALERR", *SOURCE_COLUMNS)
    columns = [c for c in wanted if c in table]
    assert_blind_columns(columns)
    work = table[columns].copy()
    work["SNID"] = work["SNID"].astype(str).str.strip()
    if "kind" not in work:
        work["kind"] = "single"
    good = np.isfinite(work["FLUXCAL"]) & np.isfinite(work["FLUXCALERR"]) & (work["FLUXCALERR"] > 0)
    work = work.loc[good].reset_index(drop=True)
    work["NIGHT"] = night_of(work["MJD"])
    return work


def _one_to_one(a, b, keys, tolerance=None):
    """Index pairs (ia, ib) sharing ``keys``, closest in MJD first, each row used once."""
    left = a[keys + ["MJD"]].assign(ia=a.index)
    right = b[keys + ["MJD"]].assign(ib=b.index)
    both = left.merge(right, on=keys, suffixes=("_a", "_b"))
    both["dt"] = (both["MJD_a"] - both["MJD_b"]).abs()
    if tolerance is not None:
        both = both[both["dt"] <= tolerance]
    used_a, used_b, pairs = set(), set(), []
    for ia, ib in both.sort_values(["dt", "ia", "ib"])[["ia", "ib"]].itertuples(index=False):
        if ia not in used_a and ib not in used_b:
            used_a.add(ia)
            used_b.add(ib)
            pairs.append((ia, ib))
    return pairs


def _unpack(method):
    """(table, covariances) of a DataFrame or a FitCollection."""
    return (method.table, method.covariances) if isinstance(method, FitCollection) else (method, None)


def join_pair(a, b, common_flux=False):
    """Match two methods' light curves epoch by epoch.

    Single exposures of both are matched on (SNID, band) and MJD within ``MJD_TOLERANCE``; nightly rows of
    both on (SNID, band, night).  A remaining nightly row of one method takes the combination of the other's
    remaining single exposures on that (SNID, band, night), with their covariance if that method is a
    ``FitCollection`` (see ``combine_epochs``); where two nightly rows share a night (overlapping pointings)
    and both tables carry ``det``, exposures on the same detector are used.

    ``common_flux`` is passed to ``combine_epochs``.

    Returns
    -------
    joined, a_only, b_only : DataFrame
        ``joined`` has SNID, band, MJD, NIGHT, F_a, E_a, F_b, E_b, b_row (row of the normalised ``b``, -1
        where ``b`` was combined onto a nightly row of ``a``) and weighting.  ``a_only``/``b_only`` are unmatched rows.
    """
    (a, cov_a), (b, cov_b) = _unpack(a), _unpack(b)
    a, b = _method_table(a), _method_table(b)
    out, used_a, used_b = [], set(), set()

    def add(row, flux_a, err_a, flux_b, err_b, b_row, weighting="single"):
        out.append((row.SNID, row.band, row.MJD, row.NIGHT, flux_a, err_a, flux_b, err_b, b_row, weighting))

    for kind, keys, tolerance in (("single", ["SNID", "band"], MJD_TOLERANCE),
                                  ("nightly", ["SNID", "band", "NIGHT"], None)):
        for ia, ib in _one_to_one(a[a["kind"] == kind], b[b["kind"] == kind], keys, tolerance):
            ra, rb = a.loc[ia], b.loc[ib]
            add(rb, ra.FLUXCAL, ra.FLUXCALERR, rb.FLUXCAL, rb.FLUXCALERR, ib)
            used_a.add(ia)
            used_b.add(ib)

    key = ["SNID", "band", "NIGHT"]
    for nightly, singles, used_n, used_s, a_is_nightly in ((a, b, used_a, used_b, True),
                                                          (b, a, used_b, used_a, False)):
        rows = nightly[(nightly["kind"] == "nightly") & ~nightly.index.isin(list(used_n))]
        free = singles[(singles["kind"] == "single") & ~singles.index.isin(list(used_s))]
        if rows.empty or free.empty:
            continue
        groups = {k: g for k, g in free.groupby(key)}
        shared = rows.groupby(key).size()
        for index, row in rows.iterrows():
            night = (row.SNID, row.band, row.NIGHT)
            group = groups.get(night)
            if group is None:
                continue
            if shared[night] > 1 and "det" in row and "det" in group:
                group = group[group["det"] == row.det]
                if group.empty:
                    continue
            flux, err, weighting = combine_epochs(group, cov_b if a_is_nightly else cov_a, common_flux)
            if a_is_nightly:
                add(row, row.FLUXCAL, row.FLUXCALERR, flux, err, -1, weighting)
            else:
                add(row, flux, err, row.FLUXCAL, row.FLUXCALERR, index, weighting)
            used_n.add(index)
            used_s.update(group.index)

    columns = ["SNID", "band", "MJD", "NIGHT", "F_a", "E_a", "F_b", "E_b", "b_row", "weighting"]
    joined = pd.DataFrame(out, columns=columns)
    joined = joined.sort_values(["SNID", "band", "MJD"], kind="stable").reset_index(drop=True)
    return joined, a[~a.index.isin(list(used_a))], b[~b.index.isin(list(used_b))]


def score_pair(a, b, selection="loo", loo_from=None, thresholds=THRESHOLDS, bands=BANDS, n_boot=N_BOOT, seed=SEED,
               common_flux=False):
    """Compare two methods on the same epochs with no external reference.

    Parameters
    ----------
    a, b : DataFrame or FitCollection
        SNID, band, MJD, FLUXCAL, FLUXCALERR (zeropoint 27.5), and optionally kind ("single" default or
        "nightly") and det.  For SMP versus SFFT, ``a`` is SMP and ``b`` is ``load_debass_sfft()``.
    selection : {"loo", "mean"}
        "loo" (default): ``F_LOO / E_b > threshold``, with ``F_LOO`` the package's leave-one-out prediction
        from the neighbouring nights of ``loo_from``; neither method's flux at the epoch enters the flux of
        the cut, and ``D = F_LOO``.  "mean": ``mean(F_a, F_b) / rms(E_a, E_b) > threshold`` and
        ``D = mean(F_a, F_b)``.  The mean cut is symmetric but biases the difference when the two errors
        differ, because ``cov(mean, difference) = (var_a - var_b) / 4``.
    loo_from : DataFrame, optional
        The SFFT light curve that gives ``F_LOO``; default ``b``.
    thresholds, bands, n_boot, seed, common_flux
        As in ``score_methods``.

    Returns
    -------
    scores, completeness : DataFrame, DataFrame
        ``scores``, per (threshold, band): ``median_mmag`` = lower median of ``1085.7 (F_b - F_a) / D`` (+
        means ``a`` fainter), its SN-bootstrap error, the magnitude slope against ``27.5 - 2.5 log10(D)``,
        ``nmad_mmag``, ``nmad_over_quadrature`` = NMAD of ``(F_a - F_b) / hypot(E_a, E_b)``,
        ``err_ratio`` = median ``E_a / E_b``.  ``completeness``, per band: epochs in both, only in ``a``,
        only in ``b`` (no S/N cut), and with "loo" the same for ``b`` epochs passing each cut.
    """
    if selection not in ("loo", "mean"):
        raise ValueError(f"selection must be 'loo' or 'mean', not {selection!r}")
    joined, a_only, b_only = join_pair(a, b, common_flux)
    f_a, e_a = joined["F_a"].to_numpy(float), joined["E_a"].to_numpy(float)
    f_b, e_b = joined["F_b"].to_numpy(float), joined["E_b"].to_numpy(float)

    b_rows = _method_table(_unpack(b)[0])
    predicted_snr_b = np.full(len(b_rows), np.nan)
    if selection == "loo":
        source = b_rows if loo_from is None else _method_table(_unpack(loo_from)[0])
        # predict at every epoch of b and of the joined set, from the neighbouring nights of ``source``
        targets = pd.concat([b_rows, joined], ignore_index=True)[["SNID", "band", "MJD"]]
        targets["FLUXCAL"], targets["FLUXCALERR"] = np.nan, np.nan  # contribute nothing to predictions
        history = source[["SNID", "band", "MJD", "FLUXCAL", "FLUXCALERR"]]
        stacked = pd.concat([history, targets], ignore_index=True)
        predicted = leave_one_out_prediction(stacked)[0][len(history) :]
        with np.errstate(invalid="ignore"):
            predicted_snr_b = predicted[: len(b_rows)] / b_rows["FLUXCALERR"].to_numpy(float)
            denominator = predicted[len(b_rows) :]
            snr = denominator / e_b
    else:
        denominator = 0.5 * (f_a + f_b)
        snr = denominator / np.sqrt(0.5 * (e_a**2 + e_b**2))

    with np.errstate(invalid="ignore", divide="ignore"):
        usable = np.isfinite(denominator) & (denominator > 0)
        dm = MMAG * (f_b - f_a) / denominator
        mag = ZP_FLUXCAL - 2.5 * np.log10(denominator)
    pull = (f_a - f_b) / np.hypot(e_a, e_b)

    scores = []
    for threshold in thresholds:
        for band in bands:
            rows = np.flatnonzero(usable & (snr > threshold) & joined["band"].isin(list(band)).to_numpy())
            if len(rows) == 0:
                continue
            sn = joined["SNID"].to_numpy()[rows]
            d, x = dm[rows], mag[rows]
            median_err, slope_err = np.broadcast_to(
                cluster_bootstrap(sn, lambda i: (lower_median(d[i]), magnitude_slope(x[i], d[i])), n_boot, seed), 2
            )
            scores.append(
                {
                    "selection": selection,
                    "snr_min": threshold,
                    "band": band,
                    "n_epochs": len(rows),
                    "n_sne": len(np.unique(sn)),
                    "median_mmag": lower_median(d),
                    "median_err": median_err,
                    "slope": magnitude_slope(x, d),
                    "slope_err": slope_err,
                    "nmad_mmag": nmad(d),
                    "nmad_over_quadrature": nmad(pull[rows]),
                    "err_ratio": float(np.median(e_a[rows] / e_b[rows])),
                }
            )

    completeness = []
    matched_b = np.zeros(len(b_rows), bool)
    matched_b[joined.loc[joined["b_row"] >= 0, "b_row"].to_numpy(int)] = True
    unmatched_b = np.zeros(len(b_rows), bool)
    unmatched_b[b_only.index.to_numpy(int)] = True
    for band in bands:
        letters = list(band)
        record = {
            "band": band,
            "both": int(joined["band"].isin(letters).sum()),
            "a_only": int(a_only["band"].isin(letters).sum()),
            "b_only": int(b_only["band"].isin(letters).sum()),
        }
        if selection == "loo":
            in_band = b_rows["band"].isin(letters).to_numpy()
            for threshold in thresholds:
                passing = in_band & (predicted_snr_b > threshold)
                record[f"b_snr{threshold}"] = int((passing & (matched_b | unmatched_b)).sum())
                record[f"b_only_snr{threshold}"] = int((passing & unmatched_b).sum())
        completeness.append(record)
    return pd.DataFrame(scores), pd.DataFrame(completeness)


# Command line -------------------------------------------------------------------------------------------------

BENCHMARK_KEYS = ["DES_SNID", "band", "FIELD", "night", "EXPNUM", "CCDNUM", "MJD_des", "match"]


def load_benchmark_keys(table=DEFAULT_BENCHMARK, cid_list=None):
    """The identifying columns of the benchmark rows, without any flux or S/N (for coverage checks)."""
    frame = _des_field(_read_benchmark_columns(table, BENCHMARK_KEYS).rename(columns=BENCHMARK_COLUMNS))
    cids = pd.read_csv(assert_blind_path(cid_list or data_file("des_sn5yr_hd_cids.csv")), comment="#", dtype=str)
    frame["SNID"] = frame["SNID"].astype(str).str.strip()
    keep = set(cids.loc[cids["IDSURVEY"] == "10", "CID"].str.strip())
    return frame.loc[frame["SNID"].isin(keep)].reset_index(drop=True)


def des_coverage(bench, fits, excluded=None):
    """Why each benchmark row would or would not be matched by ``fits``, from markers and epoch keys.

    Returns ``bench`` with a column ``coverage``: "matched", "no_fit" (no marker for the SN and band),
    "fit_skipped", "fit_failed", "epoch_not_in_fit", or the reason the epoch was dropped (``DROP_REASONS``;
    for a night with several exposures, the reason of the last one in the order of ``DROP_REASONS``).  A matched row
    of a supernova in ``excluded`` reads "excluded_target".
    """
    out = bench.copy()
    status = fits.summary.set_index(["SNID", "band"])["status"].to_dict()
    exposure, night = {}, {}
    order = {reason: i for i, reason in enumerate((*DROP_REASONS[::-1], "kept"))}
    for e in fits.epochs[["SNID", "band", "EXPNUM", "CCDNUM", "NIGHT", "reason"]].itertuples(index=False):
        exposure[e.SNID, e.band, int(e.EXPNUM), int(e.CCDNUM)] = e.reason
        key = (e.SNID, e.band, e.NIGHT, int(e.CCDNUM))
        if order[e.reason] >= order.get(night.get(key), -1):
            night[key] = e.reason
    mjd_night = night_of(out["MJD"])
    coverage = []
    for row, when in zip(out.itertuples(index=False), mjd_night):
        state = status.get((row.SNID, row.band))
        if state != "done":
            coverage.append("no_fit" if state in (None, "missing") else f"fit_{state}")
            continue
        if row.match == "same_exposure":
            reason = exposure.get((row.SNID, row.band, int(row.EXPNUM), int(row.CCDNUM)))
        else:
            reason = night.get((row.SNID, row.band, when, int(row.CCDNUM)))
        coverage.append("epoch_not_in_fit" if reason is None else "matched" if reason == "kept" else reason)
    out["coverage"] = coverage
    if excluded:
        out.loc[(out["coverage"] == "matched") & out["SNID"].isin(list(excluded)), "coverage"] = "excluded_target"
    return out


def coverage_table(rows, by):
    """Counts of ``coverage`` values per group of the columns ``by``, with the total and the matched fraction."""
    table = rows.groupby([*by, "coverage"]).size().unstack("coverage", fill_value=0)
    if "matched" not in table:
        table["matched"] = 0
    table["rows"] = table.sum(axis=1)
    table["matched_fraction"] = table["matched"] / table["rows"]
    first = ["rows", "matched", "matched_fraction"]
    return table[first + [c for c in table.columns if c not in first]].reset_index()


def _write(out, tables, lines, record):
    """Print the summary; write tables, summary.txt and run.json if there is an output directory."""
    text = "\n".join(lines)
    print(text)
    if out is None:
        return
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out / f"{name}.csv", index=False)
    (out / "summary.txt").write_text(text + "\n")
    (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")


def _show(table, digits=3):
    return table.round(digits).to_string(index=False) if len(table) else "  (none)"


def _fit_lines(fits):
    counts = fits.summary["status"].value_counts().to_dict()
    dropped = {reason: int(fits.summary[reason].sum()) for reason in DROP_REASONS}
    return [
        f"config digests: {', '.join(fits.digests) or 'none'}",
        f"fits by status: {counts}",
        f"epochs kept {int(fits.summary['n_kept'].sum())} of {int(fits.summary['n_epochs'].sum())}; "
        f"dropped by reason: {dropped}",
    ]


def _exclusion_lines(excluded, record):
    """Summary lines, run record and table of the targets left out."""
    record["excluded"] = excluded
    counts = pd.Series([r for reasons in excluded.values() for r in reasons.split(";")], dtype=str).value_counts()
    lines = [f"targets left out by the blind window flags: {len(excluded)}; by reason: {counts.to_dict()}"]
    lines += [f"  {name}: {reasons}" for name, reasons in list(excluded.items())[:40]]
    if len(excluded) > 40:
        lines.append(f"  ... and {len(excluded) - 40} more (excluded.csv, run.json)")
    return lines, pd.DataFrame(list(excluded.items()), columns=["SNID", "reasons"])


def _run_des(args, record):
    names_of = load_benchmark_keys(args.benchmark, args.cids)
    if args.fields:
        names_of = names_of[names_of["FIELD"].isin(args.fields)].reset_index(drop=True)
    # only the files of benchmark supernovae are opened
    fits = collect_fits(args.fits, names=sorted(set(names_of["SNID"])), keys_only=args.dry_run,
                        allow_mixed_config=args.allow_mixed_config, windows=args.windows,
                        include_flagged=args.include_flagged, total_covariance=args.total_covariance,
                        source_terms=args.common_source_flux, exclude_moving_stars=args.exclude_moving_stars,
                        psf_chromatic=args.psf_chromatic)
    # flagged supernovae of the benchmark, fitted or not
    flagged = ({} if args.include_flagged
               else excluded_targets(args.windows, exclude_moving_stars=args.exclude_moving_stars))
    flagged = {n: r for n, r in flagged.items() if n in set(names_of["SNID"])} | fits.excluded
    record["config_digests"] = list(fits.digests)
    lines = [f"DES {'DRY RUN (no fluxes read)' if args.dry_run else 'scores'}; fits: {' '.join(args.fits)}",
             f"fields: {' '.join(args.fields) if args.fields else 'all'}", *_fit_lines(fits)]
    everything = des_coverage(names_of, fits)
    rows = des_coverage(names_of, fits, flagged)
    fitted_ccds = sorted(set(fits.epochs["CCDNUM"].astype(int)))
    on_ccds = rows[rows["CCDNUM"].isin(fitted_ccds)]
    tables = {"fit_summary": fits.summary}
    exclusion, tables["excluded"] = _exclusion_lines(flagged, record)
    tables["coverage_without_exclusion_band"] = coverage_table(everything, ["band"])
    lines += exclusion
    lines.append(f"\nwithout the exclusion: benchmark rows {len(everything)}, matched "
                 f"{int((everything['coverage'] == 'matched').sum())}")
    lines.append(_show(tables["coverage_without_exclusion_band"]))
    for label, frame in (("all", rows), ("fitted_ccds", on_ccds)):
        for name, by in (("band", ["band"]), ("field_match", ["FIELD", "match"])):
            tables[f"coverage_{label}_{name}"] = coverage_table(frame, by) if len(frame) else pd.DataFrame()
    lines.append(f"\nwith the exclusion: benchmark rows {len(rows)}, matched "
                 f"{int((rows['coverage'] == 'matched').sum())}")
    lines += ["coverage by band:", _show(tables["coverage_all_band"])]
    lines += ["coverage by field and match type:", _show(tables["coverage_all_field_match"])]
    lines.append(f"\nrows on the CCDs present in the fits ({' '.join(map(str, fitted_ccds))}): {len(on_ccds)}")
    lines += [_show(tables["coverage_fitted_ccds_band"]), _show(tables["coverage_fitted_ccds_field_match"])]
    if args.dry_run:
        return tables, lines

    bench = load_benchmark(args.benchmark, args.cids, psf_chromatic=args.psf_chromatic)
    if args.psf_chromatic:
        chrom_info = {"smp": fits.chrom_stats, "sfft": bench.attrs.get("chrom_stats")}
        record["psf_chromatic_stats"] = chrom_info
        lines.append(f"\npsf_chromatic epoch counts: {chrom_info}")
    methods = {"smp": fits, "sfft": SFFT}
    common = args.common_source_flux
    scores, differences = score_methods(bench, methods, fields=args.fields, n_boot=args.n_boot, common_flux=common,
                                        extra_stats=args.extra_stats)
    colours = score_colours(bench, methods, fields=args.fields, n_boot=args.n_boot, common_flux=common)
    weighting = align_method(bench, fits.table, fits.covariances, details=True)[3]
    record["weighting"] = pd.Series(weighting[weighting != ""]).value_counts().to_dict()
    tables.update(scores=scores, differences=differences, colours=colours)
    lines += [f"\nnightly weighting over matched rows: {record['weighting']}",
              "\nscores against DES (identical epochs):", _show(scores),
              "\nmethod differences:", _show(differences), "\nsame-night colours:", _show(colours)]
    return tables, lines


def _run_debass(args, record):
    sfft = load_debass_sfft(args.ladder, points=args.points, keys_only=args.dry_run,
                            psf_chromatic=args.psf_chromatic)
    fits = collect_fits(args.fits, names=sorted(set(sfft["SNID"])), keys_only=args.dry_run,
                        allow_mixed_config=args.allow_mixed_config, windows=args.windows,
                        include_flagged=args.include_flagged, total_covariance=args.total_covariance,
                        source_terms=args.common_source_flux, exclude_moving_stars=args.exclude_moving_stars,
                        psf_chromatic=args.psf_chromatic)
    record.update(config_digests=list(fits.digests), ladder=args.ladder, sfft_counts=sfft.attrs.get("counts"))
    fitted = set(fits.summary.loc[fits.summary["status"] != "missing", "SNID"])
    everything = sfft[sfft["SNID"].isin(fitted)].reset_index(drop=True)
    reference = everything[~everything["SNID"].isin(list(fits.excluded))].reset_index(drop=True)
    lines = [f"DEBASS {'DRY RUN (no fluxes read)' if args.dry_run else 'SMP - SFFT'}; fits: {' '.join(args.fits)}",
             f"ladder: {args.ladder}; SFFT counts: {sfft.attrs.get('counts')}", *_fit_lines(fits),
             f"SFFT targets with a fit attempted: {len(fitted)} of {sfft['SNID'].nunique()}; "
             f"comparison is restricted to them ({len(reference)} SFFT rows)"]
    tables = {"fit_summary": fits.summary}
    exclusion, tables["excluded"] = _exclusion_lines(fits.excluded, record)
    lines += exclusion
    if args.dry_run:
        # join on keys alone: unit placeholders stand in for the fluxes, which were not read
        joined, smp_only, sfft_only = join_pair(fits.table.assign(FLUXCAL=1.0, FLUXCALERR=1.0),
                                                reference.assign(FLUXCAL=1.0, FLUXCALERR=1.0))
        count = lambda frame: frame.groupby("band").size()  # noqa: E731
        coverage = pd.DataFrame({"both": count(joined), "smp_only": count(smp_only), "sfft_only": count(sfft_only)})
        tables["coverage_band"] = coverage.fillna(0).astype(int).rename_axis("band").reset_index()
        unfiltered = fits.epochs[fits.epochs["reason"] == "kept"].assign(FLUXCAL=1.0, FLUXCALERR=1.0)
        both = count(join_pair(unfiltered, everything.assign(FLUXCAL=1.0, FLUXCALERR=1.0))[0])
        tables["coverage_without_exclusion_band"] = both.rename("both").rename_axis("band").reset_index()
        lines += ["\nrows by band, with the exclusion:", _show(tables["coverage_band"]),
                  "rows in both without the exclusion:", _show(tables["coverage_without_exclusion_band"])]
        return tables, lines
    if args.psf_chromatic:
        reference, sfft_stats = _apply_table_psf_chromatic(reference, flux_col="FLUXCAL", err_col="FLUXCALERR",
                                                           label="sfft")
        reference = reference.drop(columns=["AIRMASS", "FWHM"])
        chrom_info = {"smp": fits.chrom_stats, "sfft": sfft_stats}
        record["psf_chromatic_stats"] = chrom_info
        lines.append(f"\npsf_chromatic epoch counts: {chrom_info}")
    for selection in ("loo", "mean"):
        scores, completeness = score_pair(fits, reference, selection=selection, n_boot=args.n_boot,
                                          common_flux=args.common_source_flux)
        tables[f"scores_{selection}"], tables[f"completeness_{selection}"] = scores, completeness
        lines += [f"\nSMP - SFFT, {selection} selection:", _show(scores), "completeness:", _show(completeness)]
    weighting = join_pair(fits, reference, args.common_source_flux)[0]["weighting"].value_counts().to_dict()
    record["weighting"] = weighting
    lines.append(f"\nnightly weighting over joined rows: {weighting}")
    return tables, lines


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m campari.decam.scoring", description="Score DECam SMP fits.")
    commands = parser.add_subparsers(dest="command", required=True)
    des, debass = commands.add_parser("des"), commands.add_parser("debass")
    for sub in (des, debass):
        sub.add_argument("--fits", required=True, nargs="+", help="fit_batch output directories")
        sub.add_argument("--out", help="directory for tables, summary.txt and run.json")
        sub.add_argument("--i-confirm-settings-are-frozen", metavar="TAG", dest="tag",
                         help="git tag of the frozen configuration; required to compare supernova fluxes")
        sub.add_argument("--dry-run", action="store_true", help="coverage only; reads no fluxes")
        sub.add_argument("--allow-mixed-config", action="store_true")
        sub.add_argument("--windows", nargs="+", help="window table(s) the fits were made with")
        sub.add_argument("--include-flagged", action="store_true",
                         help="keep supernovae marked by the window table's blind flags")
        sub.add_argument("--n-boot", type=int, default=N_BOOT)
        sub.add_argument("--total-covariance", action="store_true",
                         help="combine a night's exposures with flux_cov_total, with the errors that they share")
        sub.add_argument("--common-source-flux", action="store_true",
                         help="evaluate the source noise of a night's exposures at the night's mean flux")
        sub.add_argument("--exclude-moving-stars", action="store_true",
                         help="also exclude targets flagged with mstar_pm_flag in the window table")
        sub.add_argument("--psf-chromatic", action="store_true",
                         help="apply star-calibrated chromatic PSF-shape correction from campari's own g-i")
    des.add_argument("--extra-stats", action="store_true",
                     help="add slope_loo and the weighted and capped flux-scale slopes with their errors")
    des.add_argument("--fields", nargs="+", help="DES fields, e.g. S1 C3")
    des.add_argument("--benchmark", default=DEFAULT_BENCHMARK)
    des.add_argument("--cids")
    debass.add_argument("--ladder", choices=sorted(DEBASS_TREES), default="des-dr11-dr10-ps1")
    debass.add_argument("--points", help="SFFT export points table, instead of the ladder's")
    args = parser.parse_args(argv)

    tag = (args.tag or "").strip()
    if not args.dry_run and not tag:
        parser.error("refusing to compare supernova fluxes: the fit settings must first be frozen. Give "
                     "--i-confirm-settings-are-frozen <git tag of the frozen configuration>, or use --dry-run")
    if not (args.windows or args.include_flagged):
        parser.error("give --windows <table of the fits> so that flagged supernovae are left out, or --include-flagged")
    record = {"command": args.command, "dry_run": args.dry_run, "frozen_tag": tag or None, "fits": args.fits,
              "windows": args.windows, "include_flagged": args.include_flagged, "n_boot": args.n_boot,
              "argv": list(sys.argv[1:] if argv is None else argv), "total_covariance": args.total_covariance,
              "common_source_flux": args.common_source_flux, "exclude_moving_stars": args.exclude_moving_stars,
              "psf_chromatic": args.psf_chromatic}
    tables, lines = (_run_des if args.command == "des" else _run_debass)(args, record)
    lines.insert(1, f"settings frozen tag: {tag or 'none (dry run)'}")
    _write(args.out, tables, lines, record)
    return 0


if __name__ == "__main__":
    sys.exit(main())

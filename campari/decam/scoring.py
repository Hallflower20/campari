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

``decam_cosmology.validation.des_score.score_matched_epochs`` is not used for the statistics: it selects
on the scored method's own S/N and drops non-positive fluxes, so two methods would see different epochs.
"""

# Standard Library
from pathlib import Path

# Common Library
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

# Astronomy Library
from decam_cosmology.blinding import assert_blind_columns, assert_blind_path
from decam_cosmology.config import data_file
from decam_cosmology.validation.des_score import flux_ratio_to_mmag, iv_flux_scale_slope

DEFAULT_BENCHMARK = Path(
    "/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des-5yr-harmonized-20261219/"
    "des10_5yr_2013_2017_matched_epochs.parquet"
)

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
}
SFFT = ("F_SFFT", "E_SFFT")

MMAG = 2500.0 / np.log(10.0)
ZP_FLUXCAL = 27.5
BANDS = ("griz", "g", "r", "i", "z")
COLOURS = (("g", "r"), ("r", "i"), ("i", "z"), ("g", "i"), ("r", "z"))
THRESHOLDS = (5, 10)
SLOPE_CLIP_NMAD = 5.0
N_BOOT = 1000
SEED = 20261208


def load_benchmark(table=DEFAULT_BENCHMARK, cid_list=None):
    """Load the cosmology-list rows of the matched-epoch table, reading only the columns needed.

    Parameters
    ----------
    table : path
        The matched-epoch parquet file.
    cid_list : path, optional
        DES-SN5YR identifier list (CID, IDSURVEY); default is the copy shipped with ``decam_cosmology``.

    Returns
    -------
    DataFrame
        One row per benchmark epoch with the columns in ``BENCHMARK_COLUMNS`` (renamed).
    """
    columns = list(BENCHMARK_COLUMNS)
    assert_blind_columns(columns)
    frame = pq.read_table(assert_blind_path(table), columns=columns).to_pandas()
    frame = frame.rename(columns=BENCHMARK_COLUMNS)
    cid_path = assert_blind_path(cid_list or data_file("des_sn5yr_hd_cids.csv"))
    cids = pd.read_csv(cid_path, comment="#", dtype=str)
    assert_blind_columns(cids.columns)
    keep = set(cids.loc[cids["IDSURVEY"] == "10", "CID"].str.strip())
    frame["SNID"] = frame["SNID"].astype(str).str.strip()
    return frame.loc[frame["SNID"].isin(keep)].reset_index(drop=True)


def night_of(mjd):
    """Observing night 'YYYY-MM-DD' (CTIO) of each MJD: the calendar date of ``floor(MJD - 0.5)``."""
    day = np.floor(np.asarray(mjd, dtype=float) - 0.5).astype("int64")
    return (np.datetime64("1858-11-17") + day.astype("timedelta64[D]")).astype(str)


def align_method(bench, table):
    """Put a method's per-exposure fluxes on the benchmark rows.

    Parameters
    ----------
    bench : DataFrame
        From ``load_benchmark``.
    table : DataFrame
        Columns SNID (DES identifier), band, EXPNUM, CCDNUM, MJD, FLUXCAL, FLUXCALERR (zeropoint 27.5),
        one row per exposure.

    Returns
    -------
    flux, err, n_used : arrays aligned with ``bench``
        ``same_exposure`` rows are matched on (SNID, band, EXPNUM, CCDNUM).  ``same_night`` rows (DES
        nightly values) take the inverse-variance mean of the method's exposures on
        (SNID, band, night, CCDNUM); CCDNUM keeps overlapping pointings apart.  Unmatched rows are NaN.
    """
    columns = ["SNID", "band", "EXPNUM", "CCDNUM", "MJD", "FLUXCAL", "FLUXCALERR"]
    work = table[columns].copy()
    work["SNID"] = work["SNID"].astype(str).str.strip()
    good = np.isfinite(work["FLUXCAL"]) & np.isfinite(work["FLUXCALERR"]) & (work["FLUXCALERR"] > 0)
    work = work.loc[good]
    exposure_key = ["SNID", "band", "EXPNUM", "CCDNUM"]
    if work.duplicated(exposure_key).any():
        raise ValueError(f"method table has repeated rows for {exposure_key}")
    work["NIGHT"] = night_of(work["MJD"])
    weight = 1.0 / work["FLUXCALERR"].astype(float) ** 2
    work["_w"], work["_wf"] = weight, weight * work["FLUXCAL"].astype(float)

    night_key = ["SNID", "band", "NIGHT", "CCDNUM"]
    nightly = work.groupby(night_key)[["_w", "_wf"]].sum()
    nightly["n"] = work.groupby(night_key).size()
    by_night = bench[night_key].join(nightly, on=night_key)
    by_exposure = bench[exposure_key].merge(
        work[exposure_key + ["FLUXCAL", "FLUXCALERR"]], on=exposure_key, how="left", validate="many_to_one"
    )

    single = (bench["match"] == "same_exposure").to_numpy()
    flux = np.where(single, by_exposure["FLUXCAL"], by_night["_wf"] / by_night["_w"]).astype(float)
    err = np.where(single, by_exposure["FLUXCALERR"], np.sqrt(1.0 / by_night["_w"])).astype(float)
    n_used = np.where(single, np.isfinite(flux).astype(float), by_night["n"].fillna(0)).astype(int)
    return flux, err, n_used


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


def _resolve(bench, methods):
    """{name: (flux, err)} aligned with ``bench`` and the mask of rows where every method is usable."""
    if not methods:
        raise ValueError("no methods given")
    arrays = {}
    common = np.isfinite(bench["F_REF"]) & np.isfinite(bench["F_LOO"]) & (bench["F_LOO"] > 0)
    common = common.to_numpy()
    for name, source in methods.items():
        if isinstance(source, pd.DataFrame):
            flux, err, _ = align_method(bench, source)
        else:
            flux, err = (bench[column].to_numpy(float) for column in source)
        arrays[name] = (flux, err)
        common &= np.isfinite(flux) & np.isfinite(err) & (err > 0)
    return arrays, common


def _offsets(bench, flux):
    return MMAG * (bench["F_REF"].to_numpy(float) - flux) / bench["F_LOO"].to_numpy(float)


def score_methods(bench, methods, thresholds=THRESHOLDS, bands=BANDS, fields=None, n_boot=N_BOOT, seed=SEED):
    """Score one or more methods against DES on the identical set of epochs.

    Parameters
    ----------
    bench : DataFrame
        From ``load_benchmark``.
    methods : dict
        name -> per-exposure DataFrame (see ``align_method``) or (flux column, error column) of ``bench``;
        the SFFT pipeline is ``{"sfft": SFFT}``.
    thresholds : sequence of float
        Cuts on ``PRED_SNR``.
    bands : sequence of str
        Each entry is a set of band letters pooled together.
    fields : sequence of str, optional
        Restrict to these DES fields.
    n_boot, seed : int
        Supernova bootstrap.  Methods share the same draws.

    Returns
    -------
    scores, differences : DataFrame, DataFrame
        ``scores``: one row per (method, threshold, band).  ``differences``: one row per method pair,
        for the per-epoch ``dm(a) - dm(b)`` and the difference of the two medians.
    """
    arrays, common = _resolve(bench, methods)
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


def score_colours(bench, methods, thresholds=THRESHOLDS, fields=None, n_boot=N_BOOT, seed=SEED):
    """Same-night colour offsets ``dm(a) - dm(b)`` for each method on the identical epochs.

    Parameters are those of ``score_methods``.

    Returns
    -------
    DataFrame
        One row per (method, threshold, colour) with the paired median, its supernova-bootstrap error,
        the number of pairs and of supernovae.
    """
    arrays, common = _resolve(bench, methods)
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

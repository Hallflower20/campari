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

SFFT fluxes. The authoritative SFFT light curves are the ``export_zp27.5/points.parquet`` tables, used with
``HAS_BASELINE == True``.  ``load_benchmark`` therefore takes ``F_SFFT``/``E_SFFT`` from the export next to
the matched-epoch table by default (``sfft="export"``); a benchmark row that is missing there or has no
baseline gets NaN and leaves the common set.  ``sfft="matched"`` uses the matched-epoch table's own copy,
which reproduces the published numbers by construction.  On the 2026-12-19 tables the two give identical
values on all 144,341 benchmark rows, all of which have a baseline.

DEBASS has no external reference, so ``score_pair`` compares two methods (SMP and SFFT) with each other.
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
from decam_cosmology.photometry.snana_export import deduplicate_same_exposure_rows
from decam_cosmology.validation.des_score import (
    flux_ratio_to_mmag,
    iv_flux_scale_slope,
    leave_one_out_prediction,
)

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
N_BOOT = 1000
SEED = 20261208
# Two single exposures are the same one if their MJDs agree to this (DECam readout alone is ~2.3e-4 d).
MJD_TOLERANCE = 5e-4


def load_benchmark(table=DEFAULT_BENCHMARK, cid_list=None, sfft="export", export=None):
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
    frame = frame.loc[frame["SNID"].isin(keep)].reset_index(drop=True)
    if sfft == "export":
        frame = _sfft_from_export(frame, export or Path(table).parent / EXPORT_POINTS)
    elif sfft != "matched":
        raise ValueError(f"sfft must be 'export' or 'matched', not {sfft!r}")
    return frame.drop(columns=["dir"])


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


def load_debass_sfft(ladder="des-dr11-dr10-ps1", points=None):
    """Load the baselined, de-duplicated DEBASS SFFT light curves.

    Parameters
    ----------
    ladder : {"des-dr11-dr10-ps1", "delve-ps1"}
        Zeropoint reference ladder; selects the validation tree.
    points : path, optional
        Export points table, overriding the one selected by ``ladder``.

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
    frame = frame[keep].reset_index(drop=True)
    frame.attrs["counts"] = counts
    return frame


def _method_table(table):
    """Normalise a method table: finite rows with positive errors, NIGHT from MJD, kind default 'single'."""
    columns = [c for c in ("SNID", "band", "MJD", "kind", "det", "FLUXCAL", "FLUXCALERR") if c in table]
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


def join_pair(a, b):
    """Match two methods' light curves epoch by epoch.

    Single exposures of both are matched on (SNID, band) and MJD within ``MJD_TOLERANCE``; nightly rows of
    both on (SNID, band, night).  A remaining nightly row of one method takes the inverse-variance mean of
    the other's remaining single exposures on that (SNID, band, night); where two nightly rows share a night
    (overlapping pointings) and both tables carry ``det``, exposures on the same detector are used.

    Returns
    -------
    joined, a_only, b_only : DataFrame
        ``joined`` has SNID, band, MJD, NIGHT, F_a, E_a, F_b, E_b, b_row (row of the normalised ``b``, -1
        where ``b`` was combined onto a nightly row of ``a``).  ``a_only``/``b_only`` are the unmatched rows.
    """
    a, b = _method_table(a), _method_table(b)
    out, used_a, used_b = [], set(), set()

    def add(row, flux_a, err_a, flux_b, err_b, b_row):
        out.append((row.SNID, row.band, row.MJD, row.NIGHT, flux_a, err_a, flux_b, err_b, b_row))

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
            weight = 1.0 / group["FLUXCALERR"].to_numpy(float) ** 2
            flux = float(np.sum(weight * group["FLUXCAL"]) / weight.sum())
            err = float(np.sqrt(1.0 / weight.sum()))
            if a_is_nightly:
                add(row, row.FLUXCAL, row.FLUXCALERR, flux, err, -1)
            else:
                add(row, flux, err, row.FLUXCAL, row.FLUXCALERR, index)
            used_n.add(index)
            used_s.update(group.index)

    joined = pd.DataFrame(out, columns=["SNID", "band", "MJD", "NIGHT", "F_a", "E_a", "F_b", "E_b", "b_row"])
    joined = joined.sort_values(["SNID", "band", "MJD"], kind="stable").reset_index(drop=True)
    return joined, a[~a.index.isin(list(used_a))], b[~b.index.isin(list(used_b))]


def score_pair(a, b, selection="loo", loo_from=None, thresholds=THRESHOLDS, bands=BANDS, n_boot=N_BOOT, seed=SEED):
    """Compare two methods on the same epochs with no external reference.

    Parameters
    ----------
    a, b : DataFrame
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
    thresholds, bands, n_boot, seed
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
    joined, a_only, b_only = join_pair(a, b)
    f_a, e_a = joined["F_a"].to_numpy(float), joined["E_a"].to_numpy(float)
    f_b, e_b = joined["F_b"].to_numpy(float), joined["E_b"].to_numpy(float)

    b_rows = _method_table(b)
    predicted_snr_b = np.full(len(b_rows), np.nan)
    if selection == "loo":
        source = b_rows if loo_from is None else _method_table(loo_from)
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

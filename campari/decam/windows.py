"""Time window in which each target's point-source flux is free.

Outside its window a target's flux is fixed to zero, and those epochs anchor the static scene. The windows come
from the DECam difference-imaging pipeline's own blind Rule B1 (docs/methodology.md, section 4.3): from all bands at
once, `decam_cosmology.photometry.baseline.find_light_windows` finds groups of nights with light and
pads each to [first - 60 d, last + 200 d]. No external light-curve information enters.

One thing is changed, and no flux enters it: each window is [first light night - 60 d, last light night + 300 d]
(`pad_before`, `pad_after`). With the pipeline's 200 d, the pipeline's own flux still showed light, stacked over the
cosmology supernovae, up to 100 d past the window end.

No window is changed by the flux in it by default. The pipeline's flux is used for diagnostics only, which mark objects
whose dark epochs may hold light (see `dark_light`):

- season significance S per observing season (1 July to 30 June, `season_light`): `dark_light_flag` if a dark season
  has S >= 3 (`flag_threshold`);
- coherent light: `coherent_dark_light` if at least 3 dark nights within 30 d have a band-combined S/N > 5;
  `coherent_dark_dip` is the same test on negative flux, so the rate by chance can be read from the table.

Seasons can be freed by their S (`free_threshold`), but this is off by default: outside the cosmology list the season
statistic is dominated by non-Gaussian errors of both signs (about as many seasons at S <= -5 as at S >= 5), and
freeing only the positive ones would leave the anchors biased low. Single nights are never freed.

A target can have several light windows. The column `intervals` lists them ("start:end;start:end", overlapping ones
merged), and the flux is free in their union. The gaps between them are dark by the same rule, so those epochs anchor
the scene too. mjd_start and mjd_end are the two ends of the union.

    python -m campari.decam.windows --targets targets.csv --out windows.csv

Output columns:

name, kind, mjd_start, mjd_end, source, intervals
has_pipeline_window   True only for source "pipeline". The window of any other object is not a light window: use it
                      for zero-flux tests and leave the object out of supernova scoring.
n_lit_seasons_freed   seasons freed; 0 unless a free_threshold is given
dark_light_S_max      largest season S among the seasons left dark; NaN without pipeline flux
dark_light_flag       dark_light_S_max >= flag_threshold: the anchors may hold light
coherent_dark_light   dark nights with a positive band-combined S/N cluster in time
n_coherent_light_nights, coherent_light_range
                      number of those nights and "first..last" date ("-" if none)
coherent_dark_dip, n_coherent_dip_nights, coherent_dip_range
                      the same for negative flux (null test)
window_rule           the paddings and thresholds the table was built with

Values of source:

pipeline     envelope of the pipeline's light windows
undetected   measured by the pipeline, no light found: one pseudo-season
unmeasured   a supernova candidate the pipeline has no light curve for: one pseudo-season
blank        blank-sky position: one pseudo-season
star         all time (stars are fitted without a static grid)

Injected fakes are not handled here: their windows come from the fake plan (campari.decam.fakes).

A pseudo-season is one observing season (1 July to 30 June), picked from the name by a seeded hash. The other
seasons then anchor the scene as they do for a real supernova.
"""

import argparse
import hashlib
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from decam_cosmology.blinding import assert_blind_columns, assert_blind_path
from decam_cosmology.common.seasons import july1_season_bounds, mjd_from_caldat

_DES5YR = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des-5yr-harmonized-20261219")
DEFAULT_LIGHT_WINDOWS = _DES5YR / "export_zp27.5" / "windows.parquet"
# One row per light curve the pipeline measured.
DEFAULT_MEASURED = _DES5YR / "export_zp27.5" / "sample.csv"
# The pipeline names its objects by search box (BOX0000123). This is its own table of box id -> DES SNID.
DEFAULT_ASSOCIATION = _DES5YR / "raw_des_1516" / "measure" / "scoring" / "association.parquet"

# Every measurement of the pipeline, for the lit-season step.
DEFAULT_POINTS = _DES5YR / "export_zp27.5" / "points.parquet"

PIPELINE_PAD = (60.0, 200.0)  # days (before, after) already in the lo and hi of the pipeline's windows
PAD_BEFORE, PAD_AFTER = 60.0, 300.0
FREE_THRESHOLD, FLAG_THRESHOLD = None, 3.0  # None: no season is ever freed
COHERENT_NIGHTS, COHERENT_DAYS, COHERENT_SNR = 3, 30.0, 5.0
POINT_COLUMNS = ("SNID", "BATCH", "band", "MJD", "HAS_BASELINE", "FLUX_OURS_BASESUB", "E_OURS", "BASELINE_OURS_ERR")

DEFAULT_SEASONS = (2013, 2014, 2015, 2016, 2017)
DEFAULT_SEED = 20261222
ALL_TIME = (0.0, 100000.0)
WINDOW_COLUMNS = ["name", "kind", "mjd_start", "mjd_end", "source", "intervals"]
DARK_COLUMNS = ["dark_light_S_max", "dark_light_flag", "coherent_dark_light", "n_coherent_light_nights",
                "coherent_light_range", "coherent_dark_dip", "n_coherent_dip_nights", "coherent_dip_range"]


def _read(path, columns):
    assert_blind_path(path)
    assert_blind_columns(columns)
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path, columns=list(columns))
    return pd.read_csv(path, usecols=list(columns), dtype={c: str for c in ("SNID", "REQ", "name")})


def pseudo_season(name, seasons=DEFAULT_SEASONS, seed=DEFAULT_SEED):
    """(mjd_start, mjd_end) of the season assigned to a name. Depends only on name, seasons and seed."""
    seasons = sorted(int(s) for s in seasons)
    digest = hashlib.sha256(f"{seed}:{name}".encode()).digest()
    first, _ = july1_season_bounds(seasons[int.from_bytes(digest[:8], "big") % len(seasons)])
    start = mjd_from_caldat(first)
    return start, mjd_from_caldat(first.replace(year=first.year + 1)) - 1e-3


def merge_intervals(starts, ends):
    """Union of intervals, as a sorted list of disjoint (start, end)."""
    merged = []
    for start, end in sorted(zip(starts, ends)):
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(end, merged[-1][1]))
        else:
            merged.append((float(start), float(end)))
    return merged


def light_intervals(light_windows=DEFAULT_LIGHT_WINDOWS, association=DEFAULT_ASSOCIATION, pad_before=PAD_BEFORE,
                    pad_after=PAD_AFTER):
    """Light windows of each object: dict name -> sorted list of disjoint (mjd_start, mjd_end).

    The saved table has one row per window, light curve and batch. Batches that share seasons repeat each other's
    windows, and an object measured at two positions has two light curves; all are merged here.

    association : table with REQ (the pipeline's id) and SNID (the target name), or None if the pipeline's ids are
        already the target names
    pad_before, pad_after : days before the first and after the last night with light (replacing PIPELINE_PAD)
    """
    windows = (light_windows[["SNID", "lo", "hi"]].copy() if isinstance(light_windows, pd.DataFrame)
               else _read(light_windows, ["SNID", "lo", "hi"]))
    names = _to_target_names(windows["SNID"], association)
    windows["lo"] = windows["lo"].to_numpy(float) + PIPELINE_PAD[0] - pad_before
    windows["hi"] = windows["hi"].to_numpy(float) + pad_after - PIPELINE_PAD[1]
    return {name: merge_intervals(rows["lo"], rows["hi"]) for name, rows in windows.groupby(names)}


def read_points(points, names, association):
    """The pipeline's usable measurements of the named objects: dict name -> DataFrame.

    Usable: with a baseline, a finite flux and a positive error. Of rows that share name, band and MJD (overlapping
    chips) the one with the smallest error is kept.
    """
    assert_blind_path(points)
    assert_blind_columns(POINT_COLUMNS)
    wanted = set(names)
    if association is not None:
        table = _read(association, ["REQ", "SNID"]).astype(str).apply(lambda c: c.str.strip())
        wanted = set(table.loc[table["SNID"].isin(wanted), "REQ"])
    if not wanted:
        return {}
    rows = pq.read_table(points, columns=list(POINT_COLUMNS), filters=[("SNID", "in", sorted(wanted))]).to_pandas()
    usable = rows["HAS_BASELINE"].eq(True) & np.isfinite(rows["FLUX_OURS_BASESUB"]) & (rows["E_OURS"] > 0)
    rows = rows[usable].assign(name=lambda t: _to_target_names(t["SNID"], association), t=lambda t: t["MJD"].round(4))
    rows = rows.sort_values("E_OURS", kind="stable").drop_duplicates(["name", "band", "t"])
    return {name: group.sort_values("MJD", kind="stable") for name, group in rows.groupby("name")}


def season_of(mjd):
    """(mjd_start, mjd_end) of the observing season (1 July to 30 June) that holds an MJD."""
    date = np.datetime64("1858-11-17") + np.timedelta64(int(np.floor(mjd)), "D")
    year, month = int(str(date)[:4]), int(str(date)[5:7])
    first, _ = july1_season_bounds(year - (month < 7))
    return mjd_from_caldat(first), mjd_from_caldat(first.replace(year=first.year + 1)) - 1e-3


def season_light(rows, intervals):
    """Significance of the light left in the dark epochs of each season of one object.

    Per band, the mean of the baseline-subtracted flux weighted by 1/E_OURS^2. Its variance is 1/sum(w) plus, because
    the baseline error is shared by the epochs of one batch, the sum over batches of
    (sum(w * BASELINE_OURS_ERR) / sum(w))^2, and is multiplied by the reduced chi2 if that exceeds 1. S is the sum of
    the bands' mean / error over the square root of their number.

    Returns a list of (season_start, season_end, S), seasons without a dark epoch left out.
    """
    mjd = rows["MJD"].to_numpy(float)
    dark = ~in_intervals(mjd, intervals)
    if not dark.any():
        return []
    mjd = mjd[dark]
    flux = rows["FLUX_OURS_BASESUB"].to_numpy(float)[dark]
    weight = 1.0 / rows["E_OURS"].to_numpy(float)[dark] ** 2
    base = np.nan_to_num(rows["BASELINE_OURS_ERR"].to_numpy(float)[dark])
    band = rows["band"].to_numpy(str)[dark]
    batch = rows["BATCH"].to_numpy(str)[dark]

    out, left = [], np.ones(len(mjd), bool)
    while left.any():
        start, end = season_of(mjd[left].min())
        season = left & (mjd >= start) & (mjd <= end)
        left &= ~season
        values = []
        for b in np.unique(band[season]):
            use = season & (band == b)
            total = weight[use].sum()
            mean = np.sum(weight[use] * flux[use]) / total
            shared = sum(np.sum(weight[use & (batch == u)] * base[use & (batch == u)] / total) ** 2
                         for u in np.unique(batch[use]))
            chi2 = np.sum(weight[use] * (flux[use] - mean) ** 2) / (use.sum() - 1) if use.sum() > 1 else 1.0
            values.append(mean / np.sqrt((1.0 / total + shared) * max(chi2, 1.0)))
        out.append((start, end, float(np.sum(values) / np.sqrt(len(values)))))
    return out


def format_intervals(intervals):
    """Text form of a list of (start, end), as in the `intervals` column."""
    return ";".join(f"{float(start)}:{float(end)}" for start, end in intervals)


def parse_intervals(text):
    """Inverse of format_intervals."""
    intervals = [tuple(float(edge) for edge in part.split(":")) for part in text.split(";")]
    if any(len(pair) != 2 for pair in intervals):
        raise ValueError(f"Cannot read intervals {text!r}")
    return intervals


def in_intervals(mjd, intervals):
    """Boolean array: MJDs inside any (start, end), ends included."""
    mjd = np.asarray(mjd, dtype=float)
    inside = np.zeros(mjd.shape, dtype=bool)
    for start, end in intervals:
        inside |= (mjd >= start) & (mjd <= end)
    return inside


def _to_target_names(ids, association):
    ids = ids.astype(str).str.strip()
    if association is None:
        return ids
    table = _read(association, ["REQ", "SNID"]).astype(str).apply(lambda c: c.str.strip())
    if not (table["REQ"].is_unique and table["SNID"].is_unique):
        raise ValueError(f"{association} is not one-to-one")
    names = ids.map(table.set_index("REQ")["SNID"])
    if names.isna().any():
        raise ValueError(f"{names.isna().sum()} pipeline ids are missing from {association}, "
                         f"e.g. {ids[names.isna()].iloc[0]}")
    return names


def night_significance(rows, intervals):
    """Band-combined S/N of every dark night of one object: (nights, z), nights = floor(MJD - 0.5) in time order.

    Per band and night the flux is the 1/E_OURS^2 weighted mean, its variance 1/sum(w) plus the square of the weighted
    mean baseline error. z is the sum of the bands' mean / error over the square root of their number.
    """
    mjd = rows["MJD"].to_numpy(float)
    dark = ~in_intervals(mjd, intervals)
    if not dark.any():
        return np.zeros(0, int), np.zeros(0)
    weight = 1.0 / rows["E_OURS"].to_numpy(float)[dark] ** 2
    table = pd.DataFrame({
        "night": np.floor(mjd[dark] - 0.5).astype(int), "band": rows["band"].to_numpy(str)[dark], "w": weight,
        "wf": weight * rows["FLUX_OURS_BASESUB"].to_numpy(float)[dark],
        "wb": weight * np.nan_to_num(rows["BASELINE_OURS_ERR"].to_numpy(float)[dark]),
    })  # fmt: skip
    sums = table.groupby(["night", "band"])[["w", "wf", "wb"]].sum()
    z = sums["wf"] / sums["w"] / np.sqrt(1.0 / sums["w"] + (sums["wb"] / sums["w"]) ** 2)
    per_night = z.groupby("night")
    combined = per_night.sum() / np.sqrt(per_night.size())
    return combined.index.to_numpy(int), combined.to_numpy(float)


def clustered_nights(nights, n_min=COHERENT_NIGHTS, days=COHERENT_DAYS):
    """Those of the sorted nights that belong to a group of at least ``n_min`` within ``days``."""
    nights = np.sort(np.asarray(nights))
    member = np.zeros(len(nights), bool)
    for i in range(len(nights) - n_min + 1):
        if nights[i + n_min - 1] - nights[i] <= days:
            member[i : i + n_min] = True
    return nights[member]


def _night_range(nights):
    if len(nights) == 0:
        return "-"
    first, last = (str(np.datetime64("1858-11-17") + np.timedelta64(int(n), "D")) for n in (nights[0], nights[-1]))
    return f"{first}..{last}"


def dark_light(rows, intervals, flag_threshold=FLAG_THRESHOLD, coherent_nights=COHERENT_NIGHTS,
               coherent_days=COHERENT_DAYS, coherent_snr=COHERENT_SNR, seasons=None):
    """The diagnostic columns (DARK_COLUMNS) of one object, from the pipeline's own flux in its dark epochs.

    Parameters
    ----------
    rows : DataFrame or None
        The object's measurements (as from ``read_points``); None if there are none.
    intervals : list of (start, end)
        The windows in which the flux is free.
    seasons : list, optional
        ``season_light(rows, intervals)`` if already computed.
    """
    out = {"dark_light_S_max": np.nan, "dark_light_flag": False}
    nights, z = (np.zeros(0, int), np.zeros(0)) if rows is None else night_significance(rows, intervals)
    if rows is not None:
        found = season_light(rows, intervals) if seasons is None else seasons
        if found:
            out["dark_light_S_max"] = max(s for _, _, s in found)
            out["dark_light_flag"] = bool(out["dark_light_S_max"] >= flag_threshold)
    for sign, name, short in ((1, "light", "light"), (-1, "dip", "dip")):
        group = clustered_nights(nights[sign * z > coherent_snr], coherent_nights, coherent_days)
        out[f"coherent_dark_{name}"] = bool(len(group))
        out[f"n_coherent_{short}_nights"] = len(group)
        out[f"coherent_{short}_range"] = _night_range(group)
    return out


def make_windows(targets, light_windows=DEFAULT_LIGHT_WINDOWS, measured=DEFAULT_MEASURED,
                 association=DEFAULT_ASSOCIATION, seasons=DEFAULT_SEASONS, seed=DEFAULT_SEED, points=DEFAULT_POINTS,
                 pad_before=PAD_BEFORE, pad_after=PAD_AFTER, free_threshold=FREE_THRESHOLD,
                 flag_threshold=FLAG_THRESHOLD, coherent_nights=COHERENT_NIGHTS, coherent_days=COHERENT_DAYS,
                 coherent_snr=COHERENT_SNR, gaia_pm=False, calibration_root=None, pm_min_masyr=20.0,
                 pm_radius_arcsec=3.0):
    """Windows table for a DataFrame of targets with columns name and kind ("sn", "star" or "blank").

    See the module docstring for the output columns. A supernova without a pipeline window keeps its pseudo-season,
    with no season freed; if the pipeline measured it, its diagnostic columns still say what its flux shows.
    With `gaia_pm=True` (requires `ra` and `dec` on `targets`), attaches Gaia high-proper-motion neighbour columns
    (`mstar_pm_flag`, `mstar_pm_sep_arcsec`, `mstar_pm_masyr`, `mstar_pm_gmag`).
    """
    names = targets["name"].astype(str).str.strip()
    kinds = targets["kind"].astype(str)
    if names.duplicated().any():
        raise ValueError(f"Duplicate target names, e.g. {names[names.duplicated()].iloc[0]}")
    unknown = set(kinds) - {"sn", "star", "blank"}
    if unknown:
        raise ValueError(f"Unknown target kinds {sorted(unknown)}")
    if gaia_pm and not {"ra", "dec"} <= set(targets.columns):
        raise ValueError("gaia_pm=True requires columns 'ra' and 'dec' in targets")

    light, measured_names, measurements = {}, set(), {}
    if (kinds == "sn").any():
        light = light_intervals(light_windows, association, pad_before, pad_after)
        measured_names = set(_to_target_names(_read(measured, ["SNID"])["SNID"], association))
        measurements = read_points(points, names[kinds == "sn"], association)
    freeing = "nothing freed" if free_threshold is None else f"seasons freed at S>={free_threshold:g}"
    rule = (f"pad{pad_before:g}/{pad_after:g}; {freeing}; flags: season S>={flag_threshold:g} or {coherent_nights} "
            f"nights within {coherent_days:g} d beyond S/N {coherent_snr:g}")

    rows = []
    for name, kind in zip(names, kinds):
        if kind == "star":
            source, intervals = "star", [ALL_TIME]
        elif kind == "sn" and name in light:
            source, intervals = "pipeline", light[name]
        else:
            if kind == "blank":
                source = "blank"
            else:
                source = "undetected" if name in measured_names else "unmeasured"
            intervals = [pseudo_season(name, seasons, seed)]
        n_freed, found = 0, None
        measured_rows = measurements.get(name) if kind == "sn" else None
        if measured_rows is not None and free_threshold is not None and source == "pipeline":
            seasons_found = season_light(measured_rows, intervals)
            lit = [(start, end) for start, end, value in seasons_found if value >= free_threshold]
            if lit:
                n_freed = len(lit)
                intervals = merge_intervals(*zip(*intervals, *lit))
            found = [item for item in seasons_found if item[2] < free_threshold]
        rows.append({"name": name, "kind": kind, "mjd_start": float(intervals[0][0]),
                     "mjd_end": float(intervals[-1][1]), "source": source, "intervals": format_intervals(intervals),
                     "has_pipeline_window": source == "pipeline", "n_lit_seasons_freed": n_freed,
                     **dark_light(measured_rows, intervals, flag_threshold, coherent_nights, coherent_days,
                                  coherent_snr, seasons=found),
                     "window_rule": rule})  # fmt: skip
    out = pd.DataFrame(rows, columns=[*WINDOW_COLUMNS, "has_pipeline_window", "n_lit_seasons_freed", *DARK_COLUMNS,
                                      "window_rule"])
    if gaia_pm:
        from decam_cosmology.calibration.moving_stars import query_gaia_pm_targets

        pm = query_gaia_pm_targets(targets[["ra", "dec"]], calibration_root=calibration_root,
                                   radius_arcsec=pm_radius_arcsec, pm_min_masyr=pm_min_masyr)
        out["mstar_pm_flag"] = pm["MSTAR_PM_FLAG"].to_numpy(bool)
        out["mstar_pm_sep_arcsec"] = pm["MSTAR_PM_SEP_ARCSEC"].to_numpy(float)
        out["mstar_pm_masyr"] = pm["MSTAR_PM_MASYR"].to_numpy(float)
        out["mstar_pm_gmag"] = pm["MSTAR_PM_GMAG"].to_numpy(float)
    return out


def read_windows(tables):
    """Read and check one windows table or several, and return them as one.

    tables : path (csv or parquet), DataFrame, or a list of these. Needs columns name, mjd_start, mjd_end and source. A
        missing `kind` is filled with "star" or "fake" if that is the source, else "". A missing `intervals` means the
        single interval from mjd_start to mjd_end.

    A name may appear only once over all tables. Columns beyond these are kept, after the six of WINDOW_COLUMNS.
    """
    if isinstance(tables, (str, pathlib.Path, pd.DataFrame)):
        tables = [tables]
    parts = []
    for k, item in enumerate(tables):
        if isinstance(item, pd.DataFrame):
            label, part = f"windows table {k + 1}", item.copy()
        else:
            label, path = str(item), pathlib.Path(item)
            part = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path, dtype={"name": str})
        parts.append(_check_windows(part, label).assign(_table=label))
    table = pd.concat(parts, ignore_index=True)
    repeated = table[table["name"].duplicated(keep=False)].sort_values("name")
    if len(repeated):
        first = repeated[repeated["name"] == repeated["name"].iloc[0]]
        raise ValueError(f"{repeated['name'].nunique()} names have more than one window, e.g. "
                         f"{first['name'].iloc[0]} in {' and '.join(first['_table'])}")
    return table.drop(columns="_table")


def _check_windows(table, label):
    missing = {"name", "mjd_start", "mjd_end", "source"} - set(table.columns)
    if missing:
        raise ValueError(f"{label} lacks columns {sorted(missing)}")
    table["name"] = table["name"].astype(str).str.strip()
    start, end = table["mjd_start"].to_numpy(float), table["mjd_end"].to_numpy(float)
    if not (np.all(np.isfinite(start) & np.isfinite(end)) and np.all(start < end)):
        raise ValueError(f"{label} has windows that are empty or not finite")
    if "kind" not in table:
        table["kind"] = [source if source in ("star", "fake") else "" for source in table["source"]]
    if "intervals" not in table:
        table["intervals"] = [format_intervals([pair]) for pair in zip(start, end)]
    for name, text, first, last in zip(table["name"], table["intervals"], start, end):
        pairs = parse_intervals(text)
        if (pairs[0][0], pairs[-1][1]) != (first, last) or merge_intervals(*zip(*pairs)) != pairs:
            raise ValueError(f"{label}: intervals {text} of {name} are not disjoint intervals in time order from "
                             f"{first} to {last}")
    return table[[*WINDOW_COLUMNS, *(c for c in table.columns if c not in WINDOW_COLUMNS)]]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m campari.decam.windows",
                                     description="Write the free-flux window of each target.")
    parser.add_argument("--targets", nargs="+", required=True, help="csv files with columns name and kind")
    parser.add_argument("--out", required=True, help="output table, .csv or .parquet")
    parser.add_argument("--light-windows", default=DEFAULT_LIGHT_WINDOWS, help="Rule B1 windows of the pipeline")
    parser.add_argument("--measured", default=DEFAULT_MEASURED, help="table listing the SNIDs the pipeline measured")
    parser.add_argument("--association", default=DEFAULT_ASSOCIATION,
                        help="table REQ -> SNID from pipeline ids to target names; 'none' if they are the same")
    parser.add_argument("--seasons", nargs="+", type=int, default=DEFAULT_SEASONS,
                        help="start years of the seasons used for pseudo-windows")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--points", default=DEFAULT_POINTS, help="pipeline measurements, for the dark-light flags")
    parser.add_argument("--pad-before", type=float, default=PAD_BEFORE, help="days before the first night with light")
    parser.add_argument("--pad-after", type=float, default=PAD_AFTER, help="days after the last night with light")
    parser.add_argument("--free-threshold", type=float, default=FREE_THRESHOLD,
                        help="season S that frees a season; default none is freed")
    parser.add_argument("--flag-threshold", type=float, default=FLAG_THRESHOLD, help="season S that flags an object")
    parser.add_argument("--coherent-nights", type=int, default=COHERENT_NIGHTS, help="nights of coherent dark light")
    parser.add_argument("--coherent-days", type=float, default=COHERENT_DAYS, help="days that hold them")
    parser.add_argument("--coherent-snr", type=float, default=COHERENT_SNR, help="band-combined S/N of such a night")
    parser.add_argument("--gaia-pm", action="store_true",
                        help="attach Gaia high-proper-motion neighbour flags (mstar_pm_flag, ...)")
    parser.add_argument("--calibration-root", help="catalogue root for --gaia-pm (default: package config)")
    parser.add_argument("--pm-min-masyr", type=float, default=20.0, help="proper-motion threshold for --gaia-pm")
    parser.add_argument("--pm-radius-arcsec", type=float, default=3.0, help="match radius for --gaia-pm")
    args = parser.parse_args(argv)

    cols = ["name", "kind", "ra", "dec"] if args.gaia_pm else ["name", "kind"]
    targets = pd.concat([_read(p, cols) for p in args.targets], ignore_index=True)
    association = None if str(args.association).lower() == "none" else args.association
    table = make_windows(targets, args.light_windows, args.measured, association, args.seasons, args.seed,
                         args.points, args.pad_before, args.pad_after, args.free_threshold, args.flag_threshold,
                         args.coherent_nights, args.coherent_days, args.coherent_snr, gaia_pm=args.gaia_pm,
                         calibration_root=args.calibration_root, pm_min_masyr=args.pm_min_masyr,
                         pm_radius_arcsec=args.pm_radius_arcsec)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.suffix == ".parquet":
        table.to_parquet(out, index=False)
    else:
        table.to_csv(out, index=False)
    print(table.groupby(["kind", "source"]).size().to_string())
    print(f"wrote {len(table)} windows to {out}")


if __name__ == "__main__":
    main()

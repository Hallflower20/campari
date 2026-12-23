"""Time window in which each target's point-source flux is free.

Outside its window a target's flux is fixed to zero, and those epochs anchor the static scene. The windows come
from the DECam difference-imaging pipeline's own blind Rule B1 (docs/methodology.md, section 4.3): from all bands at
once, `decam_cosmology.photometry.baseline.find_light_windows` finds groups of nights with light and
pads each to [first - 60 d, last + 200 d]. No external light-curve information enters.

This module reads the windows the pipeline saved (`windows.parquet`), which are that function's output, pooled over
batches with overlapping seasons. The IN_BASELINE flags of the points table cannot replace them: they mark the
epochs chosen for the baseline, usually only those before the light, so they do not say where it ends.

A target can have several light windows. The column `intervals` lists them ("start:end;start:end", overlapping ones
merged), and the flux is free in their union. The gaps between them are dark by the same rule, so those epochs anchor
the scene too. mjd_start and mjd_end are the two ends of the union.

    python -m campari.decam.windows --targets targets.csv --out windows.csv

Output columns: name, kind, mjd_start, mjd_end, source, intervals. Values of source:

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
from decam_cosmology.blinding import assert_blind_columns, assert_blind_path
from decam_cosmology.common.seasons import july1_season_bounds, mjd_from_caldat

_DES5YR = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des-5yr-harmonized-20261219")
DEFAULT_LIGHT_WINDOWS = _DES5YR / "export_zp27.5" / "windows.parquet"
# One row per light curve the pipeline measured.
DEFAULT_MEASURED = _DES5YR / "export_zp27.5" / "sample.csv"
# The pipeline names its objects by search box (BOX0000123). This is its own table of box id -> DES SNID.
DEFAULT_ASSOCIATION = _DES5YR / "raw_des_1516" / "measure" / "scoring" / "association.parquet"

DEFAULT_SEASONS = (2013, 2014, 2015, 2016, 2017)
DEFAULT_SEED = 20261222
ALL_TIME = (0.0, 100000.0)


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


def light_intervals(light_windows=DEFAULT_LIGHT_WINDOWS, association=DEFAULT_ASSOCIATION):
    """Light windows of each object: dict name -> sorted list of disjoint (mjd_start, mjd_end).

    The saved table has one row per window, light curve and batch. Batches that share seasons repeat each other's
    windows, and an object measured at two positions has two light curves; all are merged here.

    association : table with REQ (the pipeline's id) and SNID (the target name), or None if the pipeline's ids are
        already the target names
    """
    windows = _read(light_windows, ["SNID", "lo", "hi"])
    names = _to_target_names(windows["SNID"], association)
    return {name: merge_intervals(rows["lo"], rows["hi"]) for name, rows in windows.groupby(names)}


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


def make_windows(targets, light_windows=DEFAULT_LIGHT_WINDOWS, measured=DEFAULT_MEASURED,
                 association=DEFAULT_ASSOCIATION, seasons=DEFAULT_SEASONS, seed=DEFAULT_SEED):
    """Windows table for a DataFrame of targets with columns name and kind ("sn", "star" or "blank")."""
    names = targets["name"].astype(str).str.strip()
    kinds = targets["kind"].astype(str)
    if names.duplicated().any():
        raise ValueError(f"Duplicate target names, e.g. {names[names.duplicated()].iloc[0]}")
    unknown = set(kinds) - {"sn", "star", "blank"}
    if unknown:
        raise ValueError(f"Unknown target kinds {sorted(unknown)}")

    light, measured_names = {}, set()
    if (kinds == "sn").any():
        light = light_intervals(light_windows, association)
        measured_names = set(_to_target_names(_read(measured, ["SNID"])["SNID"], association))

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
        rows.append((name, kind, float(intervals[0][0]), float(intervals[-1][1]), source,
                     format_intervals(intervals)))
    return pd.DataFrame(rows, columns=["name", "kind", "mjd_start", "mjd_end", "source", "intervals"])


def read_windows(tables):
    """Read and check one windows table or several, and return them as one.

    tables : path (csv or parquet), DataFrame, or a list of these. Needs columns name, mjd_start, mjd_end and source. A
        missing `kind` is filled with "star" or "fake" if that is the source, else "". A missing `intervals` means the
        single interval from mjd_start to mjd_end.

    A name may appear only once over all tables.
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
    return table[["name", "kind", "mjd_start", "mjd_end", "source", "intervals"]]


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
    args = parser.parse_args(argv)

    targets = pd.concat([_read(p, ["name", "kind"]) for p in args.targets], ignore_index=True)
    association = None if str(args.association).lower() == "none" else args.association
    table = make_windows(targets, args.light_windows, args.measured, association, args.seasons, args.seed)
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

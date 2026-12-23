#!/usr/bin/env python
"""Put together the files that the DEBASS staging, merge and fit jobs read. Two steps around the fake planner:

    $E/bin/python -s combine_lists.py real      targets_real.csv, windows_real.csv
    (cd <repo>; $E/bin/python -s -m campari.decam.fakes --sites decam_runs/debass/sites.csv \
        --pairs decam_runs/debass/site_pairs.csv.gz --avoid decam_runs/debass/targets_real.csv \
        --out-dir decam_runs/debass/fakes --seed 20261226 --settings decam_runs/debass/fake_plan.yaml)
    $E/bin/python -s combine_lists.py all       targets_all.csv, exposures_run.csv.gz, and the numbers for README_lists.txt

Windows: supernovae have those of windows_sn.csv (2022sum: its only DEBASS run, with the same padding). Stars are
free at all times. A blank position has the window of the supernova it was chosen for, so that the same exposures anchor
its scene; in a field group with several supernovae, each site keeps its own window.

exposures_run.csv.gz holds the exposures in which at least one target falls on a CCD that staging uses.
"""

import argparse
import pathlib
from concurrent.futures import ThreadPoolExecutor

import healpy as hp
import numpy as np
import pandas as pd

from campari.decam import fakes as fk
from campari.decam import targets as tg
from campari.decam import windows as wd

HERE = pathlib.Path(__file__).resolve().parent
CCDS = pathlib.Path("/global/cfs/cdirs/desicollab/users/xhall/CATALOGS/DECAM_ARCHIVE_METADATA/templates/ccds")
COLUMNS = list(tg.TARGET_COLUMNS)
PIXEL, NX, NY = 0.263, 2046, 4094
STAGING_MARGIN = 60.0                  # px: staging processes a CCD if a target is this close to it
REACH_DEG = 0.12 + 0.17                # farthest target from its supernova, and CCD centre to corner
NAMES = {"name": str, "field": str, "site": str}


def read(name, **kwargs):
    return pd.read_csv(HERE / name, dtype=NAMES, keep_default_na=False, na_values=[""], **kwargs)


def make_real():
    sites, star, blank = read("sites.csv").set_index("name"), read("targets_star.csv"), read("targets_blank.csv")
    real = pd.concat([read("targets_sn.csv")[COLUMNS], star[COLUMNS], blank[COLUMNS]], ignore_index=True)
    tg.write_targets(HERE / "targets_real.csv", real)

    def rows(names, kind, site_names, source):
        s = sites.loc[site_names]
        return pd.DataFrame({"name": list(names), "kind": kind, "mjd_start": s["mjd_start"].to_numpy(),
                             "mjd_end": s["mjd_end"].to_numpy(), "source": source})

    windows = pd.concat([
        rows(sites.index, "sn", sites.index, sites["window_source"].to_numpy()),
        pd.DataFrame({"name": star["name"], "kind": "star", "mjd_start": wd.ALL_TIME[0], "mjd_end": wd.ALL_TIME[1],
                      "source": "star"}),
        rows(blank["name"], "blank", blank["site"], "blank")], ignore_index=True)
    windows["intervals"] = [wd.format_intervals([pair]) for pair in zip(windows["mjd_start"], windows["mjd_end"])]
    # The scorer leaves supernovae without a light window of the SFFT pipeline out of its comparison.
    windows["has_pipeline_window"] = windows["source"] == "pipeline"
    windows["window_rule"] = f"pad{wd.PAD_BEFORE:g}/{wd.PAD_AFTER:g}"
    windows.to_csv(HERE / "windows_real.csv", index=False)
    wd.read_windows(HERE / "windows_real.csv")
    print(real.groupby("kind").size().to_string())
    print(windows.groupby(["kind", "source"]).size().to_string())


def staging_tasks(targets, sites, expnums):
    """One row per (exposure, CCD) that staging will process, with the number of stamps. S7 is left out.

    Positions on the CCDs are linear about the CCD centre of the archive metadata, good to about 5 pixels.
    """
    vec = np.asarray(hp.ang2vec(sites["ra"].to_numpy(), sites["dec"].to_numpy(), lonlat=True))
    pixels = [hp.query_disc(32, v, np.radians(REACH_DEG), inclusive=True, fact=16, nest=True) for v in vec]
    columns = ["EXPNUM", "CCDNUM", "DETPOS", "band", "ra_center", "dec_center"]

    def load(pixel):
        path = CCDS / f"hpx32={pixel}" / "part-0.parquet"
        if not path.exists():
            return pixel, None
        table = pd.read_parquet(path, columns=columns)
        return pixel, table[table["EXPNUM"].isin(expnums)].drop_duplicates(["EXPNUM", "CCDNUM"])

    with ThreadPoolExecutor(4) as pool:
        tables = dict(pool.map(load, sorted(set(np.concatenate(pixels)))))
    groups = dict(tuple(targets.groupby("site")))
    hits = []
    for site, pix in zip(sites.itertuples(), pixels):
        near = [tables[p] for p in pix if tables[p] is not None]
        if not near or site.name not in groups:
            continue
        near = pd.concat(near, ignore_index=True).drop_duplicates(["EXPNUM", "CCDNUM"])
        near = near[tg._separation(near["ra_center"], near["dec_center"], site.ra, site.dec) < REACH_DEG]
        plane, mine = fk.TangentPlane(site.ra, site.dec), groups[site.name]
        east, north = plane.forward(near["ra_center"], near["dec_center"])
        te, tn = plane.forward(mine["ra"], mine["dec"])
        x = NX / 2 - (tn[None, :] - north[:, None]) / PIXEL
        y = NY / 2 + (te[None, :] - east[:, None]) / PIXEL
        edge = np.minimum(np.minimum(x, NX - x), np.minimum(y, NY - y))
        near = near.assign(close=(edge > -STAGING_MARGIN).sum(axis=1), stamps=(edge > 0).sum(axis=1),
                           full=(edge > 33).sum(axis=1), site=site.name)
        hits.append(near.loc[near["close"] > 0, ["EXPNUM", "CCDNUM", "DETPOS", "band", "close", "stamps", "full"]])
    hits = pd.concat(hits, ignore_index=True)
    hits = hits[hits["DETPOS"].astype(str).str.strip() != "S7"]
    return hits.groupby(["EXPNUM", "CCDNUM"], as_index=False).agg(
        {"DETPOS": "first", "band": "first", "close": "sum", "stamps": "sum", "full": "sum"})


def lit_epochs(plan, sites, pairs):
    """Every (fake, exposure) in which a fake shines on the supernova's CCD: model surface brightness and magnitude."""
    table, out = plan.table, []
    pairs = pairs[pairs["in_window"] & (pairs["det"] != "S7")]
    pairs = dict(tuple(pairs.groupby("name")))
    for name, fakes in table.groupby("site"):
        seen, site = pairs.get(name), sites.loc[name]
        if seen is None:
            continue
        east, north = fk.TangentPlane(site["ra"], site["dec"]).forward(fakes["ra"], fakes["dec"])
        for e in seen.itertuples():
            x, y = e.x - north / PIXEL, e.y + east / PIXEL
            flux = fk.relative_flux(fakes, e.mjd)
            on = (flux > 0) & (x > 33) & (x < NX - 33) & (y > 33) & (y < NY - 33)
            rows = fakes.loc[on, ["name", "position", "sb_model", "mag_peak", "dm_" + e.band]]
            out.append(pd.DataFrame({
                "name": rows["name"], "position": rows["position"], "sb": rows["sb_model"], "band": e.band,
                "mag": rows["mag_peak"] + rows["dm_" + e.band] - 2.5 * np.log10(flux[on])}))
    return pd.concat(out, ignore_index=True)


def make_all():
    sites, plan = read("sites.csv"), fk.read_plan(HERE / "fakes")
    real = tg.read_targets(HERE / "targets_real.csv")
    targets = pd.concat([real, plan.targets], ignore_index=True)
    tg.write_targets(HERE / "targets_all.csv", targets)
    print("targets\n" + targets.groupby("kind").size().to_string())

    site_of = pd.concat([pd.Series(sites["name"].to_numpy(), index=sites["name"]),
                         *(read(f"targets_{k}.csv").set_index("name")["site"] for k in ("star", "blank")),
                         plan.table.set_index("name")["site"]])
    targets["site"] = targets["name"].map(site_of)
    exposures = pd.read_csv(HERE / "exposures.csv.gz", keep_default_na=False, low_memory=False)
    tasks = staging_tasks(targets, sites, set(exposures["expnum"]))
    used = exposures[exposures["expnum"].isin(tasks.loc[tasks["stamps"] > 0, "EXPNUM"])]
    used[[*tg.EXPOSURE_COLUMNS, "exptime", "mjd"]].to_csv(HERE / "exposures_run.csv.gz", index=False)
    print(f"exposures {len(used)} of {len(exposures)}; (exposure, CCD) tasks {len(tasks)}, "
          f"per exposure {tasks.groupby('EXPNUM').size().value_counts().sort_index().to_dict()}")
    print(f"stamps {tasks['stamps'].sum()}, at least 33 px from the edge {tasks['full'].sum()}")

    table = plan.table
    per_site = table.groupby("site").size().reindex(sites["name"], fill_value=0)
    per_field = table.groupby("field").size()
    print(f"\nfakes {len(table)}, digest {plan.digest}; per supernova {per_site.describe().round(1).to_dict()}, "
          f"without any {(per_site == 0).sum()}: {per_site.index[per_site == 0].tolist()}")
    print(f"per field group {per_field.describe().round(1).to_dict()}")
    print(table.groupby(["position", "inject"]).size().unstack(fill_value=0).to_string())
    print("mirror fakes per supernova", table[table["position"] == "mirror"].groupby("site").size().reindex(
        sites["name"], fill_value=0).value_counts().sort_index().to_dict())

    pairs = read("site_pairs.csv.gz").merge(exposures[["expnum", "band", "mjd"]], on="expnum")
    lit = lit_epochs(plan, sites.set_index("name"), pairs)
    measurable = lit[lit["mag"] < 23]
    for label, rows in (("all lit epochs", lit), ("lit epochs brighter than mag 23", measurable)):
        print(f"\n{label}: {len(rows)}; share by model r surface brightness (mag/arcsec2)")
        cuts = [0, 19, 20, 21, 22, 23, 25, 100]
        share = pd.crosstab(rows["position"], pd.cut(rows["sb"], cuts), margins=True)
        print(share.to_string())
        print(f"brighter than 21: {(rows['sb'] < 21).mean():.3f}, than 20: {(rows['sb'] < 20).mean():.3f}; fakes "
              f"{rows.loc[rows['sb'] < 21, 'name'].nunique()} and {rows.loc[rows['sb'] < 20, 'name'].nunique()}")
    print("peak magnitudes", table["mag_peak"].quantile([0, 0.1, 0.5, 0.9, 1]).round(2).tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=("real", "all"))
    {"real": make_real, "all": make_all}[parser.parse_args().step]()

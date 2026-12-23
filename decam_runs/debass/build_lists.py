#!/usr/bin/env python
"""Build the DEBASS target list, exposure census and light windows for the DECam scene-modelling pipeline.

    E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam
    PYTHONDONTWRITEBYTECODE=1 $E/bin/python -s build_lists.py

Writes next to this script: targets_sn.csv, windows_sn.csv, exposures.csv, pairs.csv.gz (one row per supernova and
exposure on disk) and pairs_not_on_disk.csv.gz (archive exposures of the same positions that are not on disk). All
inputs are read-only; no image is opened. Footprints are tested with the image-header WCS of every CCD, from the
archive metadata table (CATALOGS/DECAM_ARCHIVE_METADATA/templates/ccds). README_lists.txt describes the columns.

Blindness: only named columns of the SFFT tables are read, never a redshift, light-curve fit or peak date.
"""

import argparse
import json
import os
import pathlib
import re
from concurrent.futures import ThreadPoolExecutor

import healpy as hp
import numpy as np
import pandas as pd
from astropy.io import fits
from decam_cosmology.blinding import assert_blind_columns, assert_blind_path
from scipy.spatial import cKDTree

from campari.decam import targets as tg
from campari.decam import windows as wd

OUT = pathlib.Path(__file__).resolve().parent
P = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY")
RAW = P / "misc/download/COSMOLOGY"
SFFT = P / "validation/debass-560sn-complete-20261220"
SAMPLE, RECOVERY = P / "rerun/debass-sample-20261217", P / "rerun/debass-recovery-20261220"
CCDS = pathlib.Path("/global/cfs/cdirs/desicollab/users/xhall/CATALOGS/DECAM_ARCHIVE_METADATA/templates/ccds")
# The plans named in the export's provenance.json, as (run, plan)
SCIENCE_PLANS = [(SAMPLE, p) for p in ("sample_des", "sample_desirt", "samplet_debass", "bl_560sn_b2_ho")] + [
    (RECOVERY, p) for p in ("recov_all560", "recov_bl_micro")]
BASELINE_PLANS = [(SAMPLE, "bl_gold"), (SAMPLE, "bl_560sn_b1"), (SAMPLE, "bl_560sn_b2_ho"),
                  (RECOVERY, "bl_recov_all560"), (RECOVERY, "recov_bl_micro")]
BANDS = list("griz")
CCD_RADIUS = 0.19                # degrees; CCD centre to corner is 0.167
PAD_BEFORE, PAD_AFTER = wd.PAD_BEFORE, wd.PAD_AFTER     # 60 and 300 days, as for the DES fits
WCS_COLS = [f"{k}{i}" for k in ("CRVAL", "CRPIX") for i in (1, 2)] + ["CD1_1", "CD1_2", "CD2_1", "CD2_2"] + [
    f"PV{a}_{i}" for a in (1, 2) for i in range(11)]
CCD_COLS = ["md5sum", "EXPNUM", "CCDNUM", "DETPOS", "band", "MJD_OBS", "exptime", "proposal", "PLVER", "MAGZERO",
            "med_FWHM", "FWHM", "SKYSIGMA", "teff", "ra_center", "dec_center", "NAXIS1", "NAXIS2", *WCS_COLS]


def read(path, columns):
    assert_blind_path(path)
    assert_blind_columns(columns)
    if str(path).endswith(".parquet"):
        return pd.read_parquet(path, columns=list(columns))
    return pd.read_csv(path, usecols=list(columns), low_memory=False)


def build_targets():
    names = read(SFFT / "completeness_560_sne.csv", ["SNID", "RA", "DEC", "status", "type", "in_560_planned"])
    names = names[names["in_560_planned"]].drop(columns="in_560_planned")
    export = read(SFFT / "export_zp27.5/sample.csv",
                  ["REQ", "TARGET_SNID", "RA", "DEC", "N_EPOCHS", "N_EPOCHS_BASELINED", "BANDS", "HAS_REDUCED_TEMPLATE"])
    t = names.rename(columns={"SNID": "name", "RA": "cat_ra", "DEC": "cat_dec", "status": "sfft_status",
                              "type": "sfft_survey_type"})
    t = t.merge(export.rename(columns={
        "TARGET_SNID": "name", "RA": "ra", "DEC": "dec", "REQ": "sfft_req", "N_EPOCHS": "sfft_epochs",
        "N_EPOCHS_BASELINED": "sfft_epochs_baselined", "BANDS": "sfft_bands",
        "HAS_REDUCED_TEMPLATE": "sfft_reduced_template"}), on="name", how="left", validate="one_to_one")
    t["position_source"] = np.where(t["ra"].notna(), "sfft_own_refined", "catalogue")
    t["ra"], t["dec"] = t["ra"].fillna(t["cat_ra"]), t["dec"].fillna(t["cat_dec"])
    t["cat_sep_arcsec"] = 3600 * tg._separation(t["ra"], t["dec"], t["cat_ra"], t["cat_dec"])
    t["kind"] = "sn"
    return t.sort_values("name", ignore_index=True)


def build_inventory():
    """Every indexed exposure on disk, one row each, indexed by expnum."""
    cols = ["expnum", "band", "caldat", "ra", "dec", "exptime", "plver", "proposal", "object", "md5", "source",
            "mask_source", "expname"]
    parts = [("science_inventory", SAMPLE / "inventory/local_exposures.csv"),
             ("template_inventory", SAMPLE / "inventory/local_template_exposures.csv")]
    for run, plan in SCIENCE_PLANS + BASELINE_PLANS:
        path = run / "plans" / plan / "template_inventory_rows.csv"
        if path.exists():
            parts.append((f"plan:{plan}", path))
    inv = pd.concat([read(path, cols).assign(inventory=label) for label, path in parts], ignore_index=True)
    inv = inv[inv["band"].isin(BANDS) & inv["source"].notna() & inv["mask_source"].notna()]
    return inv.drop_duplicates("expnum").set_index("expnum")


def find_unindexed(expnums):
    """Inventory rows for exposures that are on disk but newer than the inventories (November 2026).

    Raw files sit under <root>/<caldat>/HP<n>/DECam-<band>/, n being the NSIDE 4096 ring pixel of the pointing in the
    archive metadata, so one directory per root is listed for each exposure. No tree is crawled.
    """
    cols = ["EXPNUM", "band", "caldat", "ra", "dec", "exptime", "PLVER", "proposal", "md5sum", "archive_filename"]
    meta = pd.read_parquet(CCDS.parent / "exposures/exposures.parquet", columns=cols)
    meta = meta[meta["EXPNUM"].isin(expnums) & meta["ra"].notna() & meta["dec"].notna()]
    pixel = hp.ang2pix(4096, meta["ra"].to_numpy(float) % 360, meta["dec"].to_numpy(float), lonlat=True)

    def look(row, pix):
        stamp = stamp_key(os.path.basename(str(row.archive_filename)))
        for root in ("SCIENCE", "TEMPLATE", "TEMPLATE_RESCUED"):
            folder = RAW / root / str(row.caldat) / f"HP{pix}" / f"DECam-{row.band}"
            try:
                names = [n for n in os.listdir(folder) if stamp and f"_{stamp}_" in n]
            except OSError:
                continue
            for image in sorted((n for n in names if "_ooi_" in n), key=lambda n: not n.startswith(str(row.md5sum))):
                tail = image.split("_c4d_", 1)[1].replace("_ooi_", "_ood_", 1)
                for mask in names:
                    if mask.endswith("_c4d_" + tail):
                        return dict(expnum=row.EXPNUM, band=row.band, caldat=str(row.caldat), ra=row.ra, dec=row.dec,
                                    exptime=row.exptime, plver=row.PLVER, proposal=row.proposal, object="",
                                    md5=image[:32], source=str(folder / image), mask_source=str(folder / mask),
                                    expname=image[33:].replace("_ooi_", "_xxx_").split(".fits")[0],
                                    inventory="disk_only")
        return None

    with ThreadPoolExecutor(4) as pool:
        found = [f for f in pool.map(look, meta.itertuples(), pixel) if f]
    return pd.DataFrame(found).set_index("expnum") if found else None


def project(ccds, ra, dec):
    """0-based pixel position of one sky position on every CCD of a table."""
    x, y = np.full(len(ccds), np.nan), np.full(len(ccds), np.nan)
    for k, card in enumerate(ccds[WCS_COLS].itertuples(index=False)):
        header = fits.Header()
        header["CTYPE1"], header["CTYPE2"] = "RA---TPV", "DEC--TPV"
        for key, value in zip(WCS_COLS, card):
            if np.isfinite(value):
                header[key] = float(value)
        if "CRVAL1" in header:
            x[k], y[k] = (float(v) for v in tg.as_wcs(header).wcs_world2pix(ra, dec, 0))
    return x, y


def ccds_near(targets):
    """Archive CCDs in griz that contain a target by their header WCS: one row per target, exposure file and CCD."""
    vec = np.asarray(hp.ang2vec(targets["ra"].to_numpy(), targets["dec"].to_numpy(), lonlat=True))
    pixels = [hp.query_disc(32, v, np.radians(CCD_RADIUS), inclusive=True, fact=16, nest=True) for v in vec]

    def load(pixel):
        path = CCDS / f"hpx32={pixel}" / "part-0.parquet"
        return pixel, pd.read_parquet(path, columns=CCD_COLS) if path.exists() else None

    with ThreadPoolExecutor(4) as pool:
        tables = dict(pool.map(load, sorted(set(np.concatenate(pixels)))))
    out = []
    for row, pix in zip(targets.itertuples(), pixels):
        near = pd.concat([tables[p] for p in pix if tables[p] is not None], ignore_index=True)
        near = near[near["band"].isin(BANDS)
                    & (tg._separation(near["ra_center"], near["dec_center"], row.ra, row.dec) < CCD_RADIUS)]
        x, y = project(near, row.ra, row.dec)
        nx, ny = near["NAXIS1"].fillna(2046), near["NAXIS2"].fillna(4094)
        near = near.assign(name=row.name, x=x, y=y, edge_px=np.min(
            [x + 0.5, nx - 0.5 - x, y + 0.5, ny - 0.5 - y], axis=0))
        out.append(near[near["edge_px"] > 0].drop(columns=[*WCS_COLS, "NAXIS1", "NAXIS2", "ra_center", "dec_center"]))
    return pd.concat(out, ignore_index=True)


def plan_scopes(plans):
    """(scope, band) -> list of (run, plan, scope entry)."""
    scopes = {}
    for run, plan in plans:
        for scope in json.loads((run / "plans" / plan / "plan.json").read_text())["scopes"]:
            scopes.setdefault((scope["name"], scope["band"]), []).append((run, plan, scope))
    return scopes


def stamp_key(name):
    m = re.search(r"c4d_\d{6}_\d{6}(?=_)", str(name))
    return m.group(0) if m else None


def rows_to_pairs(table, scopes, inventory):
    """{(name, expnum)} of the exposures behind SFFT rows; a nightly row counts every exposure of its scope's night."""
    by_stamp = {stamp_key(n): e for e, n in inventory["expname"].items()}
    used, unresolved = set(), 0
    for row in table.itertuples():
        if row.kind == "single":
            hit = by_stamp.get(stamp_key(os.path.basename(row.dir)))
            found = [] if hit is None else [hit]
        else:
            caldat = row.dir.split("/")[-2]
            found = [e for _, _, s in scopes.get((row.scope, row.band), []) for e in s["nights"].get(caldat, [])]
        unresolved += not found
        used.update((row.TARGET_SNID, int(e)) for e in found)
    return used, unresolved


def template_inputs(points, scopes):
    """{(name, band): exposures selected for the templates that serve a supernova}, and the selection files absent.

    A selected exposure enters the template at the supernova only if one of its CCDs covers it: the caller intersects
    this with the footprint pairs.
    """
    out, missing = {}, set()
    for row in points[["TARGET_SNID", "scope", "band", "det"]].drop_duplicates().itertuples():
        for run, plan, scope in scopes.get((row.scope, row.band), []):
            det = scope["dets"].get(row.det)
            if det is None:
                continue
            path = run / "plans" / plan / "selection" / f"{row.band}.t{det['tract']:05d}.{scope['window']}.json"
            if not path.exists():
                missing.add(str(path))
                continue
            chosen = {int(s["expnum"]) for s in json.loads(path.read_text())["selected"]}
            out.setdefault((row.TARGET_SNID, row.band), set()).update(chosen)
    return out, missing


def sky_groups(names, pairs):
    """Group label per supernova: those that share an exposure, directly or through others, have the same."""
    parent = {n: n for n in names}

    def top(n):
        while parent[n] != n:
            n = parent[n]
        return n

    for _, members in pairs.groupby("expnum")["name"]:
        members = sorted(set(members))
        for other in members[1:]:
            a, b = sorted((top(members[0]), top(other)))
            parent[b] = a
    return {n: "D" + top(n) for n in names}


def build_windows(targets, points):
    """Light windows in the format of campari.decam.windows.

    Rule B1 windows with the end moved as windows.py does. Its pseudo-seasons (2013 to 2017) do not apply to DEBASS: a
    supernova without a Rule B1 window gets its own SFFT science nights with the same padding.
    """
    table = read(SFFT / "export_zp27.5/windows.parquet", ["SNID", "lo", "hi"])
    table["name"] = table["SNID"].map(targets.dropna(subset="sfft_req").set_index("sfft_req")["name"])
    table["lo"] += wd.PIPELINE_PAD[0] - PAD_BEFORE
    table["hi"] += PAD_AFTER - wd.PIPELINE_PAD[1]
    light = {n: wd.merge_intervals(g["lo"], g["hi"]) for n, g in table.groupby("name")}
    span = points.groupby("TARGET_SNID")["night"].agg(["min", "max"])
    rows = []
    for name in targets["name"]:
        if name in light:
            source, spans = "pipeline", light[name]
        elif name in span.index:
            source = "undetected"
            spans = [(float(span.at[name, "min"]) - PAD_BEFORE, float(span.at[name, "max"]) + PAD_AFTER)]
        else:
            continue
        rows.append((name, "sn", spans[0][0], spans[-1][1], source, wd.format_intervals(spans)))
    return pd.DataFrame(rows, columns=["name", "kind", "mjd_start", "mjd_end", "source", "intervals"])


def main():
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    targets, inventory = build_targets(), build_inventory()
    print(f"{len(targets)} targets, {len(inventory)} griz exposures in the inventories", flush=True)
    hits = ccds_near(targets).rename(columns={"EXPNUM": "expnum", "DETPOS": "det", "CCDNUM": "ccdnum",
                                              "MJD_OBS": "mjd"})
    extra = find_unindexed(set(hits["expnum"]) - set(inventory.index))
    if extra is not None:
        inventory = pd.concat([inventory, extra])
        print(f"{len(extra)} covering exposures are on disk but in no inventory", flush=True)
    hits["same_file"] = hits["md5sum"] == hits["expnum"].map(inventory["md5"])
    # One row per pair: the processing version that is on disk if listed, and one CCD.
    hits = hits.sort_values(["name", "expnum", "same_file", "edge_px"], ascending=[True, True, False, False])
    hits = hits.drop_duplicates(["name", "expnum"], ignore_index=True)

    # Indexed exposures that point at a supernova but have no covering CCD: chip gaps, or missing metadata
    vec_t = np.asarray(hp.ang2vec(targets["ra"].to_numpy(), targets["dec"].to_numpy(), lonlat=True))
    ok = inventory["ra"].between(-360, 360) & inventory["dec"].between(-90, 90)
    vec_e = np.asarray(hp.ang2vec(inventory["ra"][ok].to_numpy(float) % 360, inventory["dec"][ok].to_numpy(float),
                                  lonlat=True))
    dist, _ = cKDTree(vec_t).query(vec_e)
    close = set(inventory.index[ok][dist < 2 * np.sin(np.radians(0.8) / 2)])
    print(f"indexed exposures pointing within 0.8 deg of a supernova: {len(close)}, with no covering CCD "
          f"{len(close - set(hits['expnum']))}; exposures without pointing {(~ok).sum()}", flush=True)

    science, baseline = plan_scopes(SCIENCE_PLANS), plan_scopes(BASELINE_PLANS)
    cols = ["TARGET_SNID", "scope", "band", "kind", "det", "dir", "night"]
    points = read(SFFT / "export_zp27.5/points.parquet", cols)
    dark = read(SFFT / "export_zp27.5/external_baseline_rows.parquet", cols)
    sci, miss_s = rows_to_pairs(points, science, inventory)
    bas, miss_b = rows_to_pairs(dark, baseline, inventory)
    tpl, no_file = template_inputs(points, science)
    key = list(zip(hits["name"], hits["expnum"]))
    hits["science"] = [k in sci for k in key]
    hits["baseline"] = [k in bas for k in key]
    hits["template"] = [e in tpl.get((n, b), ()) for n, e, b in zip(hits["name"], hits["expnum"], hits["band"])]
    print(f"SFFT rows without a resolved exposure: science {miss_s}/{len(points)}, baseline {miss_b}/{len(dark)}; "
          f"template selection files absent {len(no_file)}")
    print(f"SFFT pairs outside the footprint test: science {len(sci - set(key))}/{len(sci)}, "
          f"baseline {len(bas - set(key))}/{len(bas)}", flush=True)
    hits["sfft_role"] = [";".join(r for r, f in zip(("science", "baseline", "template"), flags) if f) or "none"
                         for flags in zip(hits["science"], hits["baseline"], hits["template"])]

    windows = build_windows(targets, points)
    spans = {n: wd.parse_intervals(t) for n, t in zip(windows["name"], windows["intervals"])}
    hits["in_window"] = [bool(wd.in_intervals(m, spans[n])) if n in spans else None
                         for n, m in zip(hits["name"], hits["mjd"])]

    exp = inventory.loc[inventory.index.isin(hits["expnum"])]
    with ThreadPoolExecutor(8) as pool:
        present = np.array(list(pool.map(lambda p: os.path.isfile(p[0]) and os.path.isfile(p[1]),
                                         zip(exp["source"], exp["mask_source"]))))
    print(f"{len(exp)} indexed exposures cover a supernova; image or mask absent for {(~present).sum()}")
    exp = exp[present]
    on_disk = hits["expnum"].isin(exp.index)
    pairs, lost = hits[on_disk], hits[~on_disk]
    groups = sky_groups(targets["name"], pairs)
    targets["field"] = targets["name"].map(groups)

    by_exp = pairs.assign(label=pairs["name"] + ":" + pairs["det"].astype(str)).groupby("expnum")
    first = by_exp.first()
    exp = exp.assign(mjd=first["mjd"], med_fwhm_px=first["med_FWHM"], field=first["name"].map(groups),
                     propid=exp["proposal"], n_sn=by_exp.size(), sn_ccds=by_exp["label"].agg(";".join),
                     sfft_science=by_exp["science"].any(), sfft_baseline=by_exp["baseline"].any(),
                     sfft_template=by_exp["template"].any())
    exp = exp.rename(columns={"source": "image_path", "mask_source": "dq_path"}).rename_axis("expnum").reset_index()

    front = ["name", "ra", "dec", "kind", "field"]
    targets[front + [c for c in targets if c not in front]].to_csv(OUT / "targets_sn.csv", index=False,
                                                                  float_format="%.8f")
    windows.to_csv(OUT / "windows_sn.csv", index=False)
    exp.sort_values("expnum")[[*tg.EXPOSURE_COLUMNS, "exptime", "mjd", "plver", "med_fwhm_px", "inventory", "n_sn",
                               "sfft_science", "sfft_baseline", "sfft_template", "sn_ccds"]].to_csv(
        OUT / "exposures.csv", index=False, float_format="%.10g")
    digits = {"x": 1, "y": 1, "edge_px": 1, "mjd": 5, "FWHM": 3, "SKYSIGMA": 3, "MAGZERO": 4, "teff": 3}
    keep = ["name", "expnum", "band", "det", "ccdnum", "x", "y", "edge_px", "mjd", "exptime", "proposal", "FWHM",
            "SKYSIGMA", "MAGZERO", "teff", "in_window", "sfft_role"]
    pairs[keep].round(digits).to_csv(OUT / "pairs.csv.gz", index=False)
    lost[[*keep[:-1], "md5sum", "PLVER"]].round(digits).to_csv(OUT / "pairs_not_on_disk.csv.gz", index=False)
    print(f"targets {len(targets)}, groups {targets['field'].nunique()}, exposures {len(exp)}, pairs {len(pairs)}, "
          f"archive pairs not on disk {len(lost)}")


if __name__ == "__main__":
    main()

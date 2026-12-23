"""Target lists, exposure lists and the lookup from exposure number to raw files.

Target list: CSV with columns name,ra,dec,kind,field (ICRS degrees; kind is sn, star, blank or fake).
Exposure list: CSV with columns expnum,band,caldat,propid,field,image_path,dq_path.
"""

import json
import pathlib
import re
import warnings

import numpy as np
import pandas as pd

TARGET_COLUMNS = ("name", "ra", "dec", "kind", "field")
TARGET_KINDS = ("sn", "star", "blank", "fake")
EXPOSURE_COLUMNS = ("expnum", "band", "caldat", "propid", "field", "image_path", "dq_path")

INVENTORY_DIR = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/templates/inventory")
DES_HEAD_PATH = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des_sn_public/"
                             "DES-SN5YR_c9a4fca/DES-SN5YR_DES_HEAD.FITS.gz")

NAME_MAX = 32  # width of the name column of bundle.EPOCH_DTYPE


def _check_targets(table, source="targets"):
    missing = [c for c in TARGET_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{source}: missing columns {missing}")
    table = table.loc[:, list(TARGET_COLUMNS)].reset_index(drop=True)
    table["name"] = table["name"].astype(str).str.strip()
    table["kind"] = table["kind"].astype(str).str.strip()
    table["field"] = table["field"].fillna("").astype(str)
    table["ra"] = table["ra"].astype(float)
    table["dec"] = table["dec"].astype(float)
    if table["name"].duplicated().any():
        dup = table.loc[table["name"].duplicated(), "name"].tolist()[:5]
        raise ValueError(f"{source}: duplicate target names, e.g. {dup}")
    if (table["name"].str.encode("utf-8").str.len() > NAME_MAX).any():
        raise ValueError(f"{source}: target names are limited to {NAME_MAX} bytes")
    bad_kind = sorted(set(table["kind"]) - set(TARGET_KINDS))
    if bad_kind:
        raise ValueError(f"{source}: unknown target kinds {bad_kind}")
    ok = np.isfinite(table["ra"]) & np.isfinite(table["dec"]) & table["dec"].between(-90, 90)
    if not ok.all():
        raise ValueError(f"{source}: {int((~ok).sum())} targets have invalid coordinates")
    table["ra"] = table["ra"] % 360.0
    return table


def read_targets(path):
    """Read a target list. Names stay strings, so DES SNIDs keep any leading zeros."""
    table = pd.read_csv(path, dtype={"name": str, "kind": str, "field": str}, keep_default_na=False,
                        na_values={"ra": [""], "dec": [""]})
    return _check_targets(table, str(path))


def write_targets(path, table):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    _check_targets(table, "targets").to_csv(path, index=False, float_format="%.10f")
    return path


def as_wcs(header_or_wcs):
    from astropy.wcs import WCS

    if isinstance(header_or_wcs, WCS):
        return header_or_wcs
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return WCS(header_or_wcs)


def targets_on_ccd(header_or_wcs, shape, targets, margin_px=0.0):
    """Targets whose position falls on a CCD.

    Parameters
    ----------
    header_or_wcs : FITS header or astropy WCS of the CCD
    shape : (ny, nx) of the CCD
    targets : DataFrame with at least ra and dec (degrees)
    margin_px : widen the CCD by this many pixels on every side (negative shrinks it)

    Returns
    -------
    Copy of the selected rows with added columns x and y, the 0-based pixel position (pixel centres at
    integers). The index of `targets` is kept.
    """
    wcs = as_wcs(header_or_wcs)
    ny, nx = shape
    ra = targets["ra"].to_numpy(float)
    dec = targets["dec"].to_numpy(float)

    # The TPV polynomial is only valid near the CCD: cut on angular distance before inverting it.
    corners = wcs.all_pix2world([[(nx - 1) / 2, (ny - 1) / 2], [0, 0], [nx - 1, ny - 1]], 0)
    sep = _separation(ra, dec, *corners[0])
    half_diag = _separation(corners[1:, 0], corners[1:, 1], *corners[0]).max()
    scale = half_diag / np.hypot(nx / 2, ny / 2)
    near = np.flatnonzero(sep <= 1.02 * half_diag + 1.5 * max(margin_px, 0.0) * scale)

    out = targets.iloc[near].copy()
    if len(near):
        x, y = wcs.all_world2pix(ra[near], dec[near], 0, quiet=True)
    else:
        x = y = np.empty(0)
    out["x"], out["y"] = x, y
    keep = ((x >= -0.5 - margin_px) & (x < nx - 0.5 + margin_px)
            & (y >= -0.5 - margin_px) & (y < ny - 0.5 + margin_px))
    return out[keep]


def _separation(ra, dec, ra0, dec0):
    """Angular distance in degrees."""
    ra, dec, ra0, dec0 = (np.deg2rad(np.asarray(v, float)) for v in (ra, dec, ra0, dec0))
    h = np.sin((dec - dec0) / 2) ** 2 + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2
    return np.rad2deg(2 * np.arcsin(np.sqrt(np.clip(h, 0, 1))))


# ----------------------------------------------------------------------------------------------------
# DES-SN candidates
# ----------------------------------------------------------------------------------------------------
def des_field_centres():
    """The ten DES-SN field centres as {field: (ra, dec)}, from the decam_cosmology package data."""
    from decam_cosmology.config import data_file

    doc = json.loads(data_file("des_deep_fields.json").read_text())
    return {f["name"][3:]: (float(f["ra"]), float(f["dec"]))
            for f in doc["fields"] if f["name"].startswith("SN-")}


def nearest_des_field(ra, dec):
    """Name of the closest DES-SN field centre for each position. A label only: fields overlap slightly."""
    centres = des_field_centres()
    names = np.array(list(centres))
    ra, dec = np.atleast_1d(ra), np.atleast_1d(dec)
    sep = np.array([_separation(ra, dec, *centres[n]) for n in names])
    return names[np.argmin(sep, axis=0)]


def load_des_candidates(head_path=DES_HEAD_PATH):
    """DES-SN5YR candidates as a target table (name = SNID).

    Only SNID, RA and DEC are decoded, through the package's blinding-safe column reader. `field` is the
    nearest DES-SN field centre.
    """
    from decam_cosmology.blinding import read_whitelisted_fits_columns

    head = read_whitelisted_fits_columns(head_path, ["SNID", "RA", "DEC"])
    table = pd.DataFrame({"name": head["SNID"].astype(str).str.strip(),
                          "ra": head["RA"].astype(float), "dec": head["DEC"].astype(float)})
    table["kind"] = "sn"
    table["field"] = nearest_des_field(table["ra"].to_numpy(), table["dec"].to_numpy())
    return _check_targets(table, str(head_path))


# ----------------------------------------------------------------------------------------------------
# Exposures
# ----------------------------------------------------------------------------------------------------
def field_from_object(name):
    """DES-SN field from an OBJECT card such as 'DES supernova hex SN-S1 tiling 20'; '' otherwise."""
    m = re.search(r"\bSN-([CESX]\d)\b", str(name))
    return m.group(1) if m else ""


def read_exposures(path):
    table = pd.read_csv(path, keep_default_na=False)
    missing = [c for c in EXPOSURE_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"{path}: missing columns {missing}")
    table["expnum"] = table["expnum"].astype(int)
    if table["expnum"].duplicated().any():
        raise ValueError(f"{path}: duplicate expnum")
    return table


def write_exposures(path, table):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.loc[:, list(EXPOSURE_COLUMNS)].to_csv(path, index=False)
    return path


def read_inventory(inventory_dir=INVENTORY_DIR):
    """The local exposure inventory as an exposure table indexed like the CSV file."""
    inv = pd.read_csv(pathlib.Path(inventory_dir) / "local_exposures.csv", keep_default_na=False)
    return pd.DataFrame({
        "expnum": inv["expnum"].astype(int), "band": inv["band"], "caldat": inv["caldat"],
        "propid": inv["proposal"], "field": [field_from_object(o) for o in inv["object"]],
        "image_path": inv["source"], "dq_path": inv["mask_source"]})


def resolve_exposures(expnums, inventory_dir=INVENTORY_DIR, inventory=None, check_files=True):
    """Exposure table (raw image and mask paths) for a list of exposure numbers.

    Returns (table, missing), where `missing` maps an expnum that cannot be staged to the reason.
    """
    inv = read_inventory(inventory_dir) if inventory is None else inventory
    wanted = list(dict.fromkeys(int(e) for e in expnums))
    rows = inv[inv["expnum"].isin(wanted)]
    missing, keep = {}, []
    for expnum in wanted:
        sub = rows[rows["expnum"] == expnum]
        if not len(sub):
            missing[expnum] = "not in the inventory"
            continue
        reason = "no image or mask path in the inventory"
        for idx, row in sub.iterrows():
            if not row["image_path"] or not row["dq_path"]:
                continue
            absent = [p for p in (row["image_path"], row["dq_path"])
                      if check_files and not pathlib.Path(p).is_file()]
            if absent:
                reason = f"file absent: {absent[0]}"
                continue
            keep.append(idx)
            reason = None
            break
        if reason:
            missing[expnum] = reason
    return rows.loc[keep, list(EXPOSURE_COLUMNS)].reset_index(drop=True), missing

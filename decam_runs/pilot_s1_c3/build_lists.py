#!/usr/bin/env python
"""Build the input lists of the DECam SMP pilot on DES-SN fields S1 and C3.

Run (from anywhere):

    PYTHONPATH=/global/homes/x/xhall/GitHub/decam-cosmology-pipeline/src \
    PYTHONDONTWRITEBYTECODE=1 \
    /global/cfs/cdirs/desicollab/users/xhall/envs/decam-cosmology-calibration/bin/python -s build_lists.py

All inputs are read-only. Outputs are written next to this script. No images are opened.
Blindness: the DES-SN5YR HEAD table is read only with
decam_cosmology.blinding.read_whitelisted_fits_columns (SNID, RA, DEC, FAKE).
"""
import datetime as dt
import glob
import os
import re
import sys
import warnings

sys.dont_write_bytecode = True

import healpy as hp
import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS
from scipy.spatial import cKDTree

from decam_cosmology.blinding import read_whitelisted_fits_columns
from decam_cosmology.calibration.catalogs import read_cone

OUT = os.path.dirname(os.path.abspath(__file__))
P = "/pscratch/sd/x/xhall/DESIRT/COSMOLOGY"
INV = P + "/rerun/des1517-max80-20261219/inventory/local_exposures.csv"
INV_T = P + "/rerun/des1517-max80-20261219/inventory/local_template_exposures.csv"
ARCH = P + "/misc/cosmology/exposures_latest_public_20261214.csv"
RAW = P + "/misc/download/COSMOLOGY"
HEAD = P + "/validation/des_sn_public/DES-SN5YR_c9a4fca/DES-SN5YR_DES_HEAD.FITS.gz"
PHOT = HEAD.replace("_HEAD.", "_PHOT.")
CIDS = "/global/homes/x/xhall/GitHub/decam-cosmology-pipeline/src/decam_cosmology/data/des_sn5yr_hd_cids.csv"
CAT = "/global/cfs/cdirs/desicollab/users/xhall/CATALOGS"
DESCAT = CAT + "/DES_6yr_CalibStarCat/des_y6_fgcm_v3_3_1"
GAIA = CAT + "/gaia_dr4/gaia"
LSCAT = CAT + "/LSDR11/ls_dr11_south"

PROPID = "2012B-0001"
BANDS = list("griz")
DATE0, DATE1 = "2013-08-01", "2018-02-28"
FIELDS = ["S1", "C3"]
ALL_FIELDS = ["C1", "C2", "C3", "E1", "E2", "S1", "S2", "X1", "X2", "X3"]
EXP_RADIUS = 1.1          # deg, exposure pointing from field centre
SRC_RADIUS = 1.05         # deg, stars and blanks from field centre
CAT_RADIUS = 1.2          # deg, catalogue cone (superset of SRC_RADIUS)
SN_RADIUS = 1.15          # deg, SN target if this close to the S1 or C3 centre
EPOCH = 2015.9            # star positions (middle of the five DES seasons)
PM_MAX = 10.0             # mas/yr, stars
STAR_SN_EXCL = 15.0       # arcsec, stars from every SN-list target
EDGE_ARCSEC = 20.0        # arcsec, minimum distance from a CCD edge in the reference exposure
DEAD_CCDS = (2, 31, 61)   # DECam CCDs dead or unreliable for part or all of the DES seasons
BLANK_EXCL = 10.0         # arcsec, blanks from any catalogued source
BLANK_TARGET_EXCL = 15.0  # arcsec, blanks from SN and star targets
BRIGHT = ((16, 30.0), (13, 60.0), (10, 120.0), (8, 300.0))   # (Gaia G below, exclusion radius arcsec)
BLEED_G, BLEED_LENGTH, BLEED_HALF_WIDTH = 10.0, 300.0, 10.0  # strip along RA about G < 10 stars
N_TRIAL = 3_000_000
MAG_EDGES = np.arange(17.0, 21.5001, 0.5)
N_STAR, N_BLANK = 300, 300
SEED = 20261222


def sep_deg(ra, dec, ra0, dec0):
    ra, dec = np.radians(ra), np.radians(dec)
    ra0, dec0 = np.radians(ra0), np.radians(dec0)
    s = np.sin((dec - dec0) / 2) ** 2 + np.cos(dec) * np.cos(dec0) * np.sin((ra - ra0) / 2) ** 2
    return np.degrees(2 * np.arcsin(np.sqrt(np.clip(s, 0, 1))))


def xyz(ra, dec):
    return hp.ang2vec(np.asarray(ra, float), np.asarray(dec, float), lonlat=True).reshape(-1, 3)


def chord(arcsec):
    return 2 * np.sin(np.radians(arcsec / 3600.0) / 2)


def season(caldat):
    y, m = int(caldat[:4]), int(caldat[5:7])
    if m >= 8:
        return str(y)
    if m <= 2:
        return str(y - 1)
    return "off-season"


def mjd_note(name):
    m = re.search(r"c4d_(\d{6})_(\d{6})", str(name))
    if not m:
        return f"no_timestamp"
    t = dt.datetime.strptime(m.group(1) + m.group(2), "%y%m%d%H%M%S")
    return f"mjd_from_filename={Time(t, scale='utc').mjd:.5f}"


def usable(path):
    return isinstance(path, str) and os.path.exists(path) and os.path.getsize(path) > 0


def find_on_disk(md5, caldat, band):
    """Look for one file in the three raw roots for this night and band only."""
    if not isinstance(md5, str):
        return None
    for root in ("SCIENCE", "TEMPLATE", "TEMPLATE_RESCUED"):
        for hit in sorted(glob.glob(f"{RAW}/{root}/{caldat}/HP*/DECam-{band}/{md5}_c4d_*.fits.fz")):
            if usable(hit):
                return hit
    return None


def find_other_version(name, caldat, band):
    """An ooi/ood pair of the same exposure (same timestamp) from another pipeline version."""
    stamp = re.search(r"c4d_\d{6}_\d{6}", name)
    if not stamp:
        return None, None
    hits = [h for root in ("SCIENCE", "TEMPLATE", "TEMPLATE_RESCUED")
            for h in glob.glob(f"{RAW}/{root}/{caldat}/HP*/DECam-{band}/*_{stamp.group(0)}_*.fits.fz") if usable(h)]
    for img in sorted(h for h in hits if "_ooi_" in h):
        tail = os.path.basename(img).split("_ooi_")[1]
        for dq in sorted(hits):
            if os.path.basename(dq).endswith("_ood_" + tail):
                return img, dq
    return None, None


def base_cut(d):
    return d[(d.proposal == PROPID) & d.band.isin(BANDS) & (d.caldat >= DATE0) & (d.caldat <= DATE1)]


# ---------------------------------------------------------------- exposures
def load_inventory():
    frames = []
    for path, label in ((INV, "science_inventory"), (INV_T, "template_inventory")):
        d = base_cut(pd.read_csv(path, low_memory=False)).copy()
        d["inventory"] = label
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    return d.drop_duplicates("expnum", keep="first")


def load_archive():
    cols = ["EXPNUM", "OBJECT", "caldat", "ifilter", "ra_center", "dec_center", "MAGZERO", "PLVER",
            "archive_filename", "md5sum", "prod_type", "proc_type", "obs_type", "proposal", "EXPTIME"]
    out = []
    for c in pd.read_csv(ARCH, usecols=cols, chunksize=100000, low_memory=False):
        c = c[(c.proposal == PROPID) & (c.caldat >= DATE0) & (c.caldat <= DATE1)
              & (c.obs_type == "object") & (c.proc_type == "instcal")]
        out.append(c)
    a = pd.concat(out, ignore_index=True)
    a["band"] = a.ifilter.str.split().str[0]
    return a[a.band.isin(BANDS)].copy()


def field_centres(inv):
    centres = {}
    for f in ALL_FIELDS:
        s = inv[inv.object.astype(str).str.contains(rf"SN-{f}(?!\d)", regex=True)]
        centres[f] = (float(np.median(s.ra)), float(np.median(s.dec)), len(s))
    return centres


def assign_field(ra, dec, centres, radius):
    field = np.full(len(ra), "", dtype=object)
    for f in FIELDS:
        r0, d0, _ = centres[f]
        field[sep_deg(ra, dec, r0, d0) <= radius] = f
    return field


def build_exposures(inv, arch, centres):
    inv = inv.copy()
    inv["field"] = assign_field(inv.ra.to_numpy(float), inv.dec.to_numpy(float), centres, EXP_RADIUS)
    inv = inv[inv.field != ""]
    good, missing = [], []

    def row(expnum, band, caldat, field, img, dq, exptime, name, obj, origin):
        return dict(expnum=int(expnum), band=band, caldat=caldat, propid=PROPID, field=field,
                    image_path=img, dq_path=dq, exptime=exptime, mjd_or_caldat_note=mjd_note(name),
                    object=obj, path_origin=origin)

    for r in inv.itertuples():
        img = r.source if usable(r.source) else find_on_disk(r.md5, r.caldat, r.band)
        dq = r.mask_source if usable(r.mask_source) else find_on_disk(r.mask_md5, r.caldat, r.band)
        rec = row(r.expnum, r.band, r.caldat, r.field, img, dq, r.exptime, r.expname, r.object, r.inventory)
        if img and dq and "_ooi_" in img and "_ood_" in dq:
            good.append(rec)
        else:
            why = [n for n, v in (("image", img), ("dq", dq)) if not v]
            rec["reason"] = ("in inventory but file not found on disk: " + "+".join(why)) if why else \
                "inventory path is not an ooi image / ood mask pair"
            missing.append(rec)

    have = set(inv.expnum.astype(int))
    a = arch.copy()
    a["field"] = assign_field(a.ra_center.to_numpy(float), a.dec_center.to_numpy(float), centres, EXP_RADIUS)
    a = a[(a.field != "") & ~a.EXPNUM.astype(int).isin(have)]
    for expnum, g in a.groupby("EXPNUM"):
        r = g.iloc[0]
        best = (None, None, r)
        for _, h in g.groupby("PLVER", dropna=False):
            im = h[h.prod_type == "image"]
            mk = h[h.prod_type == "dqmask"]
            img = next((p for p in (find_on_disk(m, r.caldat, r.band) for m in im.md5sum) if p and "_ooi_" in p), None)
            dq = next((p for p in (find_on_disk(m, r.caldat, r.band) for m in mk.md5sum) if p and "_ood_" in p), None)
            if (img is not None) + (dq is not None) > (best[0] is not None) + (best[1] is not None):
                best = (img, dq, h.iloc[0])
        img, dq, h = best
        origin = "archive_listed+disk_glob"
        if not (img and dq):
            img2, dq2 = find_other_version(os.path.basename(str(h.archive_filename)), r.caldat, r.band)
            if img2:
                img, dq, origin = img2, dq2, "other_processing_version_on_disk"
        rec = row(expnum, r.band, r.caldat, r.field, img, dq, h.EXPTIME,
                  os.path.basename(str(h.archive_filename)), r.OBJECT, origin)
        if img and dq:
            good.append(rec)
        else:
            absent = [n for n, v in (("image", img), ("dq", dq)) if not v]
            n_img, n_dq = (g.prod_type == "image").sum(), (g.prod_type == "dqmask").sum()
            rec["reason"] = (f"archive-listed, not in either inventory, not on disk: {'+'.join(absent)} "
                             f"(archive rows: image={n_img}, dqmask={n_dq})")
            missing.append(rec)

    order = ["field", "band", "expnum"]
    good = pd.DataFrame(good).sort_values(order).reset_index(drop=True)
    cols = list(good.columns) + ["reason"]
    missing = pd.DataFrame(missing, columns=cols).sort_values(order).reset_index(drop=True)
    return good, missing


# ---------------------------------------------------------------- supernovae
def field_labels(head):
    """FIELD labels of each object's PHOT epochs, sliced by the HEAD row pointers (1-based, inclusive)."""
    field = read_whitelisted_fits_columns(PHOT, ["FIELD"]).FIELD.to_numpy()
    out = []
    for lo, hi in zip(head.PTROBS_MIN.to_numpy(int), head.PTROBS_MAX.to_numpy(int)):
        out.append(sorted({str(x).strip() for x in pd.unique(field[lo - 1:hi])}))
    return out


def build_sn(centres):
    head = read_whitelisted_fits_columns(HEAD, ["SNID", "RA", "DEC", "FAKE", "PTROBS_MIN", "PTROBS_MAX"])
    names = np.array([str(s).strip() for s in head.SNID])
    ra, dec = head.RA.to_numpy(float), head.DEC.to_numpy(float)
    dist = np.vstack([sep_deg(ra, dec, *centres[f][:2]) for f in ALL_FIELDS])
    nearest = np.array(ALL_FIELDS)[dist.argmin(axis=0)]
    pdist = np.vstack([dist[ALL_FIELDS.index(f)] for f in FIELDS])
    keep = pdist.min(axis=0) <= SN_RADIUS
    pilot = np.array(FIELDS)[pdist.argmin(axis=0)]
    labels = field_labels(head)
    tokens = [{t for x in lab for t in re.findall(r"[CESX][123]", x)} for lab in labels]
    cid = pd.read_csv(CIDS, comment="#", dtype={"CID": str})
    des = set(cid.loc[cid.IDSURVEY == 10, "CID"].str.strip())
    out = pd.DataFrame(dict(name=names[keep], ra=ra[keep], dec=dec[keep], kind="sn", field=pilot[keep]))
    out["in_cosmology_list"] = out.name.isin(des)
    out["sep_from_centre_deg"] = np.round(pdist.min(axis=0)[keep], 4)
    out["nearest_des_field"] = nearest[keep]
    out["in_overlap"] = nearest[keep] != pilot[keep]
    out["des_field_label"] = ["+".join(labels[i]) for i in np.flatnonzero(keep)]
    lab_pilot = np.array([bool(t & set(FIELDS)) for t in tokens])
    inside = np.flatnonzero(keep)
    stats = dict(
        n_head=len(head), n_des_ids=len(des), n_des_ids_in_head=int(np.isin(names, list(des)).sum()),
        fake_values={str(k): int(v) for k, v in pd.Series(head.FAKE[keep]).value_counts().items()},
        max_sep=float(pdist.min(axis=0)[keep].max()), dup_names=int(out.name.duplicated().sum()),
        all_labels=pd.Series(["+".join(x) for x in labels]).value_counts().to_dict(),
        labelled={f: sum(f in t for t in tokens) for f in FIELDS},
        labelled_outside={f: sum(f in t and not k for t, k in zip(tokens, keep)) for f in FIELDS},
        outside_total=int((lab_pilot & ~keep).sum()),
        outside_total_in_list=int((lab_pilot & ~keep & np.isin(names, list(des))).sum()),
        outside_dist=np.round(np.sort(pdist.min(axis=0)[lab_pilot & ~keep]), 3).tolist(),
        other_label=pd.Series([f"{pilot[i]} rule, label {'+'.join(labels[i])}" for i in inside
                               if tokens[i] - {pilot[i]}], dtype=object).value_counts().to_dict(),
        n_other_label=sum(bool(tokens[i] - {pilot[i]}) for i in inside),
        n_no_own_label=sum(pilot[i] not in tokens[i] for i in inside),
        n_no_pilot_label=sum(not (tokens[i] & set(FIELDS)) for i in inside))
    return out.sort_values(["field", "name"]).reset_index(drop=True), stats


# ---------------------------------------------------------------- stars and blanks
def load_catalogues(centres, f):
    r0, d0, _ = centres[f]
    dcols = ["FGCM_ID", "RA", "DEC", "FLAG"] + [p + b for p in ("MAG_STD_", "MAGERR_STD_", "NGOOD_")
                                                for b in "GRIZ"]
    des = read_cone(DESCAT, dcols, r0, d0, CAT_RADIUS, "RA", "DEC").reset_index(drop=True)
    gcols = ["source_id", "ra", "dec", "ref_epoch", "pmra", "pmdec", "phot_g_mean_mag", "phot_variable_flag",
             "astrometric_params", "ruwe", "ipd_frac_multi_peak", "visibility_periods_used"]
    gaia = read_cone(GAIA, gcols, r0, d0, CAT_RADIUS, "ra", "dec").reset_index(drop=True)
    # positions at EPOCH (pmra includes cos dec); sources without proper motion stay at the reference epoch
    dtime = EPOCH - gaia.ref_epoch.to_numpy(float)
    pmra = np.nan_to_num(gaia.pmra.to_numpy(float))
    pmdec = np.nan_to_num(gaia.pmdec.to_numpy(float))
    gaia["dec_ep"] = gaia.dec + pmdec * dtime / 3.6e6
    gaia["ra_ep"] = (gaia.ra + pmra * dtime / 3.6e6 / np.cos(np.radians(gaia.dec))) % 360.0
    ls = read_cone(LSCAT, ["RA", "DEC", "TYPE", "FLUX_G", "FLUX_R", "FLUX_Z", "SHAPE_R", "MASKBITS"],
                   r0, d0, CAT_RADIUS, "RA", "DEC").reset_index(drop=True)
    return des, gaia, ls


def ccd_footprints(exp, centres, f):
    """Per-CCD WCS from the headers of one reference exposure (no pixel data are read)."""
    r0, d0, _ = centres[f]
    d = exp[exp.default_use & (exp.field == f) & (exp.band == "r") & (exp.exptime >= 90)].copy()
    meta = pd.read_csv(INV, usecols=["expnum", "ra", "dec"]).set_index("expnum")
    d["off"] = sep_deg(meta.ra.reindex(d.expnum).to_numpy(float), meta.dec.reindex(d.expnum).to_numpy(float), r0, d0)
    ref = d.dropna(subset=["off"]).sort_values(["off", "expnum"]).iloc[0]
    ccds = []
    with fits.open(ref.image_path) as hdul:
        for h in hdul[1:]:
            hdr = h.header
            if "CCDNUM" not in hdr or int(hdr["CCDNUM"]) in DEAD_CCDS:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                w = WCS(hdr)
            nx, ny = int(hdr["NAXIS1"]), int(hdr["NAXIS2"])
            ra_c, dec_c = w.wcs_pix2world([[nx / 2, ny / 2]], 1)[0]
            ccds.append((int(hdr["CCDNUM"]), w, nx, ny, ra_c, dec_c, float(hdr["CD1_2"])))
    return int(ref.expnum), ccds


def assign_ccd(ra, dec, ccds):
    """CCD number of each position in the reference exposure, 0 if off silicon or near an edge."""
    ra, dec = np.asarray(ra, float), np.asarray(dec, float)
    out = np.zeros(len(ra), int)
    edge = EDGE_ARCSEC / 0.263
    for num, w, nx, ny, ra_c, dec_c, _ in ccds:
        near = np.flatnonzero(sep_deg(ra, dec, ra_c, dec_c) < 0.2)
        if not len(near):
            continue
        x, y = w.wcs_world2pix(ra[near], dec[near], 1)
        inside = (x > edge) & (x < nx - edge) & (y > edge) & (y < ny - edge)
        out[near[inside]] = num
    return out


def spread_pick(cand, quota, cell_count, rng):
    """Pick ``quota`` rows, always from the least occupied CCD that still has a candidate."""
    pools = {c: list(rng.permutation(g.index.to_numpy())) for c, g in cand.groupby("cell")}
    chosen = []
    while len(chosen) < quota and pools:
        low = min(cell_count.get(c, 0) for c in pools)
        c = int(rng.choice([c for c in pools if cell_count.get(c, 0) == low]))
        chosen.append(pools[c].pop())
        cell_count[c] = cell_count.get(c, 0) + 1
        if not pools[c]:
            del pools[c]
    return chosen


def fill_quota(counts, total):
    """Equal share per bin; a bin with too few candidates gives all, the rest is shared by the others."""
    quota = [0] * len(counts)
    while sum(quota) < total:
        open_bins = [k for k in range(len(counts)) if quota[k] < counts[k]]
        if not open_bins:
            break
        for k in sorted(open_bins, key=lambda k: quota[k]):
            if sum(quota) < total:
                quota[k] += 1
    return quota


def match_gaia(des, gaia):
    """Separation (arcsec) and index of the nearest Gaia source (at EPOCH) for every FGCM entry."""
    dist, idx = cKDTree(xyz(gaia.ra_ep, gaia.dec_ep)).query(xyz(des.RA, des.DEC))
    return np.degrees(2 * np.arcsin(dist / 2)) * 3600, idx


def separation_population(centres, f, des, gaia):
    """Every FGCM entry within SN_RADIUS of the field centre that has a Gaia source within 1 arcsec."""
    r0, d0, _ = centres[f]
    sep, idx = match_gaia(des, gaia)
    inside = sep_deg(des.RA.to_numpy(float), des.DEC.to_numpy(float), r0, d0) <= SN_RADIUS
    m = inside & (sep <= 1.0)
    g = gaia.iloc[idx[m]].reset_index(drop=True)
    d = des[m].reset_index(drop=True)
    good = d.FLAG.isin([0, 16])
    for b in "GRIZ":
        good &= d["NGOOD_" + b] > 2
    dra = (d.RA - g.ra_ep) * np.cos(np.radians(g.dec_ep)) * 3600
    ddec = (d.DEC - g.dec_ep) * 3600
    pop = pd.DataFrame(dict(field=f, sep=sep[m], dra=dra, ddec=ddec, r=d.MAG_STD_R, good=good,
                            pm_ok=g.pmra.notna(),
                            clean=good & g.pmra.notna() & (g.ruwe < 1.4) & (np.hypot(g.pmra, g.pmdec) <= PM_MAX)))
    return pop, int(inside.sum()), int((inside & (sep > 1.0)).sum())


def separation_report(pops):
    L = ["Gaia - FGCM separation, whole FGCM standard-star population within "
         f"{SN_RADIUS} deg of the pilot centres (Gaia DR4 at epoch {EPOCH}, match <= 1 arcsec;",
         "dRA cos dec and dDec are FGCM minus Gaia, arcsec)"]
    allpop = pd.concat([p[0] for p in pops.values()])
    for f, (_, n, nun) in pops.items():
        L.append(f"  {f}: FGCM entries {n}, without Gaia within 1 arcsec {nun} ({100 * nun / n:.1f}%)")

    def line(label, d):
        if not len(d):
            return f"  {label:<38s} n=0"
        return (f"  {label:<38s} n={len(d):6d}  median {d.sep.median():.3f}  90% {d.sep.quantile(0.9):.3f}  "
                f">0.1: {(d.sep > 0.1).sum():5d} ({100 * (d.sep > 0.1).mean():.1f}%)  "
                f">0.2: {(d.sep > 0.2).sum():5d} ({100 * (d.sep > 0.2).mean():.1f}%)  "
                f"median dRA {d.dra.median():+.3f} dDec {d.ddec.median():+.3f}")

    for f in ["both"] + FIELDS:
        d = allpop if f == "both" else allpop[allpop.field == f]
        L.append(line(f"{f}: all matched", d))
        L.append(line(f"{f}: good griz (FLAG 0/16, NGOOD>2)", d[d.good]))
        L.append(line(f"{f}: good + PM, ruwe<1.4, pm<=10", d[d.clean]))
        L.append(line(f"{f}: no Gaia PM (position at 2017.5)", d[~d.pm_ok]))
    edges = [0, 17, 18, 19, 20, 20.5, 21, 21.5, 25]
    for a, b in zip(edges[:-1], edges[1:]):
        d = allpop[allpop.clean & (allpop.r >= a) & (allpop.r < b)]
        L.append(line(f"both clean, {a} <= r < {b}", d))
    return L


def build_stars(centres, f, des, gaia, sn, ccds, rng):
    r0, d0, _ = centres[f]
    sep, idx = match_gaia(des, gaia)
    d = des.copy()
    d["sep"], d["gaia_idx"] = sep, idx
    good = d.FLAG.isin([0, 16]) & (sep_deg(d.RA.to_numpy(float), d.DEC.to_numpy(float), r0, d0) <= SRC_RADIUS)
    for b in "GRIZ":
        good &= (d["NGOOD_" + b] > 2) & (d["MAG_STD_" + b] > 0) & (d["MAG_STD_" + b] < 40)
        good &= (d["MAGERR_STD_" + b] > 0) & (d["MAGERR_STD_" + b] <= 0.05)
    good &= (d.MAGERR_STD_R <= 0.03) & (d.MAG_STD_R >= MAG_EDGES[0]) & (d.MAG_STD_R < MAG_EDGES[-1])
    good &= d.sep <= 1.0
    d = d[good]
    g = gaia.iloc[d.gaia_idx.to_numpy()]
    quality = (g.pmra.notna() & g.pmdec.notna() & g.astrometric_params.isin([31, 95]) & (g.ruwe < 1.4)
               & (g.ipd_frac_multi_peak <= 2) & (g.visibility_periods_used >= 10)
               & (np.hypot(g.pmra, g.pmdec) <= PM_MAX)
               & ~g.phot_variable_flag.astype(str).isin(["VARIABLE", "POSSIBLE"])
               & g.phot_g_mean_mag.notna())
    d = d[quality.to_numpy()].copy()

    gtree = cKDTree(xyz(gaia.ra_ep, gaia.dec_ep))
    dtree = cKDTree(xyz(des.RA, des.DEC))
    g_mag = gaia.phot_g_mean_mag.to_numpy(float)
    d_r = np.where(des.MAG_STD_R.between(0.01, 40), des.MAG_STD_R, np.nan)
    keep = []
    for row, j in zip(d.index, d.gaia_idx):
        p = gtree.data[j]
        gn = [k for k in gtree.query_ball_point(p, chord(15.0)) if k != j]
        dn = [k for k in dtree.query_ball_point(p, chord(15.0)) if k != row]
        bad = any(np.linalg.norm(gtree.data[k] - p) <= chord(8.0) or g_mag[k] < g_mag[j] for k in gn)
        bad |= any(np.linalg.norm(dtree.data[k] - p) <= chord(8.0) or d_r[k] < d_r[row] for k in dn)
        keep.append(not bad)
    d = d[np.array(keep)].copy()
    g = gaia.iloc[d.gaia_idx.to_numpy()]
    # no SN-list target (either field) near the star: candidates include variable stars, and stamps would overlap
    clear = cKDTree(xyz(sn.ra, sn.dec)).query(xyz(g.ra_ep, g.dec_ep))[0] > chord(STAR_SN_EXCL)
    d, g = d[clear].copy(), g[clear]
    d["cell"] = assign_ccd(g.ra_ep, g.dec_ep, ccds)
    d = d[d.cell > 0].reset_index(drop=True)
    nbin = len(MAG_EDGES) - 1
    d["magbin"] = np.clip(np.digitize(d.MAG_STD_R, MAG_EDGES) - 1, 0, nbin - 1)
    counts = [int((d.magbin == k).sum()) for k in range(nbin)]
    quota = fill_quota(counts, N_STAR)
    cell_count, chosen = {}, []
    for k in sorted(range(nbin), key=lambda k: counts[k]):
        chosen += spread_pick(d[d.magbin == k], quota[k], cell_count, rng)
    s = d.loc[chosen].sort_values("MAG_STD_R").reset_index(drop=True)
    g = gaia.iloc[s.gaia_idx.to_numpy()].reset_index(drop=True)
    out = pd.DataFrame(dict(name=[f"STAR_{f}_{n}" for n in range(1000, 1000 + len(s))],
                            ra=np.round(g.ra_ep, 8), dec=np.round(g.dec_ep, 8), kind="star", field=f,
                            fgcm_id=s.FGCM_ID.astype(str), fgcm_flag=s.FLAG))
    for b in "griz":
        out["mag_" + b] = s["MAG_STD_" + b.upper()]
        out["magerr_" + b] = s["MAGERR_STD_" + b.upper()]
        out["ngood_" + b] = s["NGOOD_" + b.upper()]
    out["gaia_source_id"] = g.source_id.astype("int64")
    for src, dst in (("ra", "gaia_ra"), ("dec", "gaia_dec"), ("ref_epoch", "gaia_ref_epoch"), ("pmra", "pmra"),
                     ("pmdec", "pmdec"), ("phot_g_mean_mag", "gaia_g"), ("phot_variable_flag", "gaia_variable_flag")):
        out[dst] = g[src]
    out["fgcm_ra"], out["fgcm_dec"] = s.RA, s.DEC
    out["gaia_fgcm_sep_arcsec"] = np.round(s.sep, 4)
    for c in ("ruwe", "ipd_frac_multi_peak", "visibility_periods_used", "astrometric_params"):
        out["gaia_" + c] = g[c]
    out["ccdnum_ref"] = s.cell
    return out, len(d), counts


def build_blanks(centres, f, des, gaia, ls, sn, stars, ccds, rng):
    r0, d0, _ = centres[f]
    n = N_TRIAL
    rad = SRC_RADIUS * np.sqrt(rng.random(n))          # uniform in the tangent-plane disc
    phi = 2 * np.pi * rng.random(n)
    dec = d0 + rad * np.sin(phi)
    ra = (r0 + rad * np.cos(phi) / np.cos(np.radians(dec))) % 360.0
    ok = sep_deg(ra, dec, r0, d0) <= SRC_RADIUS
    ra, dec = ra[ok], dec[ok]

    def cut(cra, cdec, radius):
        nonlocal ra, dec
        if len(cra) and len(ra):
            keep = cKDTree(xyz(cra, cdec)).query(xyz(ra, dec))[0] > chord(radius)
            ra, dec = ra[keep], dec[keep]

    cut(des.RA, des.DEC, BLANK_EXCL)
    cut(gaia.ra_ep, gaia.dec_ep, BLANK_EXCL)
    cut(gaia.ra, gaia.dec, BLANK_EXCL)
    cut(ls.RA, ls.DEC, BLANK_EXCL)
    # extended sources: stay more than 3 half-light radii away
    size = np.minimum(3.0 * np.nan_to_num(ls.SHAPE_R.to_numpy(float)), 180.0)
    for k in np.flatnonzero(size > BLANK_EXCL):
        keep = sep_deg(ra, dec, ls.RA.iat[k], ls.DEC.iat[k]) * 3600 > size[k]
        ra, dec = ra[keep], dec[keep]
    cut(sn.ra, sn.dec, BLANK_TARGET_EXCL)
    cut(stars.ra, stars.dec, BLANK_TARGET_EXCL)
    gmag = gaia.phot_g_mean_mag.to_numpy(float)
    for limit, radius in BRIGHT:
        cut(gaia.ra_ep[gmag < limit], gaia.dec_ep[gmag < limit], radius)
    for k in np.flatnonzero(gmag < BLEED_G):           # bleed trails run along RA (CCD columns)
        dra = (ra - gaia.ra_ep.iat[k]) * np.cos(np.radians(dec)) * 3600
        ddec = (dec - gaia.dec_ep.iat[k]) * 3600
        keep = ~((np.abs(dra) < BLEED_LENGTH) & (np.abs(ddec) < BLEED_HALF_WIDTH))
        ra, dec = ra[keep], dec[keep]
    d = pd.DataFrame(dict(ra=ra, dec=dec))
    d["cell"] = assign_ccd(d.ra, d.dec, ccds)
    d = d[d.cell > 0].reset_index(drop=True)
    s = d.loc[spread_pick(d, N_BLANK, {}, rng)].sort_values(["dec", "ra"]).reset_index(drop=True)
    s["ra"], s["dec"] = np.round(s.ra, 7), np.round(s.dec, 7)

    def mag(flux):
        flux = np.asarray(flux, float)
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(flux > 0, 22.5 - 2.5 * np.log10(flux), np.nan)

    near = []
    for label, cra, cdec, m, band in (
            ("LS_DR11", ls.RA, ls.DEC, mag(ls.FLUX_R), "LS r"),
            ("DES_Y6_FGCM", des.RA, des.DEC, np.where(des.MAG_STD_R.between(0.01, 40), des.MAG_STD_R, np.nan),
             "DES r"),
            ("Gaia_DR4", gaia.ra_ep, gaia.dec_ep, gaia.phot_g_mean_mag.to_numpy(float), "Gaia G")):
        dist, i = cKDTree(xyz(cra, cdec)).query(xyz(s.ra, s.dec))
        near.append(pd.DataFrame(dict(nearest_sep_arcsec=np.round(np.degrees(2 * np.arcsin(dist / 2)) * 3600, 2),
                                      nearest_mag=np.round(np.asarray(m)[i], 3), nearest_mag_band=band,
                                      nearest_catalog=label, row=np.arange(len(s)))))
    near = pd.concat(near, ignore_index=True)
    near = near.loc[near.groupby("row").nearest_sep_arcsec.idxmin()].sort_values("row").drop(columns="row")
    out = pd.DataFrame(dict(name=[f"BLANK_{f}_{n}" for n in range(1000, 1000 + len(s))],
                            ra=s.ra, dec=s.dec, kind="blank", field=f))
    out = pd.concat([out, near.reset_index(drop=True)], axis=1)
    out["ccdnum_ref"] = s.cell
    bright = {lim: int(((gmag < lim) & (sep_deg(gaia.ra_ep.to_numpy(), gaia.dec_ep.to_numpy(), r0, d0)
                                       <= SRC_RADIUS)).sum()) for lim in (16, 13, 10, 8, 6)}
    info = dict(n_ls=len(ls), survivors=len(d), bright=bright,
                brightest=float(np.nanmin(gmag[sep_deg(gaia.ra_ep.to_numpy(), gaia.dec_ep.to_numpy(), r0, d0)
                                               <= CAT_RADIUS])))
    return out, info


def main():
    rng = np.random.default_rng(SEED)
    inv = load_inventory()
    centres = field_centres(inv[inv.inventory == "science_inventory"])
    arch = load_archive()
    exp, miss = build_exposures(inv, arch, centres)
    exp["default_use"] = [
        bool(re.search(rf"supernova hex SN-{f}(?!\d)", str(o))) and p != "other_processing_version_on_disk"
        for o, f, p in zip(exp.object, exp.field, exp.path_origin)]
    exp.to_csv(f"{OUT}/exposures.csv", index=False)
    miss.to_csv(f"{OUT}/exposures_missing.csv", index=False)

    sn, snstats = build_sn(centres)
    sn.to_csv(f"{OUT}/targets_sn.csv", index=False)

    stars, blanks, pool, pops, info, refs = [], [], {}, {}, {}, {}
    for f in FIELDS:
        des, gaia, ls = load_catalogues(centres, f)
        refs[f], ccds = ccd_footprints(exp, centres, f)
        st, npool, counts = build_stars(centres, f, des, gaia, sn, ccds, rng)
        st["default_use"] = True
        stars.append(st)
        pool[f] = (len(des), len(gaia), npool, counts, len(ccds), [c[6] for c in ccds])
        pops[f] = separation_population(centres, f, des, gaia)
        bl, info[f] = build_blanks(centres, f, des, gaia, ls, sn, st, ccds, rng)
        blanks.append(bl)
    stars, blanks = pd.concat(stars), pd.concat(blanks)
    stars.to_csv(f"{OUT}/targets_star.csv", index=False)
    blanks.to_csv(f"{OUT}/targets_blank.csv", index=False)

    # ------------------------------------------------------------ summary
    L = ["DECam SMP pilot input lists: DES-SN fields S1 and C3, 2013-08-01 to 2018-02-28, griz",
         f"Built {dt.date.today()} by build_lists.py (seed {SEED}).", "",
         "INPUTS", f"  science inventory : {INV}", f"  template inventory: {INV_T}",
         f"  archive metadata  : {ARCH}", f"  DES-SN5YR HEAD    : {HEAD}", f"  identifier list   : {CIDS}",
         f"  standards         : {DESCAT}", f"  Gaia DR4          : {GAIA}", f"  LS DR11           : {LSCAT}",
         "  The templates/inventory/local_exposures.csv copy (Nov 28) is equal row for row to the science",
         "  inventory used (same values; the rerun copy was chosen).", "",
         "FIELD CENTRES (median pointing of science-inventory exposures with object naming SN-<field>)"]
    for f in ALL_FIELDS:
        r, d, n = centres[f]
        L.append(f"  {f}: RA {r:.5f}  Dec {d:.5f}  (n={n})" + ("   <- pilot field" if f in FIELDS else ""))
    L += ["", "ROW COUNTS",
          f"  exposures.csv {len(exp)}; exposures_missing.csv {len(miss)}; targets_sn.csv {len(sn)}; "
          f"targets_star.csv {len(stars)}; targets_blank.csv {len(blanks)}"]
    for nm, d in (("exposures", exp), ("exposures_missing", miss)):
        L += ["", f"{nm}: field x band x season (season = start year of Aug-Feb)"]
        if len(d):
            t = pd.crosstab([d.field, d.band], d.caldat.map(season).rename("season"), margins=True,
                            margins_name="total")
            L.append(t.to_string())
        else:
            L.append("  none")
    du = exp[exp.default_use]
    L += ["", f"exposures.csv default_use = True ({len(du)} rows): field x band x season",
          pd.crosstab([du.field, du.band], du.caldat.map(season).rename("season"), margins=True,
                      margins_name="total").to_string()]
    other = exp[exp.path_origin == "other_processing_version_on_disk"].copy()
    other["tag"] = other.image_path.map(lambda x: re.search(r"_ooi_[a-zA-Z]+_(\w+)\.fits", x).group(1))
    L += ["", "other_processing_version_on_disk rows (default_use False)",
          other[["expnum", "band", "caldat", "field", "tag"]].to_string(index=False)]
    L += ["", "exposures.csv by field x path_origin", pd.crosstab(exp.field, exp.path_origin).to_string(),
          "", "exposures.csv by field x object class"]
    cls = exp.object.astype(str).map(lambda o: re.sub(r" tiling \d+", "", o)
                                     if "SN-" in o else ("C26202/HST" if "C26202" in o else "other: " + o[:40]))
    L.append(pd.crosstab(cls.rename("object"), exp.field).to_string())
    L += ["", "exposures.csv exptime (s) by field x band: min / median / max",
          exp.groupby(["field", "band"]).exptime.agg(["min", "median", "max"]).to_string()]
    if len(miss):
        L += ["", "missing reasons", miss.groupby(["field", "reason"]).size().to_string()]
    L += ["", "targets_sn: per field / in DES cosmology list (IDSURVEY 10)",
          sn.groupby("field").in_cosmology_list.agg(["size", "sum"]).rename(
              columns={"size": "n", "sum": "in_list"}).to_string(),
          f"  HEAD objects total {snstats['n_head']}; DES identifiers in list {snstats['n_des_ids']}, "
          f"of which in HEAD {snstats['n_des_ids_in_head']}; FAKE values among pilot SNe {snstats['fake_values']}; "
          f"max distance from centre {snstats['max_sep']:.3f} deg; duplicate names {snstats['dup_names']}"]
    L += [f"  in_overlap per field: {sn.groupby('field').in_overlap.sum().to_dict()}", "",
          "targets_sn cross-check against PHOT FIELD labels (all epochs of each object)",
          f"  objects with each pilot label in HEAD: {snstats['labelled']}; of those outside {SN_RADIUS} deg: "
          f"{snstats['labelled_outside']} (distinct {snstats['outside_total']}, "
          f"in cosmology list {snstats['outside_total_in_list']})",
          f"  distances of those outside (deg): {snstats['outside_dist']}",
          f"  inside the rule with a label of another field than assigned: {snstats['n_other_label']}; "
          f"without the assigned field's label: {snstats['n_no_own_label']}; with neither S1 nor C3: "
          f"{snstats['n_no_pilot_label']}",
          f"  breakdown: {snstats['other_label']}",
          f"  label strings over all HEAD objects: {snstats['all_labels']}"]
    L += ["", "targets_star / targets_blank per field",
          "  The first lists are kept as targets_star_v1.csv and targets_blank_v1.csv (superseded: star positions",
          "  were the FGCM catalogue positions; blanks ignored faint galaxies and bright-star artefacts)."]
    for f in FIELDS:
        st, bl = stars[stars.field == f], blanks[blanks.field == f]
        h = np.histogram(st.mag_r, MAG_EDGES)[0]
        nd, ng, npool, counts, nccd, _ = pool[f]
        per = st.ccdnum_ref.value_counts()
        per_b = bl.ccdnum_ref.value_counts()
        L.append(f"  {f}: stars {len(st)} (pool {npool}), blanks {len(bl)}; reference exposure {refs[f]} "
                 f"({nccd} CCDs used); stars per CCD {per.min()}-{per.max()} on {len(per)} CCDs; "
                 f"blanks per CCD {per_b.min()}-{per_b.max()} on {len(per_b)} CCDs")
        L.append("      star r histogram  " + ", ".join(f"{a:.1f}-{a + 0.5:.1f}:{n}" for a, n in zip(MAG_EDGES[:-1], h)))
        L.append("      candidates per bin " + ", ".join(f"{a:.1f}-{a + 0.5:.1f}:{n}" for a, n in zip(MAG_EDGES[:-1], counts)))
        L.append(f"      selected stars: Gaia-FGCM sep median {st.gaia_fgcm_sep_arcsec.median():.3f}, "
                 f">0.1: {(st.gaia_fgcm_sep_arcsec > 0.1).sum()}, >0.2: {(st.gaia_fgcm_sep_arcsec > 0.2).sum()} arcsec; "
                 f"gaia_variable_flag {st.gaia_variable_flag.value_counts(dropna=False).to_dict()}")
        i = info[f]
        L.append(f"      LS DR11 rows in cone {i['n_ls']}; blank trial points surviving all cuts {i['survivors']}; "
                 f"nearest-source separation of blanks min {bl.nearest_sep_arcsec.min():.1f} / "
                 f"median {bl.nearest_sep_arcsec.median():.1f} arcsec")
        L.append(f"      Gaia stars within {SRC_RADIUS} deg brighter than G: {i['bright']}; brightest in the "
                 f"{CAT_RADIUS} deg cone G = {i['brightest']:.2f}")
    L += [""] + separation_report(pops)
    L += ["", "SELECTIONS",
          f"  Exposures: proposal {PROPID}, band griz, caldat in range, pointing within {EXP_RADIUS} deg of S1 or C3",
          "  centre; ooi image and ood mask both exist with non-zero size. Union of science inventory, template",
          "  inventory, and archive-listed exposures found by per-night glob under misc/download/COSMOLOGY.",
          "  Where the archive-listed image file is absent but another processing version of the same exposure",
          "  (same c4d timestamp, matching ooi/ood suffix) is on disk, that pair is used and",
          "  path_origin = other_processing_version_on_disk (check its plver/zeropoint before trusting it).",
          f"  SNe: within {SN_RADIUS} deg of the S1 or C3 centre (field = that pilot field, the nearer if both);",
          "  nearest_des_field = nearest of the ten centres, in_overlap = it differs from field; des_field_label =",
          "  distinct PHOT FIELD values of the object (sliced by HEAD PTROBS_MIN/MAX, joined with +).",
          "  default_use (exposures): object is a DES supernova hex of the row's field and path_origin is not",
          "  other_processing_version_on_disk. default_use (stars): all True (variables are already removed).",
          "  Stars: DES Y6 FGCM v3.3.1, FLAG in {0,16}, NGOOD_GRIZ > 2, MAGERR_STD_GIZ <= 0.05, MAGERR_STD_R <= 0.03,",
          f"  17.0 <= MAG_STD_R < 21.5, within {SRC_RADIUS} deg of centre. Gaia DR4 counterpart within 1 arcsec (Gaia at",
          f"  epoch {EPOCH}) with pmra and pmdec, astrometric_params 31 or 95 (5/6-parameter), ruwe < 1.4,",
          f"  ipd_frac_multi_peak <= 2, visibility_periods_used >= 10, total pm <= {PM_MAX} mas/yr, phot_variable_flag",
          "  not VARIABLE or POSSIBLE. Isolation: no other Gaia or FGCM source within 8 arcsec, none brighter within",
          "  15 arcsec (Gaia G against G, FGCM r against r). At least 15 arcsec from every targets_sn.csv position.",
          "  ra, dec = Gaia position propagated to the epoch;",
          "  fgcm_ra, fgcm_dec = catalogue position. Magnitude: equal share per 0.5 mag bin in r, short bins give all",
          f"  they have and the others take up the deficit. Spread: least-filled CCD first, on silicon > {EDGE_ARCSEC} arcsec",
          f"  from an edge in one reference exposure per field, CCDs {DEAD_CCDS} excluded.",
          f"  Blanks: random within {SRC_RADIUS} deg, same CCD spreading; > {BLANK_EXCL} arcsec from every DES Y6 FGCM, Gaia DR4",
          "  and LS DR11 source (all types); > 3 SHAPE_R (capped 180 arcsec) from extended LS sources;",
          f"  > {BLANK_TARGET_EXCL} arcsec from SN targets and new stars; Gaia G < 16/13/10/8 excluded to "
          "30/60/120/300 arcsec;",
          f"  and a strip +-{BLEED_HALF_WIDTH} arcsec in Dec, +-{BLEED_LENGTH} arcsec in RA about G < {BLEED_G} stars "
          "(bleed trails along CCD columns).",
          "  nearest_* columns: closest catalogued source in the three catalogues (magnitude band given; blank if none).",
          "",
          "CAVEATS",
          "  - Blanks avoid catalogued sources only. Sources below the LS DR11 limit, ghosts, satellite trails,",
          "    cosmic rays, crosstalk and bad columns are not excluded; no image or mask pixel was inspected.",
          "  - Blanks are in unusually empty sky (few percent of the area passes), so they under-sample the typical",
          "    background of a supernova position (faint-neighbour and host light). LS DR11 may include DECam data",
          "    from the same exposures being fitted.",
          "  - Magnitude and isolation cuts use catalogues; unresolved companions can remain.",
          "  - Stars are limited to the Gaia magnitude limit and to clean astrometry; the faint bins thin out.",
          "  - Stars are not filtered on parallax. Offsets below about 0.01 arcsec from the propagation to a single",
          "    epoch remain (pm <= 10 mas/yr over +-2.5 yr is at most 25 mas, 0.1 px; parallax ignored).",
          "  - The separation statistics use Gaia at 2015.9, not at each star's FGCM epoch; sources without a Gaia",
          "    proper motion stay at 2017.5.",
          "  - CCD footprints come from one exposure per field: dithers and dead amplifiers mean not every target is",
          "    on silicon in every exposure. The dead-CCD list is from prior knowledge of DECam, not from the data.",
          "  - fakes/, targets_real.csv and targets_all.csv built from the earlier lists need rebuilding.",
          "  - MJD in mjd_or_caldat_note is parsed from the file name timestamp (UTC), not read from headers.",
          "  - exposures.csv includes all 2012B-0001 pointings in the radius, including non-SN ones (C26202/HST",
          "    standard field, wide survey) and short exposures; filter on default_use or 'object'.",
          "  - File existence and size checked only; no checksum. Pixel data were not read.",
          "  - 'Missing' is relative to the archive metadata snapshot of 2026-12-14."]
    open(f"{OUT}/README_lists.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

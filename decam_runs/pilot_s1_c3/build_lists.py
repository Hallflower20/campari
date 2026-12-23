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

sys.dont_write_bytecode = True

import healpy as hp
import numpy as np
import pandas as pd
from astropy.time import Time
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
CIDS = "/global/cfs/cdirs/desicollab/users/xhall/GitHub/DECAM_FOLLOWUP_COSMOLOGY/config/des_sn5yr_hd_cids.csv"
CAT = "/global/cfs/cdirs/desicollab/users/xhall/CATALOGS"
DESCAT = CAT + "/DES_6yr_CalibStarCat/des_y6_fgcm_v3_3_1"
GAIA = CAT + "/gaia_dr4/gaia"

PROPID = "2012B-0001"
BANDS = list("griz")
DATE0, DATE1 = "2013-08-01", "2018-02-28"
FIELDS = ["S1", "C3"]
ALL_FIELDS = ["C1", "C2", "C3", "E1", "E2", "S1", "S2", "X1", "X2", "X3"]
EXP_RADIUS = 1.1          # deg, exposure pointing from field centre
SRC_RADIUS = 1.05         # deg, stars and blanks from field centre
CAT_RADIUS = 1.2          # deg, catalogue cone (superset of SRC_RADIUS)
SN_RADIUS = 1.15          # deg, SN target if this close to the S1 or C3 centre
ISOLATION = 6.0           # arcsec, stars
BLANK_EXCL = 10.0         # arcsec, blanks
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
    gcols = ["source_id", "ra", "dec", "ref_epoch", "pmra", "pmdec", "phot_g_mean_mag", "phot_variable_flag"]
    gaia = read_cone(GAIA, gcols, r0, d0, CAT_RADIUS, "ra", "dec").reset_index(drop=True)
    return des, gaia


def spread_pick(cand, quota, cell_count, rng):
    """Pick ``quota`` rows, always from the least occupied sky cell that still has a candidate."""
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


def sky_cell(ra, dec, ra0, dec0):
    """36 equal-area cells: 3 annuli x 12 position-angle sectors."""
    dx = (ra - ra0) * np.cos(np.radians(dec0))
    dy = dec - dec0
    ring = np.minimum((3 * (np.hypot(dx, dy) / SRC_RADIUS) ** 2).astype(int), 2)
    sector = ((np.arctan2(dy, dx) + np.pi) / (2 * np.pi) * 12).astype(int) % 12
    return ring * 12 + sector


def build_stars(centres, f, des, gaia, rng):
    r0, d0, _ = centres[f]
    dtree = cKDTree(xyz(des.RA, des.DEC))
    gtree = cKDTree(xyz(gaia.ra, gaia.dec))
    d = des.copy()
    good = d.FLAG.isin([0, 16]) & (sep_deg(d.RA.to_numpy(float), d.DEC.to_numpy(float), r0, d0) <= SRC_RADIUS)
    for b in "GRIZ":
        good &= (d["NGOOD_" + b] > 2) & (d["MAG_STD_" + b] > 0) & (d["MAG_STD_" + b] < 40)
        good &= (d["MAGERR_STD_" + b] > 0) & (d["MAGERR_STD_" + b] <= 0.05)
    good &= (d.MAGERR_STD_R <= 0.03) & (d.MAG_STD_R >= MAG_EDGES[0]) & (d.MAG_STD_R < MAG_EDGES[-1])
    d = d[good].copy()
    v = xyz(d.RA, d.DEC)
    n_des = np.array([len(x) for x in dtree.query_ball_point(v, chord(ISOLATION))])
    near = gtree.query_ball_point(v, chord(ISOLATION))
    match, keep = [], []
    for p, n, idx in zip(v, n_des, near):
        close = [j for j in idx if np.linalg.norm(gtree.data[j] - p) <= chord(1.0)]
        match.append(close[0] if close else -1)
        keep.append(n == 1 and len(idx) == len(close) and len(close) <= 1)
    d["gaia_idx"] = match
    d = d[np.array(keep)].reset_index(drop=True)
    d["cell"] = sky_cell(d.RA.to_numpy(float), d.DEC.to_numpy(float), r0, d0)
    nbin = len(MAG_EDGES) - 1
    d["magbin"] = np.clip(np.digitize(d.MAG_STD_R, MAG_EDGES) - 1, 0, nbin - 1)
    quota = [N_STAR // nbin + (1 if k < N_STAR % nbin else 0) for k in range(nbin)]
    cell_count, chosen = {}, []
    for k in sorted(range(nbin), key=lambda k: (d.magbin == k).sum()):
        chosen += spread_pick(d[d.magbin == k], quota[k], cell_count, rng)
    s = d.loc[chosen].sort_values("MAG_STD_R").reset_index(drop=True)
    out = pd.DataFrame(dict(name=[f"STAR_{f}_{n}" for n in range(1, len(s) + 1)], ra=s.RA, dec=s.DEC,
                            kind="star", field=f, fgcm_id=s.FGCM_ID.astype(str), fgcm_flag=s.FLAG))
    for b in "griz":
        out["mag_" + b] = s["MAG_STD_" + b.upper()]
        out["magerr_" + b] = s["MAGERR_STD_" + b.upper()]
        out["ngood_" + b] = s["NGOOD_" + b.upper()]
    g = gaia.reindex(s.gaia_idx.to_numpy()).reset_index(drop=True)  # index -1 gives NaN
    out["gaia_source_id"] = pd.array([None if i < 0 else int(gaia.source_id.iat[i]) for i in s.gaia_idx], dtype="Int64")
    for src, dst in (("ra", "gaia_ra"), ("dec", "gaia_dec"), ("ref_epoch", "gaia_ref_epoch"), ("pmra", "pmra"),
                     ("pmdec", "pmdec"), ("phot_g_mean_mag", "gaia_g"), ("phot_variable_flag", "gaia_variable_flag")):
        out[dst] = g[src]
    return out, len(d), d.groupby("magbin").size().to_dict()


def build_blanks(centres, f, des, gaia, sn, rng):
    r0, d0, _ = centres[f]
    trees = [cKDTree(xyz(des.RA, des.DEC)), cKDTree(xyz(gaia.ra, gaia.dec)), cKDTree(xyz(sn.ra, sn.dec))]
    n = 20000
    rad = SRC_RADIUS * np.sqrt(rng.random(n))          # uniform in the tangent-plane disc
    phi = 2 * np.pi * rng.random(n)
    dec = d0 + rad * np.sin(phi)
    ra = (r0 + rad * np.cos(phi) / np.cos(np.radians(dec))) % 360.0
    ok = sep_deg(ra, dec, r0, d0) <= SRC_RADIUS
    v = xyz(ra, dec)
    for t in trees:
        ok &= t.query(v)[0] > chord(BLANK_EXCL)
    bright = gaia[gaia.phot_g_mean_mag < 13.0]
    if len(bright):
        ok &= cKDTree(xyz(bright.ra, bright.dec)).query(v)[0] > chord(60.0)
    d = pd.DataFrame(dict(ra=ra[ok], dec=dec[ok]))
    d["cell"] = sky_cell(d.ra.to_numpy(), d.dec.to_numpy(), r0, d0)
    s = d.loc[spread_pick(d, N_BLANK, {}, rng)].sort_values(["dec", "ra"]).reset_index(drop=True)
    return pd.DataFrame(dict(name=[f"BLANK_{f}_{n}" for n in range(1, len(s) + 1)],
                             ra=np.round(s.ra, 7), dec=np.round(s.dec, 7), kind="blank", field=f))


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

    stars, blanks, pool = [], [], {}
    for f in FIELDS:
        des, gaia = load_catalogues(centres, f)
        s, npool, bins = build_stars(centres, f, des, gaia, rng)
        stars.append(s)
        pool[f] = (len(des), len(gaia), npool, bins)
        blanks.append(build_blanks(centres, f, des, gaia, sn[sn.field == f], rng))
    stars, blanks = pd.concat(stars), pd.concat(blanks)
    stars["default_use"] = stars.gaia_variable_flag.astype(str) != "VARIABLE"
    stars.to_csv(f"{OUT}/targets_star.csv", index=False)
    blanks.to_csv(f"{OUT}/targets_blank.csv", index=False)

    # ------------------------------------------------------------ summary
    L = ["DECam SMP pilot input lists: DES-SN fields S1 and C3, 2013-08-01 to 2018-02-28, griz",
         f"Built {dt.date.today()} by build_lists.py (seed {SEED}).", "",
         "INPUTS", f"  science inventory : {INV}", f"  template inventory: {INV_T}",
         f"  archive metadata  : {ARCH}", f"  DES-SN5YR HEAD    : {HEAD}", f"  identifier list   : {CIDS}",
         f"  standards         : {DESCAT}", f"  Gaia DR4          : {GAIA}",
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
    L += ["", "targets_star / targets_blank per field"]
    for f in FIELDS:
        s = stars[stars.field == f]
        h = np.histogram(s.mag_r, MAG_EDGES)[0]
        nd, ng, npool, bins = pool[f]
        L.append(f"  {f}: stars {len(s)} (pool {npool} isolated candidates; DES Y6 rows in {CAT_RADIUS} deg cone "
                 f"{nd}, Gaia {ng}); Gaia match {s.gaia_source_id.notna().sum()}; with proper motion "
                 f"{s.pmra.notna().sum()}; default_use {s.default_use.sum()}; blanks {(blanks.field == f).sum()}")
        L.append("      r histogram " + ", ".join(f"{a:.1f}-{a + 0.5:.1f}:{n}" for a, n in zip(MAG_EDGES[:-1], h)))
        L.append(f"      gaia_variable_flag: {s.gaia_variable_flag.value_counts(dropna=False).to_dict()}")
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
          "  other_processing_version_on_disk. default_use (stars): Gaia DR4 phot_variable_flag != VARIABLE.",
          "  Stars: DES Y6 FGCM v3.3.1 columns FGCM_ID, RA, DEC, FLAG in {0,16}, NGOOD_GRIZ > 2,",
          "  MAGERR_STD_GIZ <= 0.05, MAGERR_STD_R <= 0.03, 17.0 <= MAG_STD_R < 21.5;",
          f"  within {SRC_RADIUS} deg of centre; no other DES Y6 standard and no Gaia DR4 source within",
          f"  {ISOLATION} arcsec other than the star's own counterpart (<= 1 arcsec). Equal quota per 0.5 mag bin in r,",
          "  spread over 36 equal-area cells (3 annuli x 12 sectors). Gaia columns: ra, dec, ref_epoch, pmra,",
          "  pmdec, phot_g_mean_mag, phot_variable_flag (mas/yr, pmra includes cos dec).",
          f"  Blanks: random within {SRC_RADIUS} deg; > {BLANK_EXCL} arcsec from DES Y6 standards (any flag), Gaia DR4",
          "  and pilot-field DES-SN5YR positions; > 60 arcsec from Gaia G < 13.", "",
          "CAVEATS",
          "  - Blank positions are NOT guaranteed empty: faint galaxies, faint stars and image artefacts are not",
          "    excluded by DES Y6 standards or Gaia. DES Y6 Gold was not consulted.",
          "  - Star isolation is likewise blind to galaxies and to sources fainter than Gaia/FGCM.",
          "  - No star rows are removed for variability (see default_use) or parallax. Catalogue RA/Dec are FGCM",
          "    positions; apply Gaia proper motion from gaia_ref_epoch where needed. A 1 arcsec match without",
          "    epoch propagation means very high proper motion stars may lack a Gaia match.",
          "  - Targets are spread over a disc; chip gaps and dead CCDs mean not every target is on silicon",
          "    in every exposure.",
          "  - MJD in mjd_or_caldat_note is parsed from the file name timestamp (UTC), not read from headers.",
          "  - exposures.csv includes all 2012B-0001 pointings in the radius, including non-SN ones (C26202/HST",
          "    standard field, wide survey) and short exposures; filter on the 'object' column if unwanted.",
          "  - File existence and size checked only; no checksum and no FITS read.",
          "  - 'Missing' is relative to the archive metadata snapshot of 2026-12-14."]
    open(f"{OUT}/README_lists.txt", "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Calibration stars and blank-sky positions around every DEBASS supernova, and the site tables of the fake planner.

    $E/bin/python -s build_validation.py [--limit N]        (environment: see README_lists.txt)

Reads targets_sn.csv, windows_sn.csv, pairs.csv.gz, hosts.csv. Writes next to this script:

  sites.csv           one row per supernova: field, position, science run, window, host position
  site_pairs.csv.gz   name, x, y, det, in_window: where the supernova falls in every exposure
  targets_star.csv    up to N_STAR stars per supernova, Gaia DR4 positions at the middle of its exposure dates
  targets_blank.csv   up to N_BLANK empty positions per supernova

A site is one supernova. All positions lie within REACH of it, on its CCD in most of its exposures (MIN_COVERAGE).
README_lists.txt has the selections and the counts.
"""

import argparse
import pathlib

import healpy as hp
import numpy as np
import pandas as pd
from decam_cosmology.calibration import catalogs as cat
from decam_cosmology.config import parse_reference_order
from scipy.spatial import cKDTree

from campari.decam import fakes as fk
from campari.decam import targets as tg
from campari.decam import windows as wd

HERE = pathlib.Path(__file__).resolve().parent
SEED = 20261225
BANDS = list("griz")
ORDER = "des-dr11-dr10-ps1"           # reference_order of the staging recipe
EXCLUDED = ("S7", "S30", "N30")       # as the fake planner; S30 and N30 were dead for years
REACH = 400.0                         # arcsec
MIN_COVERAGE = (0.7, 0.5)             # share of the exposures in the window, and of the anchors
EDGE_PX = 76.0                        # 20 arcsec
N_STAR, N_BLANK = 8, 5
MIN_STANDARDS = 20                    # the package takes the first survey of the ladder with this many on a CCD
MAG_EDGES = (15.5, 16.75, 18.0, 19.0, 19.75, 20.5)
PM_MAX = (5.0, 10.0)                  # mas/yr: preferred, accepted. Exposures span up to 13 years
TARGET_SEPARATION = 15.0              # arcsec, from supernovae and between validation targets
STAR_MAX_SB, BLANK_MAX_SB = 23.0, 26.0     # model galaxy light at the position, r mag/arcsec2, must be fainter
BLANK_EXCL = 10.0
BRIGHT = ((16, 30.0), (13, 60.0), (10, 120.0), (8, 300.0))    # (Gaia G below, exclusion radius arcsec)
BLEED_G, BLEED_LENGTH, BLEED_HALF_WIDTH = 10.0, 300.0, 10.0   # strip along RA, the CCD columns
N_TRIAL = 40000
GAIA_COLUMNS = ["source_id", "ra", "dec", "ref_epoch", "pmra", "pmdec", "phot_g_mean_mag", "phot_variable_flag",
                "astrometric_params", "ruwe", "ipd_frac_multi_peak", "visibility_periods_used"]


def build_sites():
    """Site table and the clean pair table. 2022sum has no SFFT window: it gets one from its only DEBASS run."""
    sn = pd.read_csv(HERE / "targets_sn.csv", dtype={"name": str, "field": str})
    windows = pd.read_csv(HERE / "windows_sn.csv", dtype={"name": str}).set_index("name")
    hosts = pd.read_csv(HERE / "hosts.csv", dtype={"name": str}).set_index("name")
    pairs = pd.read_csv(HERE / "pairs.csv.gz", dtype={"name": str, "proposal": str, "in_window": str})
    rows = []
    for t in sn.itertuples():
        mine = pairs[pairs["name"] == t.name]
        if t.name in windows.index:
            start, end = windows.at[t.name, "mjd_start"], windows.at[t.name, "mjd_end"]
            inside = mine[mine["mjd"].between(start, end)]
            science = inside[inside["sfft_role"].str.contains("science")]
            run = science if len(science) else inside
            source = windows.at[t.name, "source"]
        else:
            run = mine[mine["proposal"] == "2020B-0053"]
            start, end = run["mjd"].min() - wd.PAD_BEFORE, run["mjd"].max() + wd.PAD_AFTER
            source = "unmeasured"
        host = hosts.loc[t.name]
        rows.append(dict(name=t.name, field=t.field, ra=t.ra, dec=t.dec, run_start=run["mjd"].min(),
                         run_end=run["mjd"].max(), mjd_start=start, mjd_end=end, window_source=source,
                         host_ra=host["host_ra"] if host["hostless"] is not True else np.nan,
                         host_dec=host["host_dec"] if host["hostless"] is not True else np.nan,
                         mjd_middle=0.5 * (mine["mjd"].min() + mine["mjd"].max()), n_exposures=len(mine)))
    sites = pd.DataFrame(rows)
    span = sites.set_index("name")
    pairs = pairs[["name", "expnum", "x", "y", "det", "mjd"]].copy()
    pairs["in_window"] = ((pairs["mjd"] >= pairs["name"].map(span["mjd_start"]))
                          & (pairs["mjd"] <= pairs["name"].map(span["mjd_end"])))
    return sites, pairs


def near(tree_xy, xy, radius):
    """True for every point of xy with a point of tree_xy closer than radius."""
    if not len(tree_xy) or not len(xy):
        return np.zeros(len(xy), bool)
    return cKDTree(tree_xy).query(xy)[0] < radius


class Site:
    """Catalogues around one supernova, in tangent-plane coordinates (east, north, arcsec)."""

    def __init__(self, row, pairs, root, order):
        self.row = row
        self.plane = fk.TangentPlane(row.ra, row.dec)
        self.footprint = fk.SiteFootprint(row.ra, row.dec, pairs["x"], pairs["y"], pairs["in_window"], MIN_COVERAGE)
        cone = (row.ra, row.dec, REACH / 3600)
        cache = cat.CatalogConeCache(max_cones=40, max_partitions=40)
        self.refs = {b: cat.references(*cone, b, root=root, order=order, cache=cache) for b in BANDS}
        wide = (REACH + 320) / 3600             # bright stars outside the area matter too
        gaia = cat.read_cone(root / cat.gaia_release_info("dr4")["relative"], GAIA_COLUMNS, row.ra, row.dec, wide, "ra",
                             "dec", cache=cache).reset_index(drop=True)
        year = cat.mjd_to_julian_year(row.mjd_middle)
        dt = year - gaia["ref_epoch"].to_numpy(float)
        pmra, pmdec = (np.nan_to_num(gaia[c].to_numpy(float)) for c in ("pmra", "pmdec"))
        gaia["dec_ep"] = gaia["dec"] + pmdec * dt / 3.6e6
        gaia["ra_ep"] = (gaia["ra"] + pmra * dt / 3.6e6 / np.cos(np.radians(gaia["dec"]))) % 360
        self.gaia, self.gaia_xy = gaia, self.xy(gaia["ra_ep"], gaia["dec_ep"])
        self.sources = fk.load_sources(row.ra, row.dec, (REACH + 60) / 3600)
        self.source_xy = self.xy(self.sources["ra"], self.sources["dec"])
        self.has_ls = len(self.sources) > 0
        self.ps1_xy = np.empty((0, 2))
        if not self.has_ls and row.dec > -30:
            raw = cat.read_cone(root / "PS1_forcedmean/forced_mean_object", ["raMean", "decMean"], row.ra, row.dec,
                                (REACH + 60) / 3600, "raMean", "decMean", cache=cache)
            self.ps1_xy = self.xy(raw["raMean"], raw["decMean"])

    def xy(self, ra, dec):
        return np.column_stack(self.plane.forward(ra, dec)).reshape(-1, 2)

    def galaxy_light(self, xy):
        return fk.surface_brightness(self.sources, self.source_xy, xy) if self.has_ls else np.full(len(xy), np.inf)

    def on_silicon(self, xy):
        return self.footprint.contains(*self.plane.inverse(*xy.T), EDGE_PX) if len(xy) else np.zeros(0, bool)

    def survey(self):
        """The first survey of the ladder with enough r-band standards, as staging would choose."""
        counts = {name: len(table) for name, table in self.refs["r"].items()}
        for name, n in counts.items():
            if n >= MIN_STANDARDS:
                return name
        return max(counts, key=counts.get) if any(counts.values()) else None

    def stars(self, taken, rng):
        """Up to N_STAR standards with good Gaia astrometry, spread over magnitude."""
        survey = self.survey()
        if survey is None:
            return pd.DataFrame()
        g = self.gaia
        base = self.refs["r"][survey]
        if not len(base) or not len(g):
            return pd.DataFrame()
        dist, idx = cKDTree(self.gaia_xy).query(self.xy(base["ra"], base["dec"]))
        s = base[["id", "ra", "dec"]].rename(columns={"ra": "ref_ra", "dec": "ref_dec"}).assign(sep=dist, gaia=idx)
        for b in BANDS:
            table = self.refs[b][survey].drop_duplicates("id").set_index("id")
            s["mag_" + b], s["magerr_" + b] = s["id"].map(table["mag"]), s["id"].map(table["emag"])
        s = s[(s["sep"] <= 0.7) & s["mag_r"].between(MAG_EDGES[0], MAG_EDGES[-1], inclusive="left")
              & (s[["mag_" + b for b in BANDS]].notna().sum(axis=1) >= 3)].drop_duplicates("gaia")
        h = g.iloc[s["gaia"]].reset_index(drop=True)
        s = s.reset_index(drop=True)
        pm = np.hypot(h["pmra"], h["pmdec"])
        good = (h["pmra"].notna() & h["astrometric_params"].isin([31, 95]) & (h["ruwe"] < 1.4)
                & (h["ipd_frac_multi_peak"] <= 2) & (h["visibility_periods_used"] >= 10) & (pm <= PM_MAX[1])
                & ~h["phot_variable_flag"].astype(str).isin(["VARIABLE", "POSSIBLE"]))
        s, h, pm = s[good].reset_index(drop=True), h[good].reset_index(drop=True), pm[good].to_numpy()
        if not len(s):
            return pd.DataFrame()
        xy = self.gaia_xy[s["gaia"]]
        keep = np.hypot(*xy.T) > TARGET_SEPARATION
        keep &= ~near(taken, xy, TARGET_SEPARATION) & self.on_silicon(xy) & (self.galaxy_light(xy) > STAR_MAX_SB)
        tree, mag = cKDTree(self.gaia_xy), g["phot_g_mean_mag"].to_numpy(float)
        # Isolation: nothing within 8 arcsec that matters, nothing brighter within 15.
        ls_r, ls_tree = self.sources["mag"].to_numpy(float), cKDTree(self.source_xy) if self.has_ls else None
        for k in np.flatnonzero(keep):
            j, r = s["gaia"][k], s["mag_r"][k]
            others = [i for i in tree.query_ball_point(xy[k], 15.0) if i != j]
            crowded = any(np.hypot(*(self.gaia_xy[i] - xy[k])) <= 8 or mag[i] < mag[j] for i in others)
            if ls_tree is not None:
                d = [(np.hypot(*(self.source_xy[i] - xy[k])), ls_r[i]) for i in ls_tree.query_ball_point(xy[k], 8.0)]
                crowded |= any(sep > 1.0 and m < r + 4 for sep, m in d)       # 2.5 per cent of its flux
            keep[k] = not crowded
        s, h, pm, xy = s[keep].reset_index(drop=True), h[keep].reset_index(drop=True), pm[keep], xy[keep]
        if not len(s):
            return pd.DataFrame()
        # One star per magnitude bin in turn, small proper motions first.
        order = np.lexsort((rng.random(len(s)), pm > PM_MAX[0]))
        bins = np.digitize(s["mag_r"], MAG_EDGES) - 1
        queue = {b: [k for k in order if bins[k] == b] for b in range(len(MAG_EDGES) - 1)}
        chosen = []
        while len(chosen) < N_STAR and any(queue.values()):
            for b in queue:
                while queue[b] and len(chosen) < N_STAR:
                    k = queue[b].pop(0)
                    if not near(xy[chosen], xy[k:k + 1], TARGET_SEPARATION)[0]:
                        chosen.append(k)
                        break
        s, h = s.iloc[chosen].reset_index(drop=True), h.iloc[chosen].reset_index(drop=True)
        out = pd.DataFrame({"ra": h["ra_ep"].round(8), "dec": h["dec_ep"].round(8), "survey": survey, "fgcm_id": s["id"]})
        for b in BANDS:
            out["mag_" + b], out["magerr_" + b] = s["mag_" + b].round(4), s["magerr_" + b].round(4)
        out["gaia_source_id"], out["gaia_g"] = h["source_id"].astype("int64"), h["phot_g_mean_mag"].round(3)
        out["gaia_ra"], out["gaia_dec"], out["gaia_ref_epoch"] = h["ra"], h["dec"], h["ref_epoch"]
        out["pmra"], out["pmdec"], out["gaia_ref_sep_arcsec"] = h["pmra"], h["pmdec"], s["sep"].round(4)
        return out

    def blanks(self, taken, rng):
        """Up to N_BLANK positions clear of every catalogued source, bright stars and their bleed strips."""
        if not self.has_ls and not len(self.ps1_xy):
            return pd.DataFrame()
        r, angle = REACH * np.sqrt(rng.random(N_TRIAL)), rng.uniform(0, 2 * np.pi, N_TRIAL)
        xy = np.column_stack([r * np.sin(angle), r * np.cos(angle)])
        xy = xy[self.on_silicon(xy)]
        catalogued = [self.gaia_xy, self.xy(self.gaia["ra"], self.gaia["dec"]), self.source_xy, self.ps1_xy]
        catalogued += [self.xy(t["ra"], t["dec"]) for b in BANDS for t in self.refs[b].values() if len(t)]
        xy = xy[~near(np.concatenate(catalogued), xy, BLANK_EXCL)]
        xy = xy[(np.hypot(*xy.T) > TARGET_SEPARATION) & ~near(taken, xy, TARGET_SEPARATION)]
        for centre, size in zip(self.source_xy, np.minimum(3 * self.sources["radius"].to_numpy(float), 180.0)):
            if size > BLANK_EXCL:
                xy = xy[np.hypot(*(xy - centre).T) > size]
        g = self.gaia["phot_g_mean_mag"].to_numpy(float)
        for limit, radius in BRIGHT:
            xy = xy[~near(self.gaia_xy[g < limit], xy, radius)]
        for centre in self.gaia_xy[g < BLEED_G]:
            d = np.abs(xy - centre)
            xy = xy[~((d[:, 0] < BLEED_LENGTH) & (d[:, 1] < BLEED_HALF_WIDTH))]
        xy = xy[:2000]
        xy = xy[self.galaxy_light(xy) > BLANK_MAX_SB] if len(xy) else xy
        chosen = np.empty((0, 2))
        for p in xy:
            if len(chosen) == N_BLANK:
                break
            if not near(chosen, p[None], TARGET_SEPARATION)[0]:
                chosen = np.vstack([chosen, p])
        if not len(chosen):
            return pd.DataFrame()
        ra, dec = self.plane.inverse(*chosen.T)
        return pd.DataFrame({"ra": np.round(ra, 7), "dec": np.round(dec, 7),
                             "catalogue": "LS_DR11" if self.has_ls else "PS1"})


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--limit", type=int, help="only the first N supernovae, print only")
    args = ap.parse_args()
    sites, pairs = build_sites()
    root, order = cat.root_path(), parse_reference_order(ORDER)
    seen = dict(tuple(pairs[~pairs["det"].isin(EXCLUDED)].groupby("name")))
    everything = pd.DataFrame({"ra": sites["ra"], "dec": sites["dec"]})
    stars, blanks, counts = [], [], []
    for number, row in enumerate(sites.iloc[:args.limit].itertuples()):
        count = dict(name=row.name, field=row.field, survey="", stars=0, blanks=0, ls=False)
        counts.append(count)
        if row.name not in seen:
            continue
        rng = np.random.default_rng([SEED, number])
        site = Site(row, seen[row.name], root, order)

        def taken():
            table = pd.concat([everything, *(t[["ra", "dec"]] for t in stars + blanks)])
            table = table[tg._separation(table["ra"], table["dec"], row.ra, row.dec) < 0.3]
            return site.xy(table["ra"], table["dec"])

        for kind, found, make in (("stars", stars, site.stars), ("blanks", blanks, site.blanks)):
            table = make(taken(), rng)
            count[kind] = len(table)
            if len(table):
                found.append(table.assign(site=row.name, field=row.field))
        count |= dict(survey=site.survey() or "", ls=site.has_ls)
        if number % 20 == 0:
            print(number, count, flush=True)
    counts = pd.DataFrame(counts)
    sites = sites.merge(counts.rename(columns={"survey": "star_survey", "ls": "has_ls", "stars": "n_star",
                                               "blanks": "n_blank"}).drop(columns="field"), on="name", how="left")

    front = ["name", "ra", "dec", "kind", "field", "site"]
    for kind, parts in (("star", stars), ("blank", blanks)):
        table = pd.concat(parts, ignore_index=True)
        table = table.assign(kind=kind, name=[f"{kind.upper()}_{f}_{n:05d}" for n, f in enumerate(table["field"])])
        table = table[front + [c for c in table if c not in front]]
        if args.limit:
            print(table.drop(columns=["gaia_ra", "gaia_dec"], errors="ignore").head(20).to_string())
        else:
            table.to_csv(HERE / f"targets_{kind}.csv", index=False)
    if not args.limit:
        sites.to_csv(HERE / "sites.csv", index=False)
        pairs.drop(columns="mjd").to_csv(HERE / "site_pairs.csv.gz", index=False)
    print(counts.describe(include="all").to_string())
    print(counts["survey"].value_counts().to_string())
    for kind in ("stars", "blanks"):
        print(kind, "total", counts[kind].sum(), "per site", counts[kind].value_counts().sort_index().to_dict(),
              "per field group", counts.groupby("field")[kind].sum().describe().round(1).to_dict())


if __name__ == "__main__":
    main()

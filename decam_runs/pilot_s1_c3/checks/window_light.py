"""Do the scene-model fit windows of the pilot supernovae leave supernova light in the anchor epochs?

    python -s decam_runs/pilot_s1_c3/checks/window_light.py [--out <dir>] [--windows <windows_real.csv>]

Reads epoch keys and the predicted DES S/N from the benchmark table, and the SFFT pipeline's OWN fluxes from its
export.  No DES flux is read and no method is compared with another.
"""

import argparse
import pathlib

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from decam_cosmology.blinding import assert_blind_columns, assert_blind_path

from campari.decam.windows import in_intervals, merge_intervals, parse_intervals

VALIDATION = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des-5yr-harmonized-20261219")
PILOT = pathlib.Path(__file__).resolve().parents[1]
OUT = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/checks")
BANDS = "griz"
MMAG = 2500.0 / np.log(10.0)
EDGE_DAYS = 100.0
NEIGHBOUR_DAYS = 15.0


def read(path, columns, **kwargs):
    assert_blind_columns(columns)
    return pq.read_table(assert_blind_path(path), columns=columns, **kwargs).to_pandas()


def season_bounds(mjd):
    """MJD of the 1 July before and after ``mjd``."""
    date = np.datetime64("1858-11-17") + np.timedelta64(int(np.floor(mjd)), "D")
    year, month = int(str(date)[:4]), int(str(date)[5:7])
    year -= month < 7
    mjd_of = lambda y: float((np.datetime64(f"{y}-07-01") - np.datetime64("1858-11-17")).astype(int))  # noqa: E731
    return mjd_of(year), mjd_of(year + 1) - 1e-3


def merge(intervals):
    return merge_intervals(*zip(*intervals)) if intervals else []


def distance_and_side(mjd, intervals):
    """For an MJD outside all intervals: days to the nearest edge and "before", "after" or "gap"."""
    if mjd < intervals[0][0]:
        return intervals[0][0] - mjd, "before"
    if mjd > intervals[-1][1]:
        return mjd - intervals[-1][1], "after"
    return min(min(abs(mjd - lo), abs(mjd - hi)) for lo, hi in intervals), "gap"


def edge_mask(mjd, intervals, days=EDGE_DAYS):
    """Dark epochs within ``days`` beyond any window edge."""
    near = np.zeros(len(mjd), bool)
    for lo, hi in intervals:
        near |= ((mjd < lo) & (mjd >= lo - days)) | ((mjd > hi) & (mjd <= hi + days))
    return near & ~in_intervals(mjd, intervals)


def light(flux, stat, base, unit):
    """Weighted mean flux, its error and reduced chi2.

    The baseline error is common to the epochs of one baseline unit (batch), so it does not average down.
    """
    if len(flux) == 0:
        return np.nan, np.nan, np.nan
    w = 1.0 / stat**2
    total = w.sum()
    mean = float(w @ flux / total)
    variance = 1.0 / total + sum(float(w[unit == u] @ base[unit == u] / total) ** 2 for u in np.unique(unit))
    chi2 = float(np.sum(w * (flux - mean) ** 2) / (len(flux) - 1)) if len(flux) > 1 else 1.0
    return mean, float(np.sqrt(variance)), chi2


class Curve:
    """The SFFT light curve of one supernova as arrays."""

    def __init__(self, rows):
        self.mjd = rows["MJD"].to_numpy(float)
        self.night = rows["night"].to_numpy(int)
        self.band = rows["band"].to_numpy(str)
        self.flux = rows["FLUX_OURS_BASESUB"].to_numpy(float)
        self.stat = rows["E_OURS"].to_numpy(float)
        self.base = np.nan_to_num(rows["BASELINE_OURS_ERR"].to_numpy(float))
        self.total = rows["FLUXERR_OURS_BASESUB"].to_numpy(float)
        self.unit = rows["BATCH"].to_numpy(str)

    def measure(self, mask):
        return light(self.flux[mask], self.stat[mask], self.base[mask], self.unit[mask])

    def nightly_z(self):
        """Per night, the band-combined significance sum_b z_b / sqrt(n_b). Returns (nights, z)."""
        parts = []
        for band in BANDS:
            use = self.band == band
            if not use.any():
                continue
            t = pd.DataFrame({"night": self.night[use], "w": 1 / self.stat[use] ** 2, "f": self.flux[use],
                              "b": self.base[use]})  # fmt: skip
            t["wf"], t["wb"] = t.w * t.f, t.w * t.b
            g = t.groupby("night")[["w", "wf", "wb"]].sum()
            parts.append(g.wf / g.w / np.sqrt(1 / g.w + (g.wb / g.w) ** 2))
        z = pd.concat(parts, axis=1)
        combined = z.sum(axis=1, min_count=1) / np.sqrt(z.notna().sum(axis=1))
        return combined.index.to_numpy(int), combined.to_numpy(float)


# Rules: (name, function(intervals, curve, nights, z) -> intervals). Only the SFFT fluxes enter.
def rule_pad(extra_pre, extra_post):
    def apply(intervals, curve, nights, z):
        return merge([(lo - extra_pre, hi + extra_post) for lo, hi in intervals])

    return apply


def rule_seasons(intervals, curve, nights, z):
    return merge([(season_bounds(lo)[0], season_bounds(hi)[1]) for lo, hi in intervals])


def rule_walk(n_quiet, threshold=2.0):
    """Move each edge outward over nights until ``n_quiet`` consecutive observed nights have z < threshold."""

    def apply(intervals, curve, nights, z):
        out = []
        for lo, hi in intervals:
            for direction in (-1, 1):
                if direction < 0:
                    order = np.flatnonzero(nights + 0.5 < lo)[::-1]
                else:
                    order = np.flatnonzero(nights + 0.5 > hi)
                quiet = 0
                for i in order:
                    if z[i] >= threshold:
                        quiet = 0
                        lo, hi = (min(lo, nights[i] + 0.5), hi) if direction < 0 else (lo, max(hi, nights[i] + 1.5))
                    else:
                        quiet += 1
                        if quiet >= n_quiet:
                            break
            out.append((lo, hi))
        return merge(out)

    return apply


def rule_free_nights(threshold):
    def apply(intervals, curve, nights, z):
        lit = nights[(z > threshold) & ~in_intervals(nights + 1.0, intervals)]
        return merge(list(intervals) + [(n + 0.5, n + 1.5) for n in lit])

    return apply


def rule_free_seasons(threshold):
    """Free every observing season whose mean dark flux, combined over bands, exceeds ``threshold`` sigma."""

    def apply(intervals, curve, nights, z):
        out = list(intervals)
        dark = ~in_intervals(curve.mjd, intervals)
        start = season_bounds(curve.mjd.min())[0]
        while start <= curve.mjd.max():
            end = season_bounds(start + 1)[1]
            inside = dark & (curve.mjd >= start) & (curve.mjd <= end)
            values = []
            for band in BANDS:
                mean, err, chi2 = curve.measure(inside & (curve.band == band))
                if np.isfinite(mean):
                    values.append(mean / err / np.sqrt(max(chi2, 1.0)))
            if values and np.sum(values) / np.sqrt(len(values)) > threshold:
                out.append((start, end))
            start = end + 1e-3
        return merge(out)

    return apply


def chain(*rules):
    def apply(intervals, curve, nights, z):
        for rule in rules:
            intervals = rule(intervals, curve, nights, z)
        return intervals

    return apply


RULES = {
    "current": rule_pad(0, 0),
    "pad 100/300": rule_pad(40, 100),
    "pad 60/365": rule_pad(0, 165),
    "whole seasons": rule_seasons,
    "walk N=3": rule_walk(3),
    "walk N=5": rule_walk(5),
    "free nights z>3": rule_free_nights(3.0),
    "free nights z>5": rule_free_nights(5.0),
    "free lit seasons >3": rule_free_seasons(3.0),
    "whole seasons + lit seasons >3": chain(rule_seasons, rule_free_seasons(3.0)),
    "whole seasons + lit seasons >5": chain(rule_seasons, rule_free_seasons(5.0)),
}


def dark_statistics(curve, intervals):
    """Per band: the dark-epoch light (all, edge, far) and the peak flux in the window."""
    dark = ~in_intervals(curve.mjd, intervals)
    near = edge_mask(curve.mjd, intervals)
    records = []
    for band in BANDS:
        use = curve.band == band
        record = {"band": band, "n_dark": int((use & dark).sum())}
        for label, mask in (("dark", dark), ("edge", near), ("far", dark & ~near)):
            mean, err, chi2 = curve.measure(use & mask)
            infl = np.sqrt(max(chi2, 1.0)) if np.isfinite(chi2) else np.nan
            record.update({f"{label}_flux": mean, f"{label}_s": mean / err, f"{label}_s_infl": mean / err / infl,
                           f"{label}_err": err * infl})  # fmt: skip
        bright = use & ~dark & (curve.flux > 5 * curve.total)
        record["peak"] = float(curve.flux[bright].max()) if bright.sum() >= 3 else np.nan
        records.append(record)
    return records


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=pathlib.Path, default=OUT)
    parser.add_argument("--windows", default=PILOT / "v2" / "windows_real.csv")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)

    windows = pd.read_csv(args.windows, dtype={"name": str})
    sn = windows[windows["kind"] == "sn"]
    print("pilot supernovae by window source:", sn["source"].value_counts().to_dict())
    targets = pd.read_csv(PILOT / "targets_sn.csv", usecols=["name", "field", "in_cosmology_list"],
                          dtype={"name": str})  # fmt: skip
    cosmology = set(targets.loc[targets["in_cosmology_list"], "name"])
    field = dict(zip(targets["name"], targets["field"]))
    print("cosmology-list pilot SNe by window source:",
          sn[sn["name"].isin(cosmology)]["source"].value_counts().to_dict())  # fmt: skip
    pipeline = sn[sn["source"] == "pipeline"]
    intervals = {r.name: parse_intervals(r.intervals) for r in pipeline[["name", "intervals"]].itertuples(index=False)}

    association = pd.read_parquet(VALIDATION / "raw_des_1516/measure/scoring/association.parquet",
                                  columns=["REQ", "SNID"])  # fmt: skip
    name_of = dict(zip(association["REQ"], association["SNID"].astype(str).str.strip()))

    # (b) is the SMP window the union of the pipeline's windows over all batches and positions?
    lw = read(VALIDATION / "export_zp27.5/windows.parquet", ["SNID", "lo", "hi", "BATCH", "pos_src"])
    lw["name"] = lw["SNID"].map(name_of)
    lw = lw[lw["name"].isin(set(intervals))]
    differ = [n for n, g in lw.groupby("name") if merge(list(zip(g.lo, g.hi))) != intervals[n]]
    print(f"(b) SMP windows that differ from the union over batches: {len(differ)} of {len(intervals)}; "
          f"objects with windows in more than one batch: {(lw.groupby('name').BATCH.nunique() > 1).sum()}")

    boxes = sorted(req for req, name in name_of.items() if name in intervals)
    columns = ["SNID", "BATCH", "band", "MJD", "night", "dir", "det", "HAS_BASELINE", "FLUX_OURS_BASESUB",
               "FLUXERR_OURS_BASESUB", "E_OURS", "BASELINE_OURS_ERR"]  # fmt: skip
    points = read(VALIDATION / "export_zp27.5/points.parquet", columns, filters=[("SNID", "in", boxes)])
    points["name"] = points["SNID"].map(name_of)
    print("export rows:", len(points), "without baseline:", int((~points["HAS_BASELINE"]).sum()))
    usable = points["HAS_BASELINE"] & np.isfinite(points["FLUX_OURS_BASESUB"]) & (points["E_OURS"] > 0)
    good = points[usable].assign(t=lambda d: d["MJD"].round(4)).sort_values("E_OURS", kind="stable")
    good = good.drop_duplicates(["name", "band", "t"]).sort_values(["name", "MJD"], kind="stable")

    # benchmark rows: keys and predicted S/N only
    bench = read(VALIDATION / "des10_5yr_2013_2017_matched_epochs.parquet",
                 ["DES_SNID", "REQ", "BATCH", "band", "dir", "det", "night", "MJD_des", "PRED_SNR"])  # fmt: skip
    bench["name"] = bench["DES_SNID"].astype(str).str.strip()
    bench = bench[bench["name"].isin(set(intervals))].drop_duplicates(["name", "band", "dir", "det", "BATCH"])
    key = ["SNID", "BATCH", "band", "dir", "det"]
    bench = bench.rename(columns={"REQ": "SNID"}).merge(
        points[key + ["FLUX_OURS_BASESUB", "FLUXERR_OURS_BASESUB"]], on=key, how="left", validate="many_to_one")
    bench["own_snr"] = bench["FLUX_OURS_BASESUB"] / bench["FLUXERR_OURS_BASESUB"]
    bench["mjd"] = bench["MJD_des"].astype(float)
    bench["inside"] = False
    for name, rows in bench.groupby("name"):
        bench.loc[rows.index, "inside"] = in_intervals(rows["mjd"], intervals[name])
    bench["cosmo"] = bench["name"].isin(cosmology)

    # ---- question 1
    outside = []
    for name, rows in bench.groupby("name"):
        times, band_of, inside = rows["mjd"].to_numpy(), rows["band"].to_numpy(str), rows["inside"].to_numpy()
        for i, row in zip(np.flatnonzero((~inside) & (rows["PRED_SNR"].to_numpy() > 5)),
                          rows[(~rows["inside"]) & (rows["PRED_SNR"] > 5)].itertuples(index=False)):  # fmt: skip
            days, side = distance_and_side(row.mjd, intervals[name])
            near = (band_of == band_of[i]) & (np.abs(times - row.mjd) <= NEIGHBOUR_DAYS)
            near &= np.floor(times - 0.5) != np.floor(row.mjd - 0.5)
            outside.append({"name": name, "band": row.band, "mjd": row.mjd, "cosmo": row.cosmo, "snr": row.PRED_SNR,
                            "own_snr": row.own_snr, "days": days, "side": side, "n_near": int(near.sum()),
                            "n_near_inside": int(inside[near].sum())})  # fmt: skip
    outside = pd.DataFrame(outside)
    curves = {name: Curve(rows) for name, rows in good.groupby("name")}
    # is there sustained light around the row (same band, +-15 d, the row's own night excluded)?
    sustained = []
    for r in outside.itertuples(index=False):
        c = curves.get(r.name)
        if c is None:
            sustained.append(np.nan)
            continue
        mask = (c.band == r.band) & (np.abs(c.mjd - r.mjd) <= NEIGHBOUR_DAYS) & (c.night != int(np.floor(r.mjd - .5)))
        mean, err, _ = c.measure(mask & ~in_intervals(c.mjd, intervals[r.name]))
        sustained.append(mean / err)
    outside["near_dark_s"] = sustained

    lit_around = outside["near_dark_s"] >= 3
    where = np.where(outside["side"] == "gap", "in a gap",
                     np.where(outside["days"] <= EDGE_DAYS, "within 100 d of an edge", ">100 d from any window"))
    cause = np.where(
        lit_around, np.char.add("light around the row, ", where.astype(str)),
        np.where(outside["own_snr"] >= 3, "one significant point, dark neighbourhood",
                 np.where(outside["n_near_inside"] > 0, "no light outside; F_LOO inherited from inside the window",
                          "no SFFT light at the row or around it")),
    )  # fmt: skip
    outside["cause"] = cause
    outside.to_csv(args.out / "benchmark_rows_outside.csv", index=False)

    for label, pick in (("cosmology list", True), ("other candidates", False)):
        b = bench[bench["cosmo"] == pick]
        o = outside[outside["cosmo"] == pick]
        print(f"\n===== Q1/Q2 {label}: {b['name'].nunique()} SNe with benchmark rows")
        for thr in (5, 10):
            n = b[b["PRED_SNR"] > thr].groupby("band").size()
            m = o[o["snr"] > thr].groupby("band").size()
            print(f"S/N>{thr}: outside {int(m.sum())} of {int(n.sum())} rows, {o[o.snr > thr].name.nunique()} SNe;",
                  {band: f"{int(m.get(band, 0))}/{int(n.get(band, 0))}" for band in BANDS})  # fmt: skip
            s = o[o["snr"] > thr]
            if len(s):
                print("  side:", s["side"].value_counts().to_dict())
                print("  days from edge (p10/50/90/max):", s["days"].quantile([.1, .5, .9, 1]).round(0).tolist())
                print("  cause:", s["cause"].value_counts().sort_index().to_dict())
                print("  own SFFT S/N >=3:", int((s.own_snr >= 3).sum()), " >=5:", int((s.own_snr >= 5).sum()))
        if len(o):
            top = o.groupby("name").agg(n5=("snr", "size"), n10=("snr", lambda s: int((s > 10).sum())),
                                        own3=("own_snr", lambda s: int((s >= 3).sum())), days=("days", "median"),
                                        side=("side", lambda s: s.value_counts().idxmax()),
                                        cause=("cause", lambda s: s.value_counts().idxmax()))  # fmt: skip
            print("most rows outside:\n", top.sort_values("n5", ascending=False).head(10).to_string())

    # ---- questions 3 and 4
    exposures = pd.read_csv(PILOT / "exposures_default.csv", usecols=["band", "field", "mjd_or_caldat_note"])
    exposures["mjd"] = exposures["mjd_or_caldat_note"].str.split("=").str[1].astype(float)
    exposure_mjd = {(f, b): g["mjd"].to_numpy() for (f, b), g in exposures.groupby(["field", "band"])}

    records, costs = [], []
    nightly = {name: curve.nightly_z() for name, curve in curves.items()}
    by_name = dict(tuple(bench.groupby("name")))
    for rule_name, rule in RULES.items():
        for name, curve in curves.items():
            new = rule(intervals[name], curve, *nightly[name])
            for record in dark_statistics(curve, new):
                t = exposure_mjd[field[name], record["band"]]
                record.update(rule=rule_name, name=name, cosmo=name in cosmology,
                              anchors=int((~in_intervals(t, new)).sum()), exposures=len(t))  # fmt: skip
                records.append(record)
            rows = by_name.get(name, bench.iloc[:0])
            out = rows[~in_intervals(rows["mjd"], new)]
            costs.append({"rule": rule_name, "name": name, "cosmo": name in cosmology,
                          "out5": int((out.PRED_SNR > 5).sum()), "out10": int((out.PRED_SNR > 10).sum()),
                          "out5_lit": int(((out.PRED_SNR > 5) & (out.own_snr >= 3)).sum())})  # fmt: skip
        print("done rule", rule_name, flush=True)
    stats, costs = pd.DataFrame(records), pd.DataFrame(costs)
    stats.to_parquet(args.out / "dark_light_by_rule.parquet", index=False)
    stats[stats["rule"] == "current"].to_csv(args.out / "dark_light_current.csv", index=False)

    print("\nSNe with an SFFT light curve with baseline:", len(curves), "of", len(intervals))
    for label, pick in (("cosmology list", True), ("other candidates", False)):
        now = stats[(stats["rule"] == "current") & (stats["cosmo"] == pick)]
        print(f"\n===== Q3 {label}: {now['name'].nunique()} SNe (any band beyond threshold)")
        for column in ("dark_s", "dark_s_infl", "edge_s", "edge_s_infl", "far_s", "far_s_infl"):
            g = now.groupby("name")[column]
            high, low = g.max(), g.min()
            print(f"  {column:12s} >3: {(high > 3).sum():4d}  >5: {(high > 5).sum():4d}   "
                  f"(null check <-3: {(low < -3).sum():4d}  <-5: {(low < -5).sum():4d})")  # fmt: skip
        flags = now.groupby("name")[["edge_s_infl", "far_s_infl", "dark_s_infl"]].max()
        lit = flags[flags["dark_s_infl"] > 3]
        print("  of the SNe with dark_s_infl>3: edge only", int(((lit.edge_s_infl > 3) & ~(lit.far_s_infl > 3)).sum()),
              " far only", int((~(lit.edge_s_infl > 3) & (lit.far_s_infl > 3)).sum()),
              " both", int(((lit.edge_s_infl > 3) & (lit.far_s_infl > 3)).sum()),
              " neither alone", int((~(lit.edge_s_infl > 3) & ~(lit.far_s_infl > 3)).sum()))  # fmt: skip
        ratio = (MMAG * now["dark_flux"] / now["peak"]).dropna()
        print("  dark mean / SFFT peak flux, mmag per (SN, band) p16/50/84/99:",
              ratio.quantile([.16, .5, .84, .99]).round(1).tolist(), "n", len(ratio))  # fmt: skip
        s = now.assign(mmag=MMAG * now["dark_flux"] / now["peak"])
        worst = s[s["dark_s_infl"] > 5].sort_values("mmag", ascending=False).drop_duplicates("name").head(10)
        print(worst[["name", "band", "dark_s_infl", "edge_s_infl", "far_s_infl", "mmag"]].round(1).to_string(index=False))

    print("\n===== Q4")
    table = []
    for rule_name in RULES:
        for pick, label in ((True, "cosmo"), (False, "other")):
            s = stats[(stats["rule"] == rule_name) & (stats["cosmo"] == pick)]
            c = costs[(costs["rule"] == rule_name) & (costs["cosmo"] == pick)]
            high = s.groupby("name")["dark_s_infl"].max()
            low = s.groupby("name")["dark_s_infl"].min()
            per_sn = s.groupby("name")["anchors"].min()
            frac = s["anchors"] / s["exposures"]
            mmag = (MMAG * s["dark_flux"] / s["peak"]).dropna()
            table.append({"rule": rule_name, "set": label, "anchor_frac_med": frac.median(),
                          **{f"anch_{b}_med": s[s.band == b]["anchors"].median() for b in BANDS},
                          "anch_p1": s["anchors"].quantile(.01), "anch_min": int(per_sn.min()),
                          "sne_lt5_anchor": int((per_sn < 5).sum()), "sne>3": int((high > 3).sum()),
                          "sne>5": int((high > 5).sum()), "sne<-3": int((low < -3).sum()),
                          "sne<-5": int((low < -5).sum()), "mmag_med": mmag.median(), "mmag_p84": mmag.quantile(.84),
                          "bench5_out": int(c.out5.sum()), "bench10_out": int(c.out10.sum()),
                          "bench5_out_lit": int(c.out5_lit.sum())})  # fmt: skip
    table = pd.DataFrame(table)
    table.to_csv(args.out / "rules.csv", index=False)
    for label in ("cosmo", "other"):
        print(f"\n--- {label}")
        print(table[table["set"] == label].drop(columns="set").round(2).to_string(index=False))


if __name__ == "__main__":
    main()

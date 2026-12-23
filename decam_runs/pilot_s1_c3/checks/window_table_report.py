"""What the new window rule changed in the pilot table, and a season-by-season look at three objects.

    python -s decam_runs/pilot_s1_c3/checks/window_table_report.py --before <the table built with the old rule>

Same limits as window_light.py: epoch keys, predicted DES S/N and the SFFT pipeline's own fluxes only.
"""

import argparse

import numpy as np
import pandas as pd
import window_light as W

from campari.decam import windows as wd

OBJECTS = ("1262899", "1810306", "1340125")


def date(mjd):
    return str(np.datetime64("1858-11-17") + np.timedelta64(int(np.floor(mjd)), "D"))


def span(intervals):
    return "  ".join(f"{date(a)}..{date(b)}" for a, b in intervals)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--before", required=True)
    parser.add_argument("--after", default=W.PILOT / "v2" / "windows_real.csv")
    args = parser.parse_args(argv)
    old = pd.read_csv(args.before, dtype={"name": str})
    new = pd.read_csv(args.after, dtype={"name": str})
    assert list(old["name"]) == list(new["name"]) and list(old["source"]) == list(new["source"])
    targets = pd.read_csv(W.PILOT / "targets_sn.csv", usecols=["name", "field", "in_cosmology_list"],
                          dtype={"name": str})  # fmt: skip
    cosmology = set(targets.loc[targets["in_cosmology_list"], "name"])
    field = dict(zip(targets["name"], targets["field"]))

    print("== changes by source (rows whose intervals differ)")
    changed = old["intervals"] != new["intervals"]
    print(pd.DataFrame({"kind": new.kind, "source": new.source, "changed": changed})
          .groupby(["kind", "source"]).changed.agg(["sum", "size"]).to_string())  # fmt: skip
    for kind in ("star", "blank"):
        m = new["kind"] == kind
        columns = ["name", "kind", "mjd_start", "mjd_end", "source", "intervals"]
        print(f"{kind} rows identical in the six old columns:", old.loc[m, columns].equals(new.loc[m, columns]))

    exposures = pd.read_csv(W.PILOT / "exposures_default.csv", usecols=["band", "field", "mjd_or_caldat_note"])
    exposures["mjd"] = exposures["mjd_or_caldat_note"].str.split("=").str[1].astype(float)
    mjd_of = {key: g["mjd"].to_numpy() for key, g in exposures.groupby(["field", "band"])}

    def days(intervals):  # MJD days of the pilot's 2013-08 to 2018-02 span inside the window
        return sum(max(0.0, min(b, 58178.0) - max(a, 56505.0)) for a, b in intervals)

    records, growth = [], []
    for o, n in zip(old.itertuples(index=False), new.itertuples(index=False)):
        if n.source != "pipeline":
            continue
        before, after = wd.parse_intervals(o.intervals), wd.parse_intervals(n.intervals)
        growth.append((n.name in cosmology, o.intervals != n.intervals, days(after) - days(before),
                       n.mjd_end - o.mjd_end, o.mjd_start - n.mjd_start, n.n_lit_seasons_freed))  # fmt: skip
        for band in W.BANDS:
            t = mjd_of[field[n.name], band]
            records.append((n.name, n.name in cosmology, band, int((~wd.in_intervals(t, before)).sum()),
                            int((~wd.in_intervals(t, after)).sum()), len(t)))  # fmt: skip
    growth = pd.DataFrame(growth, columns=["cosmo", "changed", "days", "end", "start", "freed"])
    print("\n== pipeline windows: how much they grew (days inside 2013-08..2018-02)")
    for pick, label in ((True, "cosmology"), (False, "other")):
        g = growth[growth.cosmo == pick]
        print(f"{label}: {int(g.changed.sum())} of {len(g)} changed; added days median {g.days.median():.0f}, "
              f"p90 {g.days.quantile(.9):.0f}, max {g.days.max():.0f}; latest end moved by median "
              f"{g.end.median():.0f} d; windows with a freed season {int((g.freed > 0).sum())} "
              f"({int(g.freed.sum())} seasons)")  # fmt: skip
    a = pd.DataFrame(records, columns=["name", "cosmo", "band", "before", "after", "all"])
    print("\n== anchor exposures per band, pipeline windows")
    for pick, label in ((True, "cosmology"), (False, "other")):
        g = a[a.cosmo == pick]
        t = g.groupby("band").agg(exposures_med=("all", "median"), before_med=("before", "median"),
                                  after_med=("after", "median"), before_worst=("before", "min"),
                                  after_worst=("after", "min"))  # fmt: skip
        print(label)
        print(t.astype(int).to_string())
        print(f"  anchor fraction median {np.median(g.before / g['all']):.2f} -> {np.median(g.after / g['all']):.2f}; "
              f"(SN, band) with fewer than 5 anchors: {int((g.after < 5).sum())}")  # fmt: skip

    print("\n== dark_light_flag")
    new["group"] = np.where(new["name"].isin(cosmology), "cosmology", "other")
    sn = new[new["kind"] == "sn"]
    t = sn.groupby(["group", "source"]).agg(n=("name", "size"), flagged=("dark_light_flag", "sum"),
                                            measured=("dark_light_S_max", "count"))  # fmt: skip
    print(t.to_string())
    print(sn[sn.group == "cosmology"].loc[lambda x: x.dark_light_flag,
          ["name", "source", "dark_light_S_max", "n_lit_seasons_freed"]].round(2).to_string(index=False))  # fmt: skip
    measured = sn[sn["dark_light_S_max"].notna()]
    print("null check: pipeline SNe whose most negative season S < -3 are not flagged by construction; see below")

    association = pd.read_parquet(W.VALIDATION / "raw_des_1516/measure/scoring/association.parquet",
                                  columns=["REQ", "SNID"])  # fmt: skip
    name_of = dict(zip(association["REQ"], association["SNID"].astype(str).str.strip()))
    pipeline = sn[sn["source"] == "pipeline"]
    curves = wd.read_points(wd.DEFAULT_POINTS, pipeline["name"], wd.DEFAULT_ASSOCIATION)
    low = {True: 0, False: 0}
    for r in pipeline.itertuples(index=False):
        if r.name in curves:
            found = wd.season_light(curves[r.name], wd.parse_intervals(r.intervals))
            low[r.name in cosmology] += any(s <= -3 for _, _, s in found)
    print(f"pipeline SNe with a dark season at S <= -3: cosmology {low[True]}, other {low[False]}; at S >= 3: "
          f"cosmology {int(measured[(measured.group == 'cosmology') & (measured.source == 'pipeline')].dark_light_flag.sum())}, "
          f"other {int(measured[(measured.group == 'other') & (measured.source == 'pipeline')].dark_light_flag.sum())}")

    # ---- the three objects
    boxes = {name: req for req, name in name_of.items() if name in OBJECTS}
    columns = ["SNID", "BATCH", "band", "MJD", "kind", "det", "scope", "HAS_BASELINE", "FLUX_OURS_BASESUB",
               "FLUXERR_OURS_BASESUB", "E_OURS", "BASELINE_OURS_ERR"]  # fmt: skip
    points = W.read(wd.DEFAULT_POINTS, columns, filters=[("SNID", "in", list(boxes.values()))])
    light = W.read(W.VALIDATION / "export_zp27.5/windows.parquet", ["SNID", "BATCH", "first", "last", "n_nights", "zmax"],
                   filters=[("SNID", "in", list(boxes.values()))])  # fmt: skip
    bench = W.read(W.VALIDATION / "des10_5yr_2013_2017_matched_epochs.parquet",
                   ["DES_SNID", "band", "MJD_des", "PRED_SNR", "REQ", "BATCH", "dir", "det"])  # fmt: skip
    bench["name"] = bench["DES_SNID"].astype(str).str.strip()
    for name in OBJECTS:
        row = new[new["name"] == name].iloc[0]
        after = wd.parse_intervals(row["intervals"])
        before = wd.parse_intervals(old.loc[old["name"] == name, "intervals"].iloc[0])
        print(f"\n===== {name} (cosmology list: {name in cosmology}; field {field[name]})")
        print("light nights found by the pipeline (batch, first, last, nights, zmax):")
        for r in light[light.SNID == boxes[name]].drop_duplicates(["first", "last"]).sort_values("first").itertuples():
            print(f"   {r.BATCH:8s} {date(r.first)} .. {date(r.last)}  n={r.n_nights}  zmax={r.zmax:.0f}")
        print("window before:", span(before))
        print("window after: ", span(after), f"| freed seasons {row['n_lit_seasons_freed']}, largest dark S "
              f"{row['dark_light_S_max']:.2f}, flag {row['dark_light_flag']}")  # fmt: skip
        p = points[(points.SNID == boxes[name]) & points.HAS_BASELINE & (points.E_OURS > 0)]
        p = p.assign(t=p.MJD.round(4)).sort_values("E_OURS").drop_duplicates(["band", "t"]).sort_values("MJD")
        p = p.assign(snr=p.FLUX_OURS_BASESUB / p.FLUXERR_OURS_BASESUB, season=[wd.season_of(m)[0] for m in p.MJD],
                     lit=wd.in_intervals(p.MJD, after))  # fmt: skip
        peak = p[p.lit].groupby("band").FLUX_OURS_BASESUB.quantile(.98)
        print("in-window 98th percentile flux by band:", peak.round(0).to_dict())
        for start, g in p.groupby("season"):
            dark = g[~g.lit]
            found = wd.season_light(dark, []) if len(dark) else []
            s = f"S={found[0][2]:.1f}" if found else "no dark epoch"
            flux = {b: round(float(np.average(x.FLUX_OURS_BASESUB, weights=1 / x.E_OURS**2)))
                    for b, x in dark.groupby("band")}  # fmt: skip
            state = "free" if not len(dark) else ("LIT" if found[0][2] >= 5 else "marginal" if found[0][2] >= 3 else "dark")
            high = dark[dark.snr.abs() > 5]
            print(f" season {date(start)[:4]}: {len(g)} epochs, {int(g.lit.sum())} in window, {len(dark)} dark; "
                  f"dark part: {state} {s}; mean dark flux {flux}; dark epochs with |S/N|>5: "
                  f"+{int((high.snr > 0).sum())} -{int((high.snr < 0).sum())}; in-window S/N>5: "
                  f"{int((g[g.lit].snr > 5).sum())}")  # fmt: skip
            if (high.snr > 0).sum() >= 3:
                top = high[high.snr > 0]
                month = pd.Series([date(m)[:7] for m in top.MJD]).value_counts().sort_index()
                print("      months of the positive ones:", month.to_dict())
                print("      by scope/det:", top.groupby(["scope", "det"]).size().to_dict(), "| bands:",
                      top.band.value_counts().to_dict(), "| flux median/max:", round(top.FLUX_OURS_BASESUB.median()),
                      round(top.FLUX_OURS_BASESUB.max()))  # fmt: skip
                print("      all dark epochs of this season by scope/det:", dark.groupby(["scope", "det"]).size().to_dict())
        b = bench[bench.name == name].drop_duplicates(["band", "dir", "det", "BATCH"])
        out = b[~wd.in_intervals(b.MJD_des, after) & (b.PRED_SNR > 5)]
        was = b[~wd.in_intervals(b.MJD_des, before) & (b.PRED_SNR > 5)]
        key = ["SNID", "BATCH", "band", "det"]
        own = out.rename(columns={"REQ": "SNID", "MJD_des": "MJD"})
        own = pd.merge_asof(own.sort_values("MJD"), p[[*key, "MJD", "snr"]].sort_values("MJD"), on="MJD", by=key,
                            tolerance=1e-2, direction="nearest")  # fmt: skip
        print(f"benchmark rows at predicted S/N>5 outside the window: {len(was)} before, {len(out)} after; of those "
              f"left, SFFT own S/N>=3: {int((own.snr >= 3).sum())}, median own S/N {own.snr.median():.1f}; dates "
              f"{date(out.MJD_des.min()) if len(out) else '-'} .. {date(out.MJD_des.max()) if len(out) else '-'}")

    episodes(new, cosmology, curves)
    nights_of_interest(points, boxes)


def lit_episode(nights, z, z_min=5.0, n_min=3, days=30):
    """Whether ``n_min`` nights with z beyond ``z_min`` (negative ``z_min`` for the null) lie within ``days``."""
    high = np.sort(nights[z > z_min] if z_min > 0 else nights[z < z_min])
    return len(high) >= n_min and bool(np.any(high[n_min - 1 :] - high[: len(high) - n_min + 1] <= days))


def episodes(new, cosmology, curves):
    """Short lit stretches that a season mean dilutes: band-combined nightly S/N in the epochs still dark."""
    counts = []
    for r in new[(new["kind"] == "sn") & (new["source"] == "pipeline")].itertuples(index=False):
        if r.name not in curves:
            continue
        rows = curves[r.name]
        rows = rows[~wd.in_intervals(rows["MJD"], wd.parse_intervals(r.intervals))]
        if rows.empty:
            continue
        rows = rows.assign(night=np.floor(rows["MJD"] - 0.5).astype(int),
                           FLUXERR_OURS_BASESUB=np.hypot(rows["E_OURS"], rows["BASELINE_OURS_ERR"].fillna(0)))  # fmt: skip
        nights, z = W.Curve(rows).nightly_z()
        for n_min in (2, 3):
            counts.append((r.name, r.name in cosmology, n_min, lit_episode(nights, z, 5.0, n_min),
                           lit_episode(nights, z, -5.0, n_min)))  # fmt: skip
    t = pd.DataFrame(counts, columns=["name", "cosmo", "n_min", "lit", "null"])
    print("\n== pipeline SNe with a short lit stretch left dark (nights of band-combined S/N>5 within 30 d)")
    print(t.groupby(["cosmo", "n_min"])[["lit", "null"]].sum().to_string())
    print("cosmology, 3 nights:", sorted(t[t.cosmo & (t.n_min == 3) & t.lit]["name"]))
    print("cosmology, 2 nights:", sorted(t[t.cosmo & (t.n_min == 2) & t.lit]["name"]))


def nights_of_interest(points, boxes):
    for name, first, last in (("1810306", "2017-08-01", "2017-10-15"), ("1340125", "2015-12-08", "2015-12-11"),
                              ("1340125", "2016-08-01", "2016-10-01")):  # fmt: skip
        p = points[(points.SNID == boxes[name]) & points.HAS_BASELINE]
        d = pd.Series([date(m) for m in p.MJD], index=p.index)
        q = p[(d >= first) & (d <= last)].sort_values("MJD")
        q = q.assign(date=d.loc[q.index], snr=q.FLUX_OURS_BASESUB / q.FLUXERR_OURS_BASESUB)
        print(f"\n{name} {first}..{last}: SFFT epochs with |S/N|>3")
        print(q[q.snr.abs() > 3][["date", "band", "kind", "scope", "det", "BATCH", "FLUX_OURS_BASESUB",
                                  "FLUXERR_OURS_BASESUB", "snr"]].round(1).to_string(index=False))  # fmt: skip
        print(f"  of {len(q)} epochs in the range")


if __name__ == "__main__":
    main()

"""Follow-up to window_light.py: stacked light against distance from the window, the objects with light far from
their window, the season rule, and the supernovae with pseudo-season windows.

    python -s decam_runs/pilot_s1_c3/checks/window_followup.py

Same inputs and same limits: epoch keys, predicted S/N and the SFFT pipeline's own fluxes only.
"""

import numpy as np
import pandas as pd
import window_light as W

from campari.decam.windows import in_intervals, parse_intervals

BINS = [(0, 50), (50, 100), (100, 200), (200, 400), (400, 5000)]


def load():
    windows = pd.read_csv(W.PILOT / "v2" / "windows_real.csv", dtype={"name": str})
    sn = windows[windows["kind"] == "sn"]
    targets = pd.read_csv(W.PILOT / "targets_sn.csv", usecols=["name", "field", "in_cosmology_list"],
                          dtype={"name": str})  # fmt: skip
    association = pd.read_parquet(W.VALIDATION / "raw_des_1516/measure/scoring/association.parquet",
                                  columns=["REQ", "SNID"])  # fmt: skip
    name_of = dict(zip(association["REQ"], association["SNID"].astype(str).str.strip()))
    boxes = sorted(req for req, name in name_of.items() if name in set(sn["name"]))
    columns = ["SNID", "BATCH", "band", "MJD", "night", "dir", "det", "HAS_BASELINE", "FLUX_OURS_BASESUB",
               "FLUXERR_OURS_BASESUB", "E_OURS", "BASELINE_OURS_ERR"]  # fmt: skip
    points = W.read(W.VALIDATION / "export_zp27.5/points.parquet", columns, filters=[("SNID", "in", boxes)])
    points["name"] = points["SNID"].map(name_of)
    usable = points["HAS_BASELINE"] & np.isfinite(points["FLUX_OURS_BASESUB"]) & (points["E_OURS"] > 0)
    good = points[usable].assign(t=lambda d: d["MJD"].round(4)).sort_values("E_OURS", kind="stable")
    good = good.drop_duplicates(["name", "band", "t"]).sort_values(["name", "MJD"], kind="stable")
    curves = {name: W.Curve(rows) for name, rows in good.groupby("name")}
    bench = W.read(W.VALIDATION / "des10_5yr_2013_2017_matched_epochs.parquet",
                   ["DES_SNID", "band", "dir", "det", "BATCH", "MJD_des", "PRED_SNR"])  # fmt: skip
    bench["name"] = bench["DES_SNID"].astype(str).str.strip()
    bench = bench[bench["name"].isin(set(sn["name"]))].drop_duplicates(["name", "band", "dir", "det", "BATCH"])
    cosmology = set(targets.loc[targets["in_cosmology_list"], "name"])
    return sn, cosmology, curves, bench


def stack(curves, intervals, names):
    """Per (side, days beyond the window) the mean over (SN, band) of the SFFT flux in units of the SN's peak."""
    records = []
    for name in names:
        c = curves.get(name)
        if c is None:
            continue
        iv = intervals[name]
        inside = in_intervals(c.mjd, iv)
        for band in W.BANDS:
            use = c.band == band
            bright = use & inside & (c.flux > 5 * c.total)
            if bright.sum() < 3:
                continue
            peak = c.flux[bright].max()
            for side in ("before", "after"):
                distance = np.full(len(c.mjd), np.inf)
                for lo, hi in iv:
                    d = lo - c.mjd if side == "before" else c.mjd - hi
                    distance = np.where((d > 0) & (d < distance), d, distance)
                for a, b in BINS:
                    mask = use & ~inside & (distance > a) & (distance <= b)
                    if mask.any():
                        mean, err, chi2 = c.measure(mask)
                        records.append((side, f"{a}-{b}", a, name, W.MMAG * mean / peak,
                                        W.MMAG * err * np.sqrt(max(chi2, 1.0)) / peak))  # fmt: skip
    t = pd.DataFrame(records, columns=["side", "days", "start", "name", "mmag", "err"])
    rng = np.random.default_rng(1)
    out = []
    for (side, start, days), g in t.groupby(["side", "start", "days"]):
        values, names_ = g["mmag"].to_numpy(), pd.factorize(g["name"])[0]
        members = [np.flatnonzero(names_ == k) for k in range(names_.max() + 1)]
        boots = [np.median(values[np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])])
                 for _ in range(400)]  # fmt: skip
        out.append({"side": side, "days": days, "sne": len(members), "median_mmag": np.median(values),
                    "median_err": np.std(boots, ddof=1)})  # fmt: skip
    return pd.DataFrame(out)


def main():
    sn, cosmology, curves, bench = load()
    pipeline = sn[sn["source"] == "pipeline"]
    intervals = {r.name: parse_intervals(r.intervals) for r in sn[["name", "intervals"]].itertuples(index=False)}
    for label, names in (("cosmology list", [n for n in pipeline["name"] if n in cosmology]),
                         ("other candidates", [n for n in pipeline["name"] if n not in cosmology])):
        print(f"\n== dark flux / peak by distance beyond the current window, {label}")
        print(stack(curves, intervals, names).round(2).to_string(index=False))

    outside = pd.read_csv(W.OUT / "benchmark_rows_outside.csv", dtype={"name": str})
    print("\n== benchmark rows outside at S/N>5 with no SFFT light at or around them")
    for pick, label in ((True, "cosmology"), (False, "other")):
        o = outside[(outside["cosmo"] == pick) & (outside["cause"] == "no SFFT light at the row or around it")]
        print(label, len(o), "mean own S/N", round(float(o["own_snr"].mean()), 2), "median",
              round(float(o["own_snr"].median()), 2), "fraction negative", round(float((o["own_snr"] < 0).mean()), 2),
              "mean S of dark neighbourhood", round(float(o["near_dark_s"].mean()), 2),
              "predicted S/N median", round(float(o["snr"].median()), 1))  # fmt: skip

    print("\n== seasons of the two cosmology objects with light far from their window (SFFT mean flux / error)")
    for name in ("1262899", "1810306"):
        c = curves[name]
        print(name, "windows", [(round(a), round(b)) for a, b in intervals[name]])
        start = W.season_bounds(c.mjd.min())[0]
        while start <= c.mjd.max():
            end = W.season_bounds(start + 1)[1]
            season = (c.mjd >= start) & (c.mjd <= end)
            values = []
            for band in W.BANDS:
                m = season & (c.band == band) & ~in_intervals(c.mjd, intervals[name])
                mean, err, chi2 = c.measure(m)
                inside = season & (c.band == band) & in_intervals(c.mjd, intervals[name])
                values.append("-" if not m.any() else
                              f"{band}: n={m.sum()} flux={mean:.0f} S={mean / err:.1f} S_infl="
                              f"{mean / err / np.sqrt(max(chi2, 1)):.1f} max night S={np.max(c.flux[m] / c.total[m]):.0f}"
                              f" (in-window max S={np.max(c.flux[inside] / c.total[inside]) if inside.any() else 0:.0f})")
            print(f"  season from {start:.0f}:", "; ".join(values))
            start = end + 1e-3

    print("\n== season rule: how many windows change, anchors, rows recovered")
    exposures = pd.read_csv(W.PILOT / "exposures_default.csv", usecols=["band", "field", "mjd_or_caldat_note"])
    exposures["mjd"] = exposures["mjd_or_caldat_note"].str.split("=").str[1].astype(float)
    field = dict(pd.read_csv(W.PILOT / "targets_sn.csv", usecols=["name", "field"], dtype=str).to_numpy())
    total = {f: g["mjd"].to_numpy() for f, g in exposures.groupby("field")}
    for threshold in (3.0, 5.0):
        rule = W.rule_free_seasons(threshold)
        rows = []
        for name in pipeline["name"]:
            if name not in curves:
                continue
            new = rule(intervals[name], curves[name], None, None)
            t = total[field[name]]
            lost = int(in_intervals(t, new).sum() - in_intervals(t, intervals[name]).sum())
            b = bench[(bench["name"] == name)]
            gone = ~in_intervals(b["MJD_des"], intervals[name]) & (b["PRED_SNR"] > 5)
            back = int((gone & in_intervals(b["MJD_des"], new)).sum())
            rows.append((name in cosmology, name, lost > 0 or new != intervals[name], lost, back))
        r = pd.DataFrame(rows, columns=["cosmo", "name", "changed", "lost", "rows_back"])
        for pick, label in ((True, "cosmology"), (False, "other")):
            x = r[(r["cosmo"] == pick) & r["changed"]]
            print(f">{threshold:g} {label}: windows changed {len(x)} of {(r['cosmo'] == pick).sum()}; exposures (all "
                  f"bands) moved from anchor to free: median {x['lost'].median():.0f}, max {x['lost'].max()}; S/N>5 "
                  f"benchmark rows recovered {x['rows_back'].sum()}")  # fmt: skip
            if pick:
                print("   ", x.sort_values("lost", ascending=False)[["name", "lost", "rows_back"]].head(12)
                      .to_string(index=False))  # fmt: skip

    print("\n== recommended rule and its parts: cost and remaining light")
    rules = {"current": W.rule_pad(0, 0), "post 300": W.rule_pad(0, 100),
             "post 300 + lit seasons >3": W.chain(W.rule_pad(0, 100), W.rule_free_seasons(3.0)),
             "lit seasons >3": W.rule_free_seasons(3.0)}
    by_name = dict(tuple(bench.groupby("name")))
    mjd_of = {key: g["mjd"].to_numpy() for key, g in exposures.groupby(["field", "band"])}
    rng = np.random.default_rng(2)
    for label, rule in rules.items():
        stats, out5 = [], {True: 0, False: 0}
        new_intervals = {}
        for name in pipeline["name"]:
            if name not in curves:
                continue
            new = new_intervals[name] = rule(intervals[name], curves[name], None, None)
            for record in W.dark_statistics(curves[name], new):
                t = mjd_of[field[name], record["band"]]
                record.update(name=name, cosmo=name in cosmology, anchors=int((~in_intervals(t, new)).sum()),
                              frac=float((~in_intervals(t, new)).mean()))  # fmt: skip
                stats.append(record)
            b = by_name.get(name, bench.iloc[:0])
            out5[name in cosmology] += int((~in_intervals(b["MJD_des"], new) & (b["PRED_SNR"] > 5)).sum())
        stats = pd.DataFrame(stats)
        for pick, group in ((True, "cosmology"), (False, "other")):
            x = stats[stats["cosmo"] == pick]
            high, low = x.groupby("name")["dark_s_infl"].max(), x.groupby("name")["dark_s_infl"].min()
            ratio = (W.MMAG * x["dark_flux"] / x["peak"]).dropna().to_numpy()
            boot = np.std([np.median(rng.choice(ratio, len(ratio))) for _ in range(400)], ddof=1)
            anchors = x.groupby("band")["anchors"]
            print(f"  {label:27s} {group:9s} anchor fraction median {x['frac'].median():.2f}; anchors per band median "
                  f"{ {k: int(v) for k, v in anchors.median().items()} } worst {int(x['anchors'].min())}; SNe dark >3: "
                  f"{int((high > 3).sum())} <-3: {int((low < -3).sum())}; dark/peak median {np.median(ratio):.2f} +- "
                  f"{boot:.2f} mmag; S/N>5 rows outside {out5[pick]}")  # fmt: skip
        if label.startswith("post 300 +"):
            for group, names in (("cosmology", [n for n in new_intervals if n in cosmology]),):
                print(f"  dark flux / peak beyond the new window, {group}")
                print(stack(curves, new_intervals, names).round(2).to_string(index=False))

    print("\n== supernovae without a pipeline window (pseudo-season windows)")
    for r in sn[sn["source"] != "pipeline"].itertuples(index=False):
        if r.name not in cosmology:
            continue
        b = bench[bench["name"] == r.name]
        inside = in_intervals(b["MJD_des"], intervals[r.name])
        print(f"  cosmology {r.name} {r.source}: SFFT curve {'yes' if r.name in curves else 'no'}; benchmark rows "
              f"{len(b)}; S/N>5 inside {int(((b.PRED_SNR > 5) & inside).sum())} outside "
              f"{int(((b.PRED_SNR > 5) & ~inside).sum())}")  # fmt: skip
    other = sn[(sn["source"] != "pipeline") & ~sn["name"].isin(cosmology)]
    b = bench[bench["name"].isin(set(other["name"]))]
    inside = np.zeros(len(b), bool)
    for name, index in b.groupby("name").indices.items():
        inside[index] = in_intervals(b["MJD_des"].to_numpy()[index], intervals[name])
    high = b["PRED_SNR"].to_numpy() > 5
    print(f"  other candidates: {len(other)} SNe, {b['name'].nunique()} with benchmark rows; S/N>5 rows inside "
          f"{int((high & inside).sum())} outside {int((high & ~inside).sum())} in {b[high & ~inside]['name'].nunique()} SNe")


if __name__ == "__main__":
    main()

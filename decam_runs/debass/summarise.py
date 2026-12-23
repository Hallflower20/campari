#!/usr/bin/env python
"""Anchor statistics per supernova and band from pairs.csv.gz: writes anchors.csv and prints the distributions.

    $E/bin/python -s summarise.py

An exposure is usable if the supernova is at least 33 px from the CCD edge (staging drops partial 65 px stamps), not on
the excluded detector S7, and exposed for at least 5 s. Anchors are usable exposures outside the light window. `teff`
is the archive table's effective exposure time (depth squared: sky, seeing and transparency), in seconds.
"""

import pathlib

import numpy as np
import pandas as pd

OUT = pathlib.Path(__file__).resolve().parent
BANDS = list("griz")
EDGE = 33.0
pd.set_option("display.width", 200, "display.max_columns", 40)


def quantiles(values, qs=(0.05, 0.25, 0.5, 0.75, 0.95)):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    return " ".join(f"{x:9.3g}" for x in np.quantile(v, qs)) + f"  n={len(v)}" if len(v) else "none"


def main():
    pairs = pd.read_csv(OUT / "pairs.csv.gz", dtype={"proposal": str})
    targets = pd.read_csv(OUT / "targets_sn.csv")
    windows = pd.read_csv(OUT / "windows_sn.csv").set_index("name")
    pairs = pairs[pairs["name"].isin(windows.index)]
    pairs["in_window"] = pairs["in_window"].astype(str) == "True"
    pairs["usable"] = (pairs["edge_px"] >= EDGE) & (pairs["det"] != "S7") & (pairs["exptime"] >= 5)
    pairs["science"] = pairs["sfft_role"].str.contains("science")
    pairs["template"] = pairs["sfft_role"].str.contains("template")
    print(f"pairs {len(pairs)}, usable {pairs['usable'].sum()}; lost to edge {(pairs['edge_px'] < EDGE).sum()}, "
          f"S7 {(pairs['det'] == 'S7').sum()}, shorter than 5 s {(pairs['exptime'] < 5).sum()}")
    pairs["start"], pairs["end"] = pairs["name"].map(windows["mjd_start"]), pairs["name"].map(windows["mjd_end"])

    rows = []
    for (name, band), g in pairs[pairs["usable"]].groupby(["name", "band"]):
        sn, an = g[g["in_window"]], g[~g["in_window"]]
        tpl = g[g["template"]]
        rows.append(dict(
            name=name, band=band, n_in=len(sn), n_in_sfft=int(sn["science"].sum()),
            nights_in=np.floor(sn["mjd"] - 0.5).nunique(), n_anchor=len(an),
            nights_anchor=np.floor(an["mjd"] - 0.5).nunique(), n_before=int((an["mjd"] < an["start"]).sum()),
            n_after=int((an["mjd"] > an["end"]).sum()), n_template=len(tpl), teff_template=tpl["teff"].sum(),
            exptime_in=sn["exptime"].median(), exptime_anchor=an["exptime"].median(), teff_in=sn["teff"].median(),
            teff_anchor=an["teff"].median(), teff_anchor_sum=an["teff"].sum(), fwhm_in=sn["FWHM"].median(),
            fwhm_anchor=an["FWHM"].median(), fwhm_anchor_min=an["FWHM"].min(),
            span_yr=(an["mjd"].max() - an["mjd"].min()) / 365.25 if len(an) else np.nan,
            gap_d=np.minimum((an["start"] - an["mjd"]).abs(), (an["mjd"] - an["end"]).abs()).min() if len(an) else np.nan,
            in_window_not_sfft=int((~sn["science"]).sum())))
    t = pd.DataFrame(rows)
    full = pd.MultiIndex.from_product([windows.index, BANDS], names=["name", "band"])
    t = t.set_index(["name", "band"]).reindex(full).reset_index()
    counts = [c for c in t if c.startswith(("n_", "nights_"))] + ["in_window_not_sfft"]
    t[counts] = t[counts].fillna(0).astype(int)
    t["noise_inflation"] = np.sqrt(1 + t["teff_in"] / t["teff_anchor_sum"].where(t["teff_anchor_sum"] > 0))
    t.round(3).to_csv(OUT / "anchors.csv", index=False)

    live = t[t["n_in_sfft"] > 0]
    print(f"\n(SN, band) with SFFT science exposures in the window: {len(live)}; SNe {live['name'].nunique()}")
    print("quantiles 5 25 50 75 95")
    for col in ("n_in", "nights_in", "n_anchor", "nights_anchor", "n_before", "n_after", "n_template", "exptime_in",
                "exptime_anchor", "teff_in", "teff_anchor", "teff_anchor_sum", "teff_template", "fwhm_in", "fwhm_anchor",
                "fwhm_anchor_min", "span_yr", "gap_d", "noise_inflation"):
        print(f"{col:16s}", "  ".join(f"{b}: {quantiles(live.loc[live['band'] == b, col], (0.1, 0.5, 0.9))}" for b in BANDS))
    print("\nSNe (of those with science exposures in the band) by number of anchor exposures")
    table = []
    for b in BANDS:
        n = live.loc[live["band"] == b, "n_anchor"]
        table.append(dict(band=b, sne=len(n), none=(n == 0).sum(), one_two=((n > 0) & (n < 3)).sum(),
                          ge3=(n >= 3).sum(), ge5=(n >= 5).sum(), ge10=(n >= 10).sum()))
    print(pd.DataFrame(table).to_string(index=False))
    worst = live.groupby("name")["n_anchor"].min()
    print("weakest band per SN: none", (worst == 0).sum(), " <3", (worst < 3).sum(), " >=3", (worst >= 3).sum(),
          " >=5", (worst >= 5).sum(), " >=10", (worst >= 10).sum(), " all bands none",
          (live.groupby("name")["n_anchor"].max() == 0).sum())
    print("no anchors:", live[live["n_anchor"] == 0].groupby("name")["band"].agg("".join).to_dict())
    x = live.assign(rel=live["teff_anchor_sum"] / live["teff_in"], tpl=live["teff_template"] / live["teff_in"])
    print("sum anchor teff / median science teff:", quantiles(x["rel"]), "  <1:", (x["rel"] < 1).mean().round(3),
          " <3:", (x["rel"] < 3).mean().round(3))
    print("sum template teff / median science teff:", quantiles(x["tpl"]))
    print("anchor FWHM worse than the science median by >10%:", (x["fwhm_anchor"] > 1.1 * x["fwhm_in"]).mean().round(3))
    ratio = (x["n_anchor"] / x["n_template"].replace(0, np.nan))
    print("anchors / SFFT template exposures:", quantiles(ratio), " template==0:", (x["n_template"] == 0).sum())
    print("templates exist but anchors 0:", ((x["n_template"] > 0) & (x["n_anchor"] == 0)).sum())
    print("in-window exposures the SFFT did not use:", int(t["in_window_not_sfft"].sum()), "of", int(t["n_in"].sum()))
    a = pairs[pairs["usable"]]
    print("\nexposure time, seconds: share of usable exposures")
    cuts = [0, 14, 16, 31, 61, 101, 201, 2000]
    print(pd.crosstab(pd.cut(a["exptime"], cuts), a["in_window"].map({True: "in", False: "anchor"}), normalize="columns").round(3))
    print("anchors by proposal:", a[~a["in_window"]]["proposal"].value_counts().head(12).to_dict())
    ok = a[a["SKYSIGMA"].notna() & a["MAGZERO"].notna() & (a["teff"] > 0)]
    info = -2.5 * np.log10((ok["SKYSIGMA"] * ok["FWHM"] * 10 ** (-0.4 * ok["MAGZERO"])) ** 2) / 2
    slope = np.polyfit(1.25 * np.log10(ok["teff"]), info, 1)[0]
    print(f"check of teff against sky noise, seeing and zeropoint ({len(ok)} rows): slope {slope:.2f} (1 expected)")


if __name__ == "__main__":
    main()

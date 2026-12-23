#!/usr/bin/env python
"""First numbers of a rehearsal (rehearse.py): fakes against truth by surface brightness, blanks, stars at 15 s.

    rehearse_report.py [fit directory name, default fits] ...

A quick look that needs few objects; the gates are the reference. Reads stars, blanks and fakes only.
"""

import pathlib
import sys

import numpy as np
import pandas as pd

from campari.decam import fakes as fk

OUT = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass/rehearsal")
MMAG = 2500 / np.log(10)


def nmad(v):
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def main():
    targets = pd.read_csv(OUT / "targets.csv", dtype={"name": str})
    names = targets.loc[targets["kind"].isin(["star", "blank", "fake"]), ["name", "kind"]]
    plan = fk.read_plan(OUT / "fakes").table
    truth = pd.concat([pd.read_parquet(p) for p in sorted((OUT / "shards/fakes").glob("faketruth_*.parquet"))])
    exptime = pd.read_csv(OUT / "staging.csv").drop_duplicates("expnum").set_index("expnum")["exptime"]
    for directory in sys.argv[1:] or ["fits"]:
        rows = []
        for t in names.itertuples():
            for path in (OUT / directory).glob(f"{t.name}_[griz].parquet"):
                rows.append(pd.read_parquet(path).assign(name=t.name, kind=t.kind))
        d = pd.concat(rows, ignore_index=True)
        d = d[d["IN_WINDOW"] & np.isfinite(d["FLUXCALERR"]) & (d["FLUX_FLAG"] <= 0) & (d["FLUXCALERR"] > 0)]
        if "USED" in d:
            d = d[d["USED"] != False]                                                      # noqa: E712
        d["exptime"] = d["EXPNUM"].map(exptime)
        print(f"\n=== {directory}")

        f = d[d["kind"] == "fake"].merge(truth[["name", "expnum", "ccdnum", "status", "fluxcal", "host_sb_mag", "inject"]],
                                        left_on=["name", "EXPNUM", "CCDNUM"], right_on=["name", "expnum", "ccdnum"])
        f = f.merge(plan[["name", "position", "sb_model"]], on="name")
        f["sb"] = f.groupby(["name", "band"])["host_sb_mag"].transform("median")
        f["pull"] = (f["FLUXCAL"] - f["fluxcal"]) / f["FLUXCALERR"]
        ok = f["status"].isin(["injected", "zero_flux"])
        lit = f[(f["status"] == "injected") & (f["fluxcal"] > 20 * f["FLUXCALERR"])]
        cuts = [0, 20, 21, 22, 23, 24, 40]

        def table(rows, by):
            out = []
            for key, g in rows.groupby(by, observed=True):
                w = (g["fluxcal"] / g["FLUXCALERR"]) ** 2
                ratio = g["FLUXCAL"] / g["fluxcal"] - 1
                out.append(dict(bin=key, epochs=len(g), fakes=g["name"].nunique(), median_mmag=MMAG * ratio.median(),
                                weighted_mmag=MMAG * np.average(ratio, weights=w), nmad_mmag=MMAG * nmad(ratio),
                                pull_nmad=nmad(g["pull"]), pull_rms=g["pull"].std()))
            return pd.DataFrame(out).round(2).to_string(index=False)

        print("lit fakes, S/N > 20 by truth, against measured surface brightness (mag/arcsec2)")
        print(table(lit, pd.cut(lit["sb"].fillna(39), cuts)))
        print("by position")
        print(table(lit, "position"))
        print("by injection")
        print(table(lit, "inject"))
        dark = f[ok & (f["status"] == "zero_flux")]
        print("zero-flux epochs of fakes: pull against surface brightness")
        print(dark.groupby(pd.cut(dark["sb"].fillna(39), cuts), observed=True)["pull"].agg(
            ["size", "mean", "std", nmad]).round(2).to_string())
        b = d[d["kind"] == "blank"]
        pull = b["FLUXCAL"] / b["FLUXCALERR"]
        print("blank sky: pull", pull.groupby(b["band"]).agg(["size", "mean", "std", nmad]).round(2).to_string())
        s = d[(d["kind"] == "star") & (d["exptime"].between(14, 16))].copy()
        s["n"] = s.groupby(["name", "band"])["FLUXCAL"].transform("size")
        s = s[s["n"] >= 4]
        middle = s.groupby(["name", "band"])["FLUXCAL"].transform("median")
        s["mmag"] = -MMAG * (s["FLUXCAL"] / middle - 1)
        s["mag"], s["expected"] = 27.5 - 2.5 * np.log10(middle), MMAG * s["FLUXCALERR"] / middle
        s["mag_bin"] = pd.cut(s["mag"], [14, 17, 18, 19, 20, 22])
        print("stars in 15 s exposures: scatter about each star's median, mmag")
        print(s.groupby(["mag_bin", "band"], observed=True).agg(
            epochs=("mmag", "size"), stars=("name", "nunique"), nmad=("mmag", nmad), rms=("mmag", "std"),
            expected=("expected", "median")).round(1).to_string())


if __name__ == "__main__":
    main()

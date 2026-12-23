"""The final pilot window table: what differs from the pipeline's windows, the diagnostic flags, the benchmark rows
left outside, and whether two objects' lit epochs are part of the difference-imaging baseline.

    python -s decam_runs/pilot_s1_c3/checks/window_final_report.py

Same limits as window_light.py: epoch keys, predicted DES S/N and the SFFT pipeline's own fluxes only.
"""

import numpy as np
import pandas as pd
import window_light as W

from campari.decam import scoring
from campari.decam import windows as wd

FLAGS = ["coherent_dark_light", "dark_light_flag", "coherent_dark_dip"]
NAMED = ("1262899", "1810306", "1340125", "1812092")


def day(mjd):
    return str(np.datetime64("1858-11-17") + np.timedelta64(int(np.floor(mjd)), "D"))


def main():
    table = pd.read_csv(W.PILOT / "v2" / "windows_real.csv", dtype={"name": str})
    targets = pd.read_csv(W.PILOT / "targets_sn.csv", usecols=["name", "in_cosmology_list"], dtype={"name": str})
    cosmology = set(targets.loc[targets["in_cosmology_list"], "name"])
    sn = table[table["kind"] == "sn"].assign(group=lambda t: np.where(t["name"].isin(cosmology), "cosmology", "other"))
    pipeline = sn[sn["source"] == "pipeline"]

    # the pipeline's own windows, and those moved by hand: hi + 100 d, then merged
    own = wd.light_intervals(pad_before=60, pad_after=200)
    moved = {n: wd.merge_intervals([a for a, _ in iv], [b + 100 for _, b in iv]) for n, iv in own.items()}
    same = sum(wd.parse_intervals(r.intervals) == moved[r.name] for r in pipeline.itertuples(index=False))
    print(f"pipeline windows equal to the pipeline's own with +100 d at the end and merged: {same} of {len(pipeline)}; "
          f"seasons freed: {int(table['n_lit_seasons_freed'].sum())}")  # fmt: skip

    print("\n== flags: supernovae flagged, by group and source")
    print(sn.groupby(["group", "source"])[FLAGS].sum().assign(n=sn.groupby(["group", "source"]).size()).to_string())
    print("\n== by group")
    print(sn.groupby("group")[FLAGS].sum().assign(n=sn.groupby("group").size()).to_string())
    excluded = scoring.excluded_targets(W.PILOT / "v2" / "windows_real.csv")
    group = dict(zip(sn["name"], sn["group"]))
    print("left out by the scorer:", pd.Series([group[n] for n in excluded]).value_counts().to_dict())
    print("\n== cosmology supernovae left out")
    rows = sn.set_index("name")
    for name, reasons in excluded.items():
        if name in cosmology:
            r = rows.loc[name]
            print(f"  {name} {reasons}: S_max {r.dark_light_S_max:.2f}; light {r.n_coherent_light_nights} nights "
                  f"{r.coherent_light_range}; dip {r.n_coherent_dip_nights} nights {r.coherent_dip_range}")  # fmt: skip
    print("cosmology with a dip (null) but not otherwise flagged:",
          sorted(set(sn[(sn.group == "cosmology") & sn.coherent_dark_dip]["name"]) - set(excluded)))  # fmt: skip

    bench = W.read(W.VALIDATION / "des10_5yr_2013_2017_matched_epochs.parquet",
                   ["DES_SNID", "band", "MJD_des", "PRED_SNR", "dir", "det", "BATCH"])  # fmt: skip
    bench["name"] = bench["DES_SNID"].astype(str).str.strip()
    bench = bench[bench["name"].isin(set(sn["name"]))].drop_duplicates(["name", "band", "dir", "det", "BATCH"])
    inside = np.zeros(len(bench), bool)
    for name, index in bench.groupby("name").indices.items():
        inside[index] = wd.in_intervals(bench["MJD_des"].to_numpy()[index], wd.parse_intervals(rows.intervals[name]))
    bench["inside"] = inside
    print("\n== benchmark rows outside the window")
    for label, keep in (("cosmology, all", bench.name.isin(cosmology)),
                        ("cosmology, unflagged", bench.name.isin(cosmology) & ~bench.name.isin(excluded)),
                        ("other, unflagged", ~bench.name.isin(cosmology) & ~bench.name.isin(excluded))):  # fmt: skip
        for thr in (5, 10):
            b = bench[keep & (bench.PRED_SNR > thr)]
            out = b[~b.inside]
            print(f"  {label:22s} S/N>{thr}: {len(out)} of {len(b)} in {out.name.nunique()} SNe",
                  out.name.value_counts().to_dict() if label.startswith("cosmology") else "")  # fmt: skip

    print("\n== the four objects")
    for name in NAMED:
        r = rows.loc[name]
        print(f"  {name}: excluded for [{excluded.get(name, 'nothing')}]; S_max {r.dark_light_S_max:.2f}; light "
              f"{r.n_coherent_light_nights} nights {r.coherent_light_range}; dip {r.n_coherent_dip_nights} nights "
              f"{r.coherent_dip_range}")  # fmt: skip

    # ---- is the lit light part of the difference-imaging baseline?
    association = pd.read_parquet(W.VALIDATION / "raw_des_1516/measure/scoring/association.parquet",
                                  columns=["REQ", "SNID"])  # fmt: skip
    box = {str(s).strip(): req for req, s in zip(association["REQ"], association["SNID"])}
    columns = ["SNID", "BATCH", "band", "MJD", "scope", "det", "HAS_BASELINE", "IN_BASELINE", "DARK_SOURCE",
               "FLUX_OURS_BASESUB", "FLUXERR_OURS_BASESUB", "BASELINE_OURS", "N_BL", "ROLE"]  # fmt: skip
    points = W.read(W.VALIDATION / "export_zp27.5/points.parquet", columns,
                    filters=[("SNID", "in", [box["1810306"], box["1262899"]])])  # fmt: skip
    cases = {"1810306": [("2017 event", "2017-08-15", "2017-10-01")],
             "1262899": [("2013-14", "2013-07-01", "2014-07-01"), ("2014-15", "2014-07-01", "2015-07-01"),
                         ("2015-16", "2015-07-01", "2016-07-01"), ("Dec 16-Feb 17", "2016-12-01", "2017-03-01"),
                         ("2017-18", "2017-07-01", "2018-07-01")]}  # fmt: skip
    for name, spans in cases.items():
        p = points[(points.SNID == box[name]) & points.HAS_BASELINE].copy()
        p["date"] = [day(m) for m in p.MJD]
        p["lit"] = p.FLUX_OURS_BASESUB > 5 * p.FLUXERR_OURS_BASESUB
        print(f"\n== {name}: epochs in the SFFT baseline (IN_BASELINE); all seasons {int(p.IN_BASELINE.sum())} of "
              f"{len(p)}, of them with S/N>5: {int((p.IN_BASELINE & p.lit).sum())}")  # fmt: skip
        for label, a, b in spans:
            q = p[(p.date >= a) & (p.date < b)]
            print(f"  {label:14s} {len(q)} epochs, {int(q.lit.sum())} with S/N>5, {int(q.IN_BASELINE.sum())} in "
                  f"baseline ({int((q.IN_BASELINE & q.lit).sum())} of them S/N>5); DARK_SOURCE "
                  f"{q[q.IN_BASELINE].DARK_SOURCE.value_counts().to_dict()}")  # fmt: skip
        used = p[p.IN_BASELINE]
        print("  baseline epochs by batch and season:",
              used.groupby(["BATCH", used.date.map(lambda d: int(d[:4]) - (d[5:7] < "07"))]).size().to_dict())
        print("  lit epochs by batch of the measurement:", p[p.lit].groupby("BATCH").size().to_dict())


if __name__ == "__main__":
    main()

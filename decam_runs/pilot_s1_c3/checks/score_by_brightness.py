"""How the SMP - DES and SFFT - DES epoch offsets depend on brightness, on the scorer's identical epochs.

    python score_by_brightness.py <fits dir> <windows csv> <tag> [fields ...]

Epoch-level fluxes only (the scorer's own tables and definitions); needs the tag of the frozen settings, as the
scorer does. Prints tables; writes nothing.
"""

import os
import sys

import numpy as np
import pandas as pd

from campari.decam import scoring as sc

fits_dir, windows, tag = sys.argv[1:4]
fields = sys.argv[4:] or None
if not tag:
    raise SystemExit("give the git tag of the frozen settings")

bench = sc.load_benchmark()
if fields:
    bench = bench[bench["FIELD"].isin(fields)].reset_index(drop=True)
fits = sc.collect_fits([fits_dir], names=sorted(set(bench["SNID"])), windows=[windows])
arrays, common = sc._resolve(bench, {"smp": fits, "sfft": sc.SFFT})
t = bench.loc[common, ["SNID", "band", "FIELD", "match", "PRED_SNR", "F_REF", "E_REF", "F_LOO"]].copy()
for name, (flux, err) in arrays.items():
    t[f"dm_{name}"] = sc._offsets(bench, flux)[common]
    t[f"f_{name}"], t[f"e_{name}"] = flux[common], err[common]
t = t[t["PRED_SNR"] > 5]
t["sn"] = t["SNID"]  # a copy that survives groupby("SNID")
t["mag_loo"] = 27.5 - 2.5 * np.log10(t["F_LOO"])
print(f"rows {len(t)}, supernovae {t.SNID.nunique()}; dm = 1085.7 (F_DES - F_method) / F_LOO, + = method fainter")


def table(group):
    out = {"n": len(group), "sne": group["sn"].nunique()}
    for name in ("smp", "sfft"):
        dm = group[f"dm_{name}"].to_numpy()
        out[f"{name}_median"] = sc.lower_median(dm)
        out[f"{name}_nmad"] = sc.nmad(dm)
        # error of the median from the scatter; supernovae are not resampled here
        out[f"{name}_med_err"] = 1.2533 * sc.nmad(dm) / np.sqrt(len(dm))
        w = 1.0 / (group[f"e_{name}"].to_numpy() ** 2 + group["E_REF"].to_numpy() ** 2)
        ratio = np.sum(w * group[f"f_{name}"] * group["F_REF"]) / np.sum(w * group["F_REF"] ** 2)
        out[f"{name}_scale_mmag"] = -sc.MMAG * (ratio - 1.0)  # + = method fainter
    d = group["dm_smp"].to_numpy() - group["dm_sfft"].to_numpy()
    out["smp_minus_sfft"] = float(np.median(d))
    return pd.Series(out)


pd.set_option("display.width", 250)
pd.set_option("display.max_columns", 40)
snr_bins = pd.cut(t["PRED_SNR"], [5, 10, 20, 40, 80, 1e9], labels=["5-10", "10-20", "20-40", "40-80", ">80"])
print("\nby predicted S/N")
print(t.groupby(snr_bins, observed=True).apply(table, include_groups=False).round(2).to_string())
mag_bins = pd.cut(t["mag_loo"], [0, 20, 21, 22, 23, 24, 99], labels=["<20", "20-21", "21-22", "22-23", "23-24", ">24"])
print("\nby predicted magnitude")
print(t.groupby(mag_bins, observed=True).apply(table, include_groups=False).round(2).to_string())
print("\nby field")
print(t.groupby("FIELD").apply(table, include_groups=False).round(2).to_string())
print("\nby field and band")
print(t.groupby(["FIELD", "band"]).apply(table, include_groups=False).round(2).to_string())
print("\nby match type")
print(t.groupby("match").apply(table, include_groups=False).round(2).to_string())

# By the outcome of the position fit (POS_STATUS_CSV: columns name, pos_status, from the fit markers). The status is
# set by the fit alone, without any comparison flux.
if os.environ.get("POS_STATUS_CSV"):
    status = pd.read_csv(os.environ["POS_STATUS_CSV"], dtype={"name": str}).set_index("name")["pos_status"]
    t["pos_status"] = t["SNID"].astype(str).map(status).fillna("unknown")
    print("\nby position-fit status")
    print(t.groupby("pos_status").apply(table, include_groups=False).round(2).to_string())
    print("\nby position-fit status and field")
    print(t.groupby(["pos_status", "FIELD"]).apply(table, include_groups=False).round(2).to_string())
    converged = t[t["pos_status"] == "converged"]
    for threshold in (5, 10):
        c = converged[converged["PRED_SNR"] > threshold]
        print(f"\nconverged positions only, S/N > {threshold}, by band")
        rows = {"griz": table(c)} | {band: table(c[c["band"] == band]) for band in "griz"}
        print(pd.DataFrame(rows).T.round(2).to_string())

# Which supernovae carry the weighted scale: weight share and per-supernova offsets of the brightest ones.
w = 1.0 / (t["e_smp"] ** 2 + t["E_REF"] ** 2) * t["F_REF"] ** 2
share = (w.groupby(t["SNID"]).sum() / w.sum()).sort_values(ascending=False)
print(f"\nweight share in the inverse-variance flux scale: top 5 supernovae {share.head(5).sum():.2f}, "
      f"top 20 {share.head(20).sum():.2f} of {len(share)}")
per = t.groupby("SNID").apply(table, include_groups=False)
per["share"] = share
top = per.sort_values("share", ascending=False).head(15)
print(top[["n", "share", "smp_median", "sfft_median", "smp_scale_mmag", "sfft_scale_mmag", "smp_minus_sfft"]].round(2)
      .to_string())
print("\nper-supernova medians (supernovae with at least 5 epochs): distribution")
many = per[per["n"] >= 5]
for name in ("smp", "sfft"):
    v = many[f"{name}_median"]
    print(f"  {name}: n {len(v)}, median {v.median():.2f}, NMAD {sc.nmad(v.to_numpy()):.2f}, "
          f"mean {v.mean():.2f} +/- {v.std() / np.sqrt(len(v)):.2f} mmag")

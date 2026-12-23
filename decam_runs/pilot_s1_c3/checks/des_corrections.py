"""What the corrections that DES applied to its released fluxes do to our comparison with DES.

    python des_corrections.py [--fits <fit dir> --windows <csv> --tag <frozen tag>] [--fields S1 C3]

The DES-SN5YR release says "Applied mag corrections: chromatic + DCR". Our fluxes carry no such corrections, so the
comparison is not like for like. This script reads DES's per-epoch table of the refraction-related corrections
(MAGCOR_COORD for the position, MAGCOR_SHAPE for the PSF shape; magnitudes, m_new = m_old + MAGCOR, Lee, Acevedo et
al. 2023), puts them on the scorer's benchmark epochs, and recomputes the offsets with the correction taken out of the
DES flux: F_uncorrected = F_released * 10**(0.4 * MAGCOR). A diagnostic of what the comparison measures; nothing may
be tuned to it.

BLINDING. The table (DCRADJ_MAGCOR_v220929.csv) is blocked by decam_cosmology.blinding's path guard. It is opened
here with the user's explicit approval of 2026-12-23, given for this investigation only, and the guard in the package
is left as it is. Only the columns in COLUMNS are read. TREST, LAMREST, MAG_MODEL_g and MAG_MODEL_i are never read:
rest-frame phase and wavelength encode the redshift and the peak date, and the model magnitudes come from light-curve
fits. Do not widen COLUMNS.

Not established: that this table is exactly what the release applied (the release names another file, which also holds
the passband correction and is not on disk).
"""

import argparse

import numpy as np
import pandas as pd

from campari.decam import scoring as sc

TABLE = ("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des_sn_public/dcr_chrom_20261120/"
         "DCRADJ_MAGCOR_v220929.csv")
COLUMNS = ["CID", "EXPNUM", "CCDNUM", "MJD", "BAND", "MAGCOR_COORD", "MAGCOR_SHAPE"]
PARTS = {"coord": ["MAGCOR_COORD"], "shape": ["MAGCOR_SHAPE"], "both": ["MAGCOR_COORD", "MAGCOR_SHAPE"]}


def read_corrections():
    table = pd.read_csv(TABLE, usecols=COLUMNS)
    table["SNID"] = table["CID"].astype(str).str.strip()
    table["band"] = table["BAND"].astype(str).str.strip()
    table["NIGHT"] = sc.night_of(table["MJD"])
    return table


def attach(bench, table):
    """Corrections (mag) on the benchmark rows: the exposure's own where the row is one exposure, else the mean over
    the object's exposures of that band and night. NaN where DES gives none."""
    values = table[["MAGCOR_COORD", "MAGCOR_SHAPE"]]
    exposure = table.assign(EXPNUM=table["EXPNUM"].astype("int64")).groupby(["SNID", "band", "EXPNUM"])[
        values.columns.tolist()].mean().reset_index()
    night = table.groupby(["SNID", "band", "NIGHT"])[values.columns.tolist()].mean().reset_index()
    keys = bench[["SNID", "band", "EXPNUM", "NIGHT", "match"]].copy()
    keys["SNID"] = keys["SNID"].astype(str).str.strip()
    by_exposure = keys.assign(EXPNUM=pd.to_numeric(keys["EXPNUM"], errors="coerce").fillna(-1).astype("int64")).merge(
        exposure, on=["SNID", "band", "EXPNUM"], how="left", validate="many_to_one")
    by_night = keys.merge(night, on=["SNID", "band", "NIGHT"], how="left", validate="many_to_one")
    single = (keys["match"] == "same_exposure").to_numpy()
    out = {}
    for column in values.columns:
        a, b = by_exposure[column].to_numpy(float), by_night[column].to_numpy(float)
        out[column] = np.where(single & np.isfinite(a), a, b)
    return out


def median_with_error(dm, sn, n_boot=500, seed=sc.SEED):
    err = np.atleast_1d(sc.cluster_bootstrap(sn, lambda i: sc.lower_median(dm[i]), n_boot, seed))[0]
    return sc.lower_median(dm), float(err)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fits", help="SMP fit directory; without it only SFFT is scored")
    parser.add_argument("--windows")
    parser.add_argument("--tag", help="git tag of the frozen SMP settings; required with --fits")
    parser.add_argument("--fields", nargs="+", default=["S1", "C3"], help="the sub-sample scored next to all fields")
    args = parser.parse_args()
    if args.fits and not (args.tag and args.windows):
        parser.error("--fits needs --windows and --tag")

    bench = sc.load_benchmark()
    table = read_corrections()
    print(f"correction table: {len(table)} rows, {table['SNID'].nunique()} objects; rows without a value: "
          f"coord {int(table['MAGCOR_COORD'].isna().sum())}, shape {int(table['MAGCOR_SHAPE'].isna().sum())}")
    print("whole table, mmag (m_new = m_old + MAGCOR; negative = DES made the flux brighter):")
    print((table.groupby("band")[["MAGCOR_COORD", "MAGCOR_SHAPE"]].agg(["count", "median", "mean"]) * 1.0)
          .rename(columns=lambda c: c).mul(pd.Series({(c, s): (1.0 if s == "count" else 1000.0)
                                                      for c in ("MAGCOR_COORD", "MAGCOR_SHAPE")
                                                      for s in ("count", "median", "mean")})).round(2)
          .reindex(list("griz")).to_string())

    methods = {"sfft": sc.SFFT}
    if args.fits:
        names = sorted(set(bench.loc[bench["FIELD"].isin(args.fields), "SNID"]))
        methods = {"smp": sc.collect_fits([args.fits], names=names, windows=[args.windows]), "sfft": sc.SFFT}
    corrections = attach(bench, table)
    f_ref, f_loo = bench["F_REF"].to_numpy(float), bench["F_LOO"].to_numpy(float)
    snr, band, field = bench["PRED_SNR"].to_numpy(float), bench["band"].to_numpy(), bench["FIELD"].to_numpy()
    sn = bench["SNID"].to_numpy()

    samples = {"all ten fields": np.ones(len(bench), bool), " + ".join(args.fields): np.isin(field, args.fields)}
    for label, in_sample in samples.items():
        use = {name: source for name, source in methods.items() if name == "sfft" or label != "all ten fields"}
        arrays, common = sc._resolve(bench, use)
        print(f"\n===== {label}: methods {', '.join(use)} (identical epochs) =====")
        for threshold in (5, 10):
            selected = common & in_sample & (snr > threshold)
            total = corrections["MAGCOR_COORD"] + corrections["MAGCOR_SHAPE"]
            has = np.isfinite(corrections["MAGCOR_COORD"]) | np.isfinite(corrections["MAGCOR_SHAPE"])
            print(f"\nS/N > {threshold}: {int(selected.sum())} epochs, {len(np.unique(sn[selected]))} supernovae; "
                  f"with a DES correction {100 * np.mean(has[selected]):.0f} per cent")
            rows = []
            for bands in ("griz", "g", "r", "i", "z"):
                pick = np.flatnonzero(selected & np.isin(band, list(bands)))
                if len(pick) == 0:
                    continue
                row = {"band": bands, "n": len(pick), "with_corr_%": round(100 * np.mean(has[pick]), 0)}
                for part, columns in PARTS.items():
                    c = np.nansum([corrections[col][pick] for col in columns], axis=0)  # mag; 0 where DES has none
                    row[f"{part}_median_mmag"] = round(1000 * float(np.median(c)), 2)
                    row[f"{part}_mean_mmag"] = round(1000 * float(np.mean(c)), 2)
                c = np.nansum([corrections[col][pick] for col in PARTS["both"]], axis=0)
                row[">5mmag_%"] = round(100 * float(np.mean(np.abs(c) > 0.005)), 1)
                uncorrected = f_ref[pick] * 10.0 ** (0.4 * c)
                for name, (flux, _) in arrays.items():
                    released = sc.MMAG * (f_ref[pick] - flux[pick]) / f_loo[pick]
                    like = sc.MMAG * (uncorrected - flux[pick]) / f_loo[pick]
                    m0, e0 = median_with_error(released, sn[pick])
                    m1, e1 = median_with_error(like, sn[pick])
                    row[f"{name}_vs_released"] = f"{m0:+.2f} +/- {e0:.2f}"
                    row[f"{name}_like_for_like"] = f"{m1:+.2f} +/- {e1:.2f}"
                    row[f"{name}_shift"] = round(m1 - m0, 2)
                rows.append(row)
            print(pd.DataFrame(rows).to_string(index=False))
        del total


if __name__ == "__main__":
    pd.set_option("display.width", 260)
    pd.set_option("display.max_columns", 40)
    main()

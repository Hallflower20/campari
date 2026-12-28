#!/usr/bin/env python
"""Build decam_runs/debass/windows_real_freeze3.csv with freeze-3 dark-light and Gaia proper-motion flags.

Preserves the exact window intervals of decam_runs/debass/windows_real.csv while adding the blind diagnostic columns
expected by freeze-3 campari.decam.scoring (`n_lit_seasons_freed`, `DARK_COLUMNS`, and `mstar_pm_*` from Gaia).
Leaves windows_real.csv untouched.
"""

from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

from decam_cosmology.blinding import assert_blind_columns, assert_blind_path
from decam_cosmology.calibration.moving_stars import query_gaia_pm_targets
from campari.decam import windows as wd

HERE = Path(__file__).resolve().parent
POINTS = Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/debass-560sn-complete-20261220/export_zp27.5/points.parquet")


def main():
    wreal = pd.read_csv(HERE / "windows_real.csv", dtype={"name": str})
    treal = pd.read_csv(HERE / "targets_real.csv", dtype={"name": str})
    if not wreal["name"].equals(treal["name"]):
        treal = treal.set_index("name").loc[wreal["name"]].reset_index()

    pcols = ["TARGET_SNID", "MJD", "band", "batch", "FLUX_OURS_BASESUB", "E_OURS", "BASELINE_OURS_ERR"]
    assert_blind_columns(pcols)
    pts = pq.read_table(assert_blind_path(POINTS), columns=pcols).to_pandas()
    pts["TARGET_SNID"] = pts["TARGET_SNID"].astype(str).str.strip()
    pts["BATCH"] = pts["batch"].astype(str)
    pts = pts[pts["E_OURS"] > 0]
    by_sn = dict(tuple(pts.groupby("TARGET_SNID")))

    dark_rows = []
    for row in wreal.itertuples():
        iv = wd.parse_intervals(row.intervals)
        mrows = by_sn.get(row.name) if row.kind == "sn" else None
        dark_rows.append({"n_lit_seasons_freed": 0, **wd.dark_light(mrows, iv)})
    dark_df = pd.DataFrame(dark_rows)

    pm = query_gaia_pm_targets(treal[["ra", "dec"]])

    out = pd.DataFrame({
        "name": wreal["name"],
        "kind": wreal["kind"],
        "mjd_start": wreal["mjd_start"],
        "mjd_end": wreal["mjd_end"],
        "source": wreal["source"],
        "intervals": wreal["intervals"],
        "has_pipeline_window": wreal["has_pipeline_window"],
        "n_lit_seasons_freed": dark_df["n_lit_seasons_freed"],
    })
    for col in wd.DARK_COLUMNS:
        out[col] = dark_df[col]
    out["window_rule"] = wreal["window_rule"]
    out["mstar_pm_flag"] = pm["MSTAR_PM_FLAG"].to_numpy(bool)
    out["mstar_pm_sep_arcsec"] = pm["MSTAR_PM_SEP_ARCSEC"].to_numpy(float)
    out["mstar_pm_masyr"] = pm["MSTAR_PM_MASYR"].to_numpy(float)
    out["mstar_pm_gmag"] = pm["MSTAR_PM_GMAG"].to_numpy(float)

    out_path = HERE / "windows_real_freeze3.csv"
    out.to_csv(out_path, index=False)
    wd.read_windows(out_path)
    sn_sub = out[out["kind"] == "sn"]
    print(f"Wrote {len(out)} rows ({len(sn_sub)} SNe) -> {out_path}")
    print("SN flags:", {
        "has_pipeline_window=False": int((~sn_sub["has_pipeline_window"]).sum()),
        "dark_light_flag": int(sn_sub["dark_light_flag"].sum()),
        "coherent_dark_light": int(sn_sub["coherent_dark_light"].sum()),
        "mstar_pm_flag": int(sn_sub["mstar_pm_flag"].sum()),
    })


if __name__ == "__main__":
    main()

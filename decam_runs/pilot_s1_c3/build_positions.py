"""Input positions of supernova candidates for fit_batch --positions.

    python build_positions.py [--targets <targets_all.csv>] [--out <positions_sn.csv>]

Defaults are the pilot's v2 lists. For another field: --targets decam_runs/des5yr/X3/targets_all.csv --out
decam_runs/des5yr/X3/positions_sn.csv.

The DES candidate coordinates (the positions the stamps were cut around) are offset from the Gaia frame by about
0.33 arcsec, 1.3 DECam pixels, with a scatter of 0.12 to 0.18 arcsec per axis: the positions of the SFFT pipeline's
own stacks and the positions fitted by the scene model agree with each other to 0.02 arcsec and differ from the
catalogue by that amount, while stars at Gaia positions and injected fakes show no offset. A fit at the catalogue
position, or a position fit that starts there with a 2 px limit, therefore fails for part of the sample.

This table gives every candidate a better starting position, from positions only (no flux is read):
  sfft_own, sfft_stacked   the SFFT pipeline's position of the object (median over its rows of the preferred kind,
                           own before stacked), if those rows agree to MAX_SPREAD and lie within MAX_SHIFT of the
                           catalogue position;
  catalogue_shifted        otherwise the catalogue position moved by the field's median (SFFT own - catalogue) offset.

The SFFT table names the DES field of a row in FIELD_des; its FIELD column holds a pointing name for the seasons 2013
and 2014. The pilot's committed v2/positions_sn.csv (tag smp-pilot-freeze-2) was built with a cut on FIELD, so its
objects of those two seasons got catalogue_shifted positions although the SFFT pipeline has positions for them. This
script now cuts on FIELD_des; the pilot's table is left as it was fitted and is to be rebuilt at the next freeze.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
TARGETS = HERE / "v2" / "targets_all.csv"
SFFT = Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des-5yr-harmonized-20261219/"
            "des10_5yr_2013_2017_matched_epochs.parquet")
COLUMNS = ["DES_SNID", "FIELD_des", "RA", "DEC", "pos_kind"]  # identifiers and positions only
MAX_SPREAD = 0.05   # arcsec, largest disagreement between an object's SFFT rows of one kind
MAX_SHIFT = 0.9     # arcsec from the catalogue position (fit_batch refuses more than 4 px = 1.05 arcsec)


def offsets(ra, dec, ra0, dec0):
    """(east, north) of (ra, dec) from (ra0, dec0) in arcsec."""
    return (ra - ra0) * np.cos(np.radians(dec0)) * 3600.0, (dec - dec0) * 3600.0


def main(targets_path, out):
    targets = pd.read_csv(targets_path, dtype={"name": str})
    targets = targets[targets["kind"] == "sn"].set_index("name")
    rows = pq.read_table(SFFT, columns=COLUMNS).to_pandas()
    rows["name"] = rows["DES_SNID"].astype(str).str.strip()
    rows = rows[rows["name"].isin(targets.index) & rows["FIELD_des"].isin(sorted(set(targets["field"])))]

    chosen = {}
    for name, group in rows.groupby("name"):
        for kind in ("own", "stacked"):
            part = group[group["pos_kind"] == kind]
            if len(part):
                ra, dec = float(part["RA"].median()), float(part["DEC"].median())
                east, north = offsets(part["RA"].to_numpy(), part["DEC"].to_numpy(), ra, dec)
                chosen[name] = (ra, dec, kind, float(np.hypot(east, north).max()))
                break
    sfft = pd.DataFrame.from_dict(chosen, orient="index", columns=["ra_sfft", "dec_sfft", "kind", "spread"])
    table = targets[["ra", "dec", "field"]].join(sfft, how="left")
    table["east"], table["north"] = offsets(table["ra_sfft"], table["dec_sfft"], table["ra"], table["dec"])
    shift = np.hypot(table["east"], table["north"])
    usable = table["kind"].notna() & (table["spread"] <= MAX_SPREAD) & (shift <= MAX_SHIFT)

    # Frame offset of each field: median over the objects with a position from their own stack.
    frame = {}
    for field, group in table[usable & (table["kind"] == "own")].groupby("field"):
        frame[field] = (float(group["east"].median()), float(group["north"].median()), len(group))
        print(f"{field}: SFFT own - catalogue = {frame[field][0]:+.3f} east, {frame[field][1]:+.3f} north arcsec "
              f"(median of {len(group)}; NMAD {1.4826 * (group['east'] - group['east'].median()).abs().median():.3f}, "
              f"{1.4826 * (group['north'] - group['north'].median()).abs().median():.3f})")

    east = np.where(usable, table["east"], table["field"].map(lambda f: frame[f][0]))
    north = np.where(usable, table["north"], table["field"].map(lambda f: frame[f][1]))
    result = pd.DataFrame({
        "name": table.index,
        "ra": table["ra"].to_numpy() + east / 3600.0 / np.cos(np.radians(table["dec"].to_numpy())),
        "dec": table["dec"].to_numpy() + north / 3600.0,
        "source": np.where(usable, "sfft_" + table["kind"].fillna("").astype(str), "catalogue_shifted"),
        "east_arcsec": np.round(east, 4), "north_arcsec": np.round(north, 4),
    })
    result.to_csv(out, index=False, float_format="%.7f")
    print(f"{len(result)} candidates: {result['source'].value_counts().to_dict()}")
    print(f"SFFT position not used: {int((table['kind'].notna() & (table['spread'] > MAX_SPREAD)).sum())} with rows that "
          f"disagree by more than {MAX_SPREAD} arcsec, {int((table['kind'].notna() & (shift > MAX_SHIFT)).sum())} "
          f"more than {MAX_SHIFT} arcsec from the catalogue")
    moved = np.hypot(result["east_arcsec"], result["north_arcsec"]) / 0.263
    print(f"shift from the catalogue position: median {moved.median():.2f} px, 90 per cent {moved.quantile(0.9):.2f}, "
          f"largest {moved.max():.2f}")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--targets", type=Path, default=TARGETS, help="target list with columns name, ra, dec, kind, field")
    parser.add_argument("--out", type=Path, required=True,
                        help="table to write; the pilot's own is v2/positions_sn.csv (do not overwrite a frozen table)")
    args = parser.parse_args()
    main(args.targets, args.out)

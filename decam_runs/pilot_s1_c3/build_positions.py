"""Input positions of supernova candidates for fit_batch --positions.

    python build_positions.py [--targets <targets_all.csv>] [--sfft <matched_epochs.parquet>] --out <positions_sn.csv>

Defaults are the pilot's v2 lists and the harmonized 2026-12-24 5-year SFFT table (no silent fallback; pass --sfft to
select an older table explicitly). For another field:
    --targets decam_runs/des5yr/X3/targets_all.csv --out decam_runs/des5yr/X3/positions_sn_freeze3.csv

The DES candidate coordinates (the positions the stamps were cut around) are offset from the Gaia frame by about
0.33 arcsec, 1.3 DECam pixels, with a scatter of 0.12 to 0.18 arcsec per axis: the positions of the SFFT pipeline's
own stacks and the positions fitted by the scene model agree with each other to 0.02 arcsec and differ from the
catalogue by that amount, while stars at Gaia positions and injected fakes show no offset. A fit at the catalogue
position, or a position fit that starts there with a 2 px limit, therefore fails for part of the sample.

This table gives every candidate a better starting position, from astrometric and stack-quality metadata only (no flux
is read):
  sfft_own, sfft_stacked   the SFFT pipeline's position of the object (median over its rows of the preferred kind,
                           own before stacked), gated by a two-tier astrometric rule:
                             - Standard tier (own or stacked): row spread <= MAX_SPREAD, POS_NSTACK >= MIN_NSTACK
                               (when present; eliminates 1-2 epoch cosmic-ray/subtraction spikes), unit spread clean
                               (unflagged on own; POS_UNIT_SPREAD_ARCSEC <= MAX_STACKED_UNIT_SPREAD on stacked), within
                               STANDARD_MAX_SHIFT of the raw catalogue AND within STANDARD_MAX_FRAME_DEV of the
                               field-shifted catalogue position;
                             - Wide tier (own only, covering genuine >0.9" DES trigger-coordinate offsets): unflagged
                               own stack with POS_NSTACK >= WIDE_MIN_NSTACK and POS_SNRMAX_STACK >= WIDE_MIN_SNRMAX,
                               within max_shift (default 1.60") of the raw catalogue AND within WIDE_MAX_FRAME_DEV of
                               the field-shifted catalogue position.
                           In both tiers, any large shift (frame deviation > SIBLING_GUARD_DEV) that lands closer to
                           another SN target's field-shifted position than to its own is rejected (prevents sibling-SN
                           capture on close target pairs).
  catalogue_shifted        otherwise the catalogue position moved by the field's median (SFFT own - catalogue) offset.

The SFFT table names the DES field of a row in FIELD_des; its FIELD column holds a pointing name for the seasons 2013
and 2014. The pilot's committed v2/positions_sn.csv (tag smp-pilot-freeze-2) was built with a cut on FIELD, so its
objects of those two seasons got catalogue_shifted positions although the SFFT pipeline has positions for them. This
script cuts on FIELD_des; frozen tables stay untouched alongside new positions_sn_freeze3.csv tables.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from decam_cosmology.blinding import assert_blind_columns, assert_blind_path

HERE = Path(__file__).resolve().parent
TARGETS = HERE / "v2" / "targets_all.csv"
SFFT = Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/validation/des-5yr-harmonized-20261224/"
            "des10_5yr_2013_2017_matched_epochs.parquet")
BASE_COLUMNS = ["DES_SNID", "FIELD", "RA", "DEC", "pos_kind"]  # identifiers and positions only
MAX_SPREAD = 0.05               # arcsec, largest disagreement between an object's SFFT rows of one kind
MAX_STACKED_UNIT_SPREAD = 0.25  # arcsec, largest cross-unit spread accepted on POS_UNIT_SPREAD_FLAG stacked rows
MIN_NSTACK = 3                  # minimum stack epochs (matches campari position.min_epochs = 3)
FRAME_MAX_SHIFT = 0.9           # arcsec, conservative gate used only to estimate each field's median frame offset
STANDARD_MAX_SHIFT = 0.90       # arcsec from raw catalogue for standard-tier own and stacked positions
STANDARD_MAX_FRAME_DEV = 0.75   # arcsec (~2.85 px) from field-shifted catalogue for standard-tier positions
WIDE_MIN_NSTACK = 5             # minimum stack epochs required for wide-tier (>0.90") own positions
WIDE_MIN_SNRMAX = 18.0          # minimum POS_SNRMAX_STACK required for wide-tier (>0.90") own positions
WIDE_MAX_FRAME_DEV = 1.10       # arcsec (~4.18 px) from field-shifted catalogue for wide-tier own positions
SIBLING_GUARD_DEV = 0.50        # arcsec, frame deviation above which sibling-SN Voronoi guard applies
MAX_SHIFT = 1.60                # arcsec from raw catalogue for wide-tier own (fit_batch refuses >6.5 px = 1.71")


def offsets(ra, dec, ra0, dec0):
    """(east, north) of (ra, dec) from (ra0, dec0) in arcsec."""
    return (ra - ra0) * np.cos(np.radians(dec0)) * 3600.0, (dec - dec0) * 3600.0


def _closer_to_other_sn(ra_sfft, dec_sfft, catsh_ra, catsh_dec, frame_dev):
    """True where a candidate's SFFT position is closer to another SN's catalogue_shifted position than to its own."""
    closer = np.zeros(len(ra_sfft), dtype=bool)
    cos_dec = np.cos(np.radians(catsh_dec))
    for i in range(len(ra_sfft)):
        if not (np.isfinite(ra_sfft[i]) and np.isfinite(dec_sfft[i]) and frame_dev[i] > SIBLING_GUARD_DEV):
            continue
        near = np.abs(catsh_dec - dec_sfft[i]) < 0.01
        near[i] = False
        if not np.any(near):
            continue
        east = (ra_sfft[i] - catsh_ra[near]) * cos_dec[near] * 3600.0
        north = (dec_sfft[i] - catsh_dec[near]) * 3600.0
        if float(np.hypot(east, north).min()) < frame_dev[i]:
            closer[i] = True
    return closer


def main(targets_path, out, sfft_path=None, max_shift=MAX_SHIFT):
    if sfft_path is None:
        sfft_path = SFFT
    if not Path(sfft_path).is_file():
        raise FileNotFoundError(f"No SFFT matched-epochs table {sfft_path} (pass --sfft explicitly)")
    assert_blind_path(sfft_path)
    schema = set(pq.read_schema(sfft_path).names)
    field_col = "FIELD_des" if "FIELD_des" in schema else "FIELD"
    cols = ["DES_SNID", field_col, "RA", "DEC", "pos_kind"]
    for opt in ("POS_UNIT_SPREAD_FLAG", "POS_UNIT_SPREAD_ARCSEC", "POS_NSTACK", "POS_SNRMAX_STACK"):
        if opt in schema:
            cols.append(opt)
    assert_blind_columns(cols)

    targets = pd.read_csv(targets_path, dtype={"name": str})
    targets = targets[targets["kind"] == "sn"].set_index("name")
    rows = pq.read_table(sfft_path, columns=cols).to_pandas()
    rows["name"] = rows["DES_SNID"].astype(str).str.strip()
    rows = rows[rows["name"].isin(targets.index) & rows[field_col].isin(sorted(set(targets["field"])))]

    chosen = {}
    for name, group in rows.groupby("name"):
        for kind in ("own", "stacked"):
            part = group[group["pos_kind"] == kind]
            if len(part):
                ra, dec = float(part["RA"].median()), float(part["DEC"].median())
                east, north = offsets(part["RA"].to_numpy(), part["DEC"].to_numpy(), ra, dec)
                uspread_flag = (
                    bool(part["POS_UNIT_SPREAD_FLAG"].fillna(False).astype(bool).any())
                    if "POS_UNIT_SPREAD_FLAG" in part
                    else False
                )
                uspread_as = (
                    float(part["POS_UNIT_SPREAD_ARCSEC"].dropna().median())
                    if ("POS_UNIT_SPREAD_ARCSEC" in part and part["POS_UNIT_SPREAD_ARCSEC"].notna().any())
                    else np.nan
                )
                nstack = (
                    float(part["POS_NSTACK"].dropna().median())
                    if ("POS_NSTACK" in part and part["POS_NSTACK"].notna().any())
                    else np.nan
                )
                snrmax = (
                    float(part["POS_SNRMAX_STACK"].dropna().median())
                    if ("POS_SNRMAX_STACK" in part and part["POS_SNRMAX_STACK"].notna().any())
                    else np.nan
                )
                chosen[name] = (ra, dec, kind, float(np.hypot(east, north).max()),
                                uspread_flag, uspread_as, nstack, snrmax)
                break
    sfft = pd.DataFrame.from_dict(
        chosen, orient="index",
        columns=["ra_sfft", "dec_sfft", "kind", "spread", "uspread_flag", "uspread_as", "nstack", "snrmax"],
    )
    table = targets[["ra", "dec", "field"]].join(sfft, how="left")
    table["east"], table["north"] = offsets(table["ra_sfft"], table["dec_sfft"], table["ra"], table["dec"])
    shift = np.hypot(table["east"], table["north"])
    uspread_flag = table["uspread_flag"].eq(True)
    nstack_ok_std = table["nstack"].isna() | (table["nstack"] >= MIN_NSTACK)

    # Frame offset of each field: median over conservative (<= 0.9 arcsec) unflagged multi-epoch own-stack matches.
    frame_ok = (
        table["kind"].eq("own")
        & (~uspread_flag)
        & nstack_ok_std
        & (table["spread"] <= MAX_SPREAD)
        & (shift <= FRAME_MAX_SHIFT)
    )
    frame = {}
    for field, group in table[frame_ok].groupby("field"):
        frame[field] = (float(group["east"].median()), float(group["north"].median()), len(group))
        print(f"{field}: SFFT own - catalogue = {frame[field][0]:+.3f} east, {frame[field][1]:+.3f} north arcsec "
              f"(median of {len(group)}; NMAD {1.4826 * (group['east'] - group['east'].median()).abs().median():.3f}, "
              f"{1.4826 * (group['north'] - group['north'].median()).abs().median():.3f})")

    frame_east = table["field"].map(lambda f: frame[f][0]).to_numpy()
    frame_north = table["field"].map(lambda f: frame[f][1]).to_numpy()
    catsh_ra = table["ra"].to_numpy() + frame_east / 3600.0 / np.cos(np.radians(table["dec"].to_numpy()))
    catsh_dec = table["dec"].to_numpy() + frame_north / 3600.0
    frame_dev = np.hypot(table["east"].to_numpy() - frame_east, table["north"].to_numpy() - frame_north)
    sibling_capture = _closer_to_other_sn(
        table["ra_sfft"].to_numpy(), table["dec_sfft"].to_numpy(), catsh_ra, catsh_dec, frame_dev
    )

    spread_ok = table["spread"] <= MAX_SPREAD
    unit_ok_own = ~uspread_flag
    unit_ok_stacked = (~uspread_flag) | (table["uspread_as"] <= MAX_STACKED_UNIT_SPREAD)

    standard_ok = (
        spread_ok
        & nstack_ok_std
        & (shift <= min(STANDARD_MAX_SHIFT, float(max_shift)))
        & (frame_dev <= STANDARD_MAX_FRAME_DEV)
        & (~sibling_capture)
        & (
            (table["kind"].eq("own") & unit_ok_own)
            | (table["kind"].eq("stacked") & unit_ok_stacked)
        )
    )
    wide_ok = (
        table["kind"].eq("own")
        & spread_ok
        & unit_ok_own
        & (table["nstack"] >= WIDE_MIN_NSTACK)
        & (table["snrmax"] >= WIDE_MIN_SNRMAX)
        & (shift <= float(max_shift))
        & (frame_dev <= WIDE_MAX_FRAME_DEV)
        & (~sibling_capture)
    )
    usable = standard_ok | wide_ok

    east = np.where(usable, table["east"], frame_east)
    north = np.where(usable, table["north"], frame_north)
    result = pd.DataFrame({
        "name": table.index,
        "ra": table["ra"].to_numpy() + east / 3600.0 / np.cos(np.radians(table["dec"].to_numpy())),
        "dec": table["dec"].to_numpy() + north / 3600.0,
        "source": np.where(usable, "sfft_" + table["kind"].fillna("").astype(str), "catalogue_shifted"),
        "east_arcsec": np.round(east, 4), "north_arcsec": np.round(north, 4),
    })
    result.to_csv(out, index=False, float_format="%.7f")
    print(f"SFFT source: {sfft_path}")
    print(f"{len(result)} candidates: {result['source'].value_counts().to_dict()}")
    rejected = table["kind"].notna() & (~usable)
    print(f"SFFT position not used ({int(rejected.sum())}): "
          f"{int((rejected & ~spread_ok).sum())} row spread > {MAX_SPREAD}\", "
          f"{int((rejected & ~nstack_ok_std).sum())} POS_NSTACK < {MIN_NSTACK}, "
          f"{int((rejected & ((table['kind'].eq('own') & ~unit_ok_own) | (table['kind'].eq('stacked') & ~unit_ok_stacked))).sum())} unit spread > {MAX_STACKED_UNIT_SPREAD}\", "
          f"{int((rejected & sibling_capture).sum())} sibling-SN capture, "
          f"{int((rejected & ((shift > STANDARD_MAX_SHIFT) | (frame_dev > STANDARD_MAX_FRAME_DEV))).sum())} outside shift/frame-dev gate "
          f"({int((wide_ok & (shift > STANDARD_MAX_SHIFT)).sum())} wide-tier own > {STANDARD_MAX_SHIFT}\" accepted)")
    moved = np.hypot(result["east_arcsec"], result["north_arcsec"]) / 0.263
    print(f"shift from the catalogue position: median {moved.median():.2f} px, 90 per cent {moved.quantile(0.9):.2f}, "
          f"largest {moved.max():.2f}")
    print(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--targets", type=Path, default=TARGETS, help="target list with columns name, ra, dec, kind, field")
    parser.add_argument("--sfft", type=Path, default=None, help="harmonized SFFT matched-epochs parquet")
    parser.add_argument("--max-shift", type=float, default=MAX_SHIFT,
                        help="largest shift from catalogue position accepted for wide-tier own (arcsec; must stay <= 6.5 px = 1.71 arcsec)")
    parser.add_argument("--out", type=Path, required=True,
                        help="table to write; the pilot's own is v2/positions_sn.csv (do not overwrite a frozen table)")
    args = parser.parse_args()
    main(args.targets, args.out, sfft_path=args.sfft, max_shift=args.max_shift)

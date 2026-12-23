#!/usr/bin/env python
"""Build the input lists of one DES-SN field of the 5-year DECam SMP run, by the rules of the S1 + C3 pilot.

Run from anywhere (one field per process, 3 to 10 minutes, on a login node):

    PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 CALIBRATION_ROOT=/global/cfs/cdirs/desicollab/users/xhall/CATALOGS \
    /global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam/bin/python -s decam_runs/des5yr/build_lists.py C1

The selection rules are not repeated here: the functions of ../pilot_s1_c3/build_lists.py are imported and run with
its FIELDS set to the field asked for. The windows are campari.decam.windows (the rule of the pilot's v2 table) and
the fakes campari.decam.fakes with the settings of the pilot's v2 fake_plan.yaml. Outputs go to <out>/<FIELD>/,
<out> being this directory unless --out is given. No images are opened beyond the headers of the reference exposures.

--check builds several fields in one pass, with one random stream as the pilot did ("S1 C3 --check --out DIR"
reproduces the pilot's lists); it writes into <out>/<FIELD>_<FIELD>/.
"""

import argparse
import os
import pathlib
import sys

sys.dont_write_bytecode = True

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[1]
PILOT = REPO / "decam_runs" / "pilot_s1_c3"
sys.path[:0] = [str(REPO), str(PILOT)]

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import build_lists as pilot  # noqa: E402  (the pilot's builder)

from campari.decam import fakes, windows  # noqa: E402

FIELDS = ["C1", "C2", "E1", "E2", "S2", "X1", "X2", "X3"]       # S1 and C3 are the pilot's
# Seeds of stars and blanks, and of the fake plan: recorded here, different for every field. The pilot used
# 20261222 (stars, blanks and the pseudo-season of the windows) and 20261224 (fakes).
LIST_SEED = {f: 20261300 + k for k, f in enumerate(pilot.ALL_FIELDS)}
FAKE_SEED = {f: 20261400 + k for k, f in enumerate(pilot.ALL_FIELDS)}
GZIP = {"method": "gzip", "mtime": 0}
COLUMNS = ["name", "ra", "dec", "kind", "field"]


def build(fields, out, list_seed, fake_seed):
    out.mkdir(parents=True, exist_ok=True)
    pilot.FIELDS = list(fields)          # read by assign_field and build_sn
    rng = np.random.default_rng(list_seed)

    inv = pilot.load_inventory()
    centres = pilot.field_centres(inv[inv.inventory == "science_inventory"])
    exp, miss = pilot.build_exposures(inv, pilot.load_archive(), centres)
    # default_use as in the pilot's main(): a supernova hex of the row's field, standard processing.
    exp["default_use"] = [
        bool(pilot.re.search(rf"supernova hex SN-{f}(?!\d)", str(o))) and p != "other_processing_version_on_disk"
        for o, f, p in zip(exp.object, exp.field, exp.path_origin)]
    default = exp[exp.default_use]
    exp.to_csv(out / "exposures.csv.gz", index=False, compression=GZIP)
    default.to_csv(out / "exposures_default.csv.gz", index=False, compression=GZIP)
    miss.to_csv(out / "exposures_missing.csv", index=False)

    sn, snstats = pilot.build_sn(centres)
    sn.to_csv(out / "targets_sn.csv", index=False)

    stars, blanks, notes = [], [], []
    for f in fields:
        des, gaia, ls = pilot.load_catalogues(centres, f)
        ref, ccds = pilot.ccd_footprints(exp, centres, f)
        st, npool, counts = pilot.build_stars(centres, f, des, gaia, sn, ccds, rng)
        st["default_use"] = True
        bl, info = pilot.build_blanks(centres, f, des, gaia, ls, sn, st, ccds, rng)
        stars.append(st)
        blanks.append(bl)
        r, d, n = centres[f]
        notes += [f"{f}: centre RA {r:.5f} Dec {d:.5f} (n={n}); reference exposure {ref} ({len(ccds)} CCDs used)",
                  f"  FGCM entries in the {pilot.CAT_RADIUS} deg cone {len(des)}, Gaia {len(gaia)}, LS DR11 {len(ls)}",
                  f"  stars {len(st)} of a pool of {npool}; per 0.5 mag bin in r from 17: {counts}",
                  f"  blanks {len(bl)} of {info['survivors']} surviving trial points"]
    stars, blanks = pd.concat(stars), pd.concat(blanks)
    stars.to_csv(out / "targets_star.csv", index=False)
    blanks.to_csv(out / "targets_blank.csv", index=False)

    real = pd.concat([sn[COLUMNS], stars[stars.default_use][COLUMNS], blanks[COLUMNS]], ignore_index=True)
    real.to_csv(out / "targets_real.csv", index=False)

    windows.main(["--targets", str(out / "targets_real.csv"), "--out", str(out / "windows_real.csv")])

    (out / "fakes").mkdir(exist_ok=True)
    plan = out / "fakes" / "fake_plan.yaml"
    settings = [x for x in (PILOT / "v2" / "fakes" / "fake_plan.yaml").read_text().splitlines()
                if x.strip() and not x.startswith("#")]
    plan.write_text("\n".join([
        f"# Fake plan of DES-SN {' '.join(fields)}: the settings of the pilot's v2 plan "
        "(pilot_s1_c3/v2/fakes/fake_plan.yaml),",
        f"# numbers per field. Seed {fake_seed}. Written by decam_runs/des5yr/build_lists.py, which runs",
        "#   python -m campari.decam.fakes --exposures <field>/exposures_default.csv.gz "
        "--avoid <field>/targets_real.csv \\",
        f"#       --out-dir <field>/fakes --seed {fake_seed} --settings <field>/fakes/fake_plan.yaml",
        *settings]) + "\n")
    fakes.main(["--exposures", str(out / "exposures_default.csv.gz"), "--avoid", str(out / "targets_real.csv"),
                "--out-dir", str(out / "fakes"), "--seed", str(fake_seed), "--settings", str(plan)])

    planted = pd.read_csv(out / "fakes" / "targets_fake.csv", dtype={"name": str})[COLUMNS]
    targets = pd.concat([real, planted], ignore_index=True)
    if targets["name"].duplicated().any():
        raise SystemExit("duplicate target names")
    targets.to_csv(out / "targets_all.csv", index=False)

    L = [f"DECam SMP input lists: DES-SN {' '.join(fields)}, {pilot.DATE0} to {pilot.DATE1}, "
         f"{''.join(pilot.BANDS)}, proposal {pilot.PROPID}",
         "Built by decam_runs/des5yr/build_lists.py with the selection functions of ../pilot_s1_c3/build_lists.py",
         "(its README_lists.txt states the rules).", f"Seed of stars and blanks {list_seed}, of the fakes {fake_seed}.",
         "", *notes, "",
         f"exposures.csv.gz {len(exp)}; exposures_default.csv.gz {len(default)}; exposures_missing.csv {len(miss)}",
         f"targets_sn.csv {len(sn)} (in the DES cosmology list {int(sn.in_cosmology_list.sum())}); "
         f"targets_star.csv {len(stars)}; targets_blank.csv {len(blanks)}; fakes {len(planted)}; "
         f"targets_all.csv {len(targets)}",
         f"supernovae nearer to another field's centre (in_overlap): {int(sn.in_overlap.sum())}, "
         f"by that field {sn[sn.in_overlap].nearest_des_field.value_counts().to_dict()}", "",
         "exposures: band x season, all",
         pd.crosstab(exp.band, exp.caldat.map(pilot.season), margins=True, margins_name="total").to_string(), "",
         "exposures: band x season, default_use",
         pd.crosstab(default.band, default.caldat.map(pilot.season), margins=True, margins_name="total").to_string(),
         "", "exposures by path_origin", exp.path_origin.value_counts().to_string(), "",
         "exposures by object class",
         exp.object.astype(str).map(lambda o: pilot.re.sub(r" tiling \d+", "", o)).value_counts().to_string()]
    if len(miss):
        L += ["", "missing: reason by band", pd.crosstab(miss.reason, miss.band).to_string()]
    (out / "README_lists.txt").write_text("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("fields", nargs="+", choices=pilot.ALL_FIELDS)
    parser.add_argument("--out", type=pathlib.Path, default=HERE)
    parser.add_argument("--check", action="store_true", help="comparison with the pilot: several fields, one stream")
    parser.add_argument("--seed", type=int, help="seed of stars and blanks (check only)")
    parser.add_argument("--fake-seed", type=int, help="seed of the fake plan (check only)")
    args = parser.parse_args()
    if not args.check:
        if len(args.fields) != 1 or args.fields[0] not in FIELDS or args.seed or args.fake_seed:
            parser.error(f"give one of {' '.join(FIELDS)}; other fields, several fields and seeds need --check")
    elif args.out.resolve() == HERE:
        parser.error("--check needs --out somewhere else")
    f = args.fields[0]
    build(args.fields, args.out.resolve() / "_".join(args.fields),
          args.seed if args.seed is not None else LIST_SEED[f],
          args.fake_seed if args.fake_seed is not None else FAKE_SEED[f])


if __name__ == "__main__":
    main()

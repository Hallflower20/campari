#!/usr/bin/env python
"""Stage single CCDs of DEBASS exposures, to learn what fails on short, shallow, off-footprint data.

    trial_staging.py [--only EXPNUM ...]       (see README_lists.txt for the environment)

For each trial: the supernova and up to five Gaia stars as targets, on the supernova's CCD only. Shards go to
/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass/, one line of results per trial to trials.csv there. The SFFT
pipeline's zeropoint of the same native CCD comes from its run ledger (ZPFC0, clipped-stamp convention).
"""

import argparse
import json
import os
import pathlib
import time
import traceback

import numpy as np
import pandas as pd

from campari.decam import staging
from campari.decam import targets as tg

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass")
RUNS = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/rerun")
TRIALS = [("2022qsn", 1138592), ("2023pwl", 1239033), ("2021jad", 984812), ("2024acde", 250185), ("2025gkg", 1380761),
          ("2024aevp", 1356823), ("2021iuk", 986185), ("2021gez", 1001170), ("2021igt", 988366), ("2025gm", 1366063),
          ("2022nag", 878292), ("2024any", 1281930), ("2025ngg", 1408514), ("2023jvj", 1219358), ("2023tnb", 1251038)]


def star_targets(pair, sn, config, recipe, cache, n=5):
    """Isolated Gaia stars near the supernova, at their positions on the exposure date."""
    gaia = staging.load_gaia(sn["ra"], sn["dec"], 0.12, pair["mjd"], config, recipe, cache)
    ra, dec = gaia["ra"].to_numpy(), gaia["dec"].to_numpy()
    good = []
    for k in np.flatnonzero(gaia["g"].between(15.5, 19)):
        d = 3600 * tg._separation(ra, dec, ra[k], dec[k])
        if (d < 8).sum() == 1:
            good.append(k)
    pick = gaia.iloc[good].sort_values("g")
    pick = pick.iloc[np.unique(np.linspace(0, len(pick) - 1, n).astype(int))] if len(pick) else pick
    return pd.DataFrame({"name": [f"star{i}" for i in range(len(pick))], "ra": pick["ra"], "dec": pick["dec"],
                         "kind": "star", "field": ""})


def sfft_native(image_path, det):
    name = pathlib.Path(image_path).name[33:].replace("_ooi_", "_xxx_").split(".fits")[0]
    for run in ("debass-sample-20261217", "debass-recovery-20261220"):
        path = RUNS / run / "inputs/ledger" / f"{name}.json"
        if path.exists():
            entry = json.loads(path.read_text()).get(det)
            if entry:
                return entry
    return {}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--only", type=int, nargs="+")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    targets = tg.read_targets(HERE / "targets_sn.csv").set_index("name", drop=False)
    exposures = tg.read_exposures(HERE / "exposures.csv").set_index("expnum", drop=False)
    pairs = pd.read_csv(HERE / "pairs.csv.gz", low_memory=False).set_index(["name", "expnum"])
    recipe = staging.Recipe()
    config, cache = recipe.config(), staging.make_catalogue_cache()
    print("recipe", recipe.id, flush=True)
    rows = []
    for name, expnum in TRIALS:
        if args.only and expnum not in args.only:
            continue
        pair, exposure, sn = pairs.loc[(name, expnum)], exposures.loc[expnum], targets.loc[name]
        det = pair["det"]
        table = pd.concat([sn.to_frame().T, star_targets(pair, sn, config, recipe, cache)], ignore_index=True)
        table["ra"], table["dec"] = table["ra"].astype(float), table["dec"].astype(float)
        row = dict(name=name, expnum=expnum, det=det, band=pair["band"], exptime=pair["exptime"], dec=round(sn["dec"], 1))
        t0 = time.time()
        try:
            ledger = staging.stage_exposure(exposure, table, OUT / f"shard_{expnum}_{det}.h5", recipe, detectors=[det],
                                            cache=cache, star_table_path=OUT / f"zpstars_{expnum}_{det}.parquet")
            row |= ledger["ccds"].get(det, {"status": "CCD not found"})
        except Exception as exc:
            row |= dict(status="exception", reason=repr(exc)[:300])
            traceback.print_exc()
        row["wall"] = round(time.time() - t0, 1)
        sfft = sfft_native(exposure["image_path"], det)
        row |= dict(sfft_zp=sfft.get("zp"), sfft_src=sfft.get("calsrc"), sfft_status=sfft.get("status"),
                    sfft_fwhm=sfft.get("fwhm"))
        rows.append(row)
        print(json.dumps(row, default=str), flush=True)
    if not args.only:
        pd.DataFrame(rows).to_csv(OUT / "trials.csv", index=False)


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    main()

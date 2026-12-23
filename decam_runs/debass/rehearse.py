#!/usr/bin/env python
"""End-to-end rehearsal of the DEBASS chain on a few supernova fields, one process: stage, merge, fit, gates.

    rehearse.py [--max-anchors 30] <supernova> [...]       (environment and PYTHONPATH: README_lists.txt)

Stages the supernova's CCD in all exposures of its light window and in up to --max-anchors others, spread evenly over
bands and time, with the stars, blanks and fakes of that site. Then the command lines of the real jobs run on the result.
Only stars, blanks and fakes are fitted. Output in /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass/rehearsal/.
Finished shards are kept, so the script can be run again.
"""

import argparse
import json
import os
import pathlib
import resource
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from campari.decam import fakes, staging
from campari.decam import targets as tg

HERE = pathlib.Path(__file__).resolve().parent
OUT = pathlib.Path("/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/debass/rehearsal")


def choose(pairs, max_anchors):
    """All usable in-window exposures and an even choice of anchors."""
    pairs = pairs[(pairs["edge_px"] >= 33) & ~pairs["det"].isin(["S7", "S30", "N30"])]
    inside = pairs[pairs["in_window"]]
    parts = [inside]
    for _, g in pairs[~pairs["in_window"]].sort_values("mjd").groupby("band"):
        n = int(np.ceil(max_anchors / 4))
        parts.append(g.iloc[np.unique(np.linspace(0, len(g) - 1, min(n, len(g))).round().astype(int))])
    return pd.concat(parts)


def run(*command):
    print("+", " ".join(map(str, command)), flush=True)
    t0 = time.time()
    code = subprocess.run([sys.executable, "-s", "-m", *map(str, command)], cwd="/tmp").returncode
    print(f"  exit {code}, {time.time() - t0:.0f} s", flush=True)
    return code


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("supernovae", nargs="+")
    ap.add_argument("--max-anchors", type=int, default=30)
    ap.add_argument("--recipe", default=str(HERE / "recipe.yaml") if (HERE / "recipe.yaml").exists() else None)
    args = ap.parse_args()
    shards, bundles, fits = (OUT / d for d in ("shards", "bundles", "fits"))
    (shards / "fakes").mkdir(parents=True, exist_ok=True)
    recipe = staging.Recipe.from_yaml(args.recipe) if args.recipe else staging.Recipe()
    print("recipe", recipe.id, args.recipe or "(default)", flush=True)

    # The rehearsal keeps its own copy of plan and windows: the lists may be rebuilt later.
    if not (OUT / "fakes").exists():
        shutil.copytree(HERE / "fakes", OUT / "fakes")
        shutil.copy(HERE / "windows_real.csv", OUT)
    plan = fakes.read_plan(OUT / "fakes")
    site_of = {**{n: n for n in args.supernovae}, **dict(zip(plan.table["name"], plan.table["site"]))}
    for kind in ("star", "blank"):
        t = pd.read_csv(HERE / f"targets_{kind}.csv", dtype={"name": str, "site": str})
        site_of.update(zip(t["name"], t["site"]))
    everything = tg.read_targets(HERE / "targets_all.csv")
    everything["site"] = everything["name"].map(site_of)
    everything = everything[everything["site"].isin(args.supernovae)]
    tg.write_targets(OUT / "targets.csv", everything)
    everything.loc[everything["kind"] != "sn", "name"].to_csv(OUT / "names.txt", index=False, header=False)

    exposures = tg.read_exposures(HERE / "exposures_run.csv.gz").set_index("expnum", drop=False)
    pairs = pd.read_csv(HERE / "pairs.csv.gz", dtype={"name": str, "proposal": str, "in_window": str})
    pairs["in_window"] = pairs["in_window"] == "True"
    cache, log = staging.make_catalogue_cache(), []
    for sn in args.supernovae:
        todo = choose(pairs[(pairs["name"] == sn) & pairs["expnum"].isin(exposures.index)], args.max_anchors)
        mine = everything[everything["site"] == sn]
        print(f"{sn}: {len(todo)} exposures, {len(mine)} targets", flush=True)
        for p in todo.itertuples():
            shard = shards / f"shard_{p.expnum}.h5"
            if shard.exists():
                continue
            t0 = time.time()
            ledger = staging.stage_exposure(
                exposures.loc[p.expnum], mine[list(tg.TARGET_COLUMNS)], shard, recipe, detectors=[p.det], cache=cache,
                star_table_path=shards / "zpstars" / f"zpstars_{p.expnum}.parquet", fake_plan=plan,
                truth_path=shards / "fakes" / f"faketruth_{p.expnum}.parquet")
            note = ledger["ccds"].get(p.det, {"status": "CCD without target"})
            note = {k: v for k, v in note.items() if k != "seconds"}
            log.append(dict(name=sn, expnum=p.expnum, band=p.band, exptime=p.exptime, in_window=p.in_window,
                            seconds=round(time.time() - t0, 1), **note))
            print(json.dumps(log[-1], default=str), flush=True)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    if log:
        old = pd.read_csv(OUT / "staging.csv", dtype={"name": str}) if (OUT / "staging.csv").exists() else None
        pd.concat([old, pd.DataFrame(log)]).to_csv(OUT / "staging.csv", index=False)
    print(f"staging done, peak memory {peak:.1f} GB", flush=True)

    os.environ["OMP_NUM_THREADS"] = "1"
    windows = [OUT / "windows_real.csv", OUT / "fakes/windows_fake.csv"]
    names = OUT / "names.txt"
    steps = [("campari.decam.bundle", "index", "--shards", shards, "--out", OUT / "index.npz"),
             ("campari.decam.bundle", "merge", "--index", OUT / "index.npz", "--targets", OUT / "targets.csv", "--out-dir",
              bundles)]
    fit = ("campari.decam.fit_batch", "--bundles", bundles, "--windows", *windows, "--fake-truth", shards / "fakes",
           "--names-file", names, "--config", HERE / "fit_config.yaml", "--min-epochs", 5, "--min-anchor-epochs", 2)
    steps += [(*fit, "--fit-position", "joint", "--out-dir", fits),
              (*fit, "--no-reject", "--no-error-model", "--fit-position", "none", "--out-dir", OUT / "fits_plain")]
    for directory in (fits, OUT / "fits_plain"):
        steps.append(("campari.decam.gates", "--fits", directory, "--targets", OUT / "targets.csv", "--stars",
                      HERE / "targets_star.csv", "--fake-truth", shards / "fakes", "--zpstars", shards / "zpstars",
                      "--shards", shards, "--out-dir", OUT / f"gates_{directory.name}"))
    for step in steps:
        run(*step)


if __name__ == "__main__":
    main()

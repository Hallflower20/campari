# DECam SMP staging runs

`run_staging.py` is a per-node driver for `python -m campari.decam.staging` (one process per exposure).
The pilot (DES S1 + C3, 4,201 exposures) lives in `pilot_s1_c3/`.

| Output | Location (`/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/`) |
|---|---|
| shards, zeropoint stars | `shards/shard_<expnum>.h5`, `shards/zpstars/` |
| SLURM logs | `logs/slurm-*.out` |
| per-exposure logs | `logs/exposures/<expnum>.log` |
| per-node summaries (expnum, status, seconds, time) | `logs/summary/*.tsv` |
| claims, failure markers | `logs/claims/`, `logs/failed/<expnum>` |

## Run

    P=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3
    sbatch $P/stage_smoke.sbatch      # debug, 1 node, test of the chain (below)
    sbatch $P/stage_pilot.sbatch      # regular, 8 one-node array tasks, 5 h

## Smoke job

`stage_smoke.sbatch` (debug QoS, one node, 30 minutes) tests the driver-to-staging chain, per-CCD speed, memory
and the file systems with 150 concurrent processes, on only 12 CCDs per exposure
(N4 N11 N9 N23 N7 N29 S4 S10 S12 S21 S1 S31). Its exposure list, `pilot_s1_c3/exposures_smoke.csv`, starts with
101 exposures spread over both fields, all four bands and all five seasons, followed by every remaining S1
exposure. One job does not finish the list: submit the script again to continue, and after a few jobs the targets
on those 12 CCDs have complete S1 light curves. The shards hold only those CCDs, so everything goes under
`.../pilot_s1_c3/smoke/{shards,logs}/` and never counts toward the pilot. The SLURM log ends with the shard and
failure counts, min/median/max seconds per exposure, and a `MEMORY` line. Per-CCD step times are in each shard's
`ledger` attribute. The log directory must exist before submission. After a change of staging recipe, empty
`smoke/shards` before running again.

## Resume

Submit the same script again: exposures with a shard are skipped. An exposure that failed is retried by the next
job, three times at most (`--retry-failed` overrides). After a hard node failure, claims are taken over once they
are 15 minutes old. Shards are skipped by existence only: after a change of the staging recipe, use a new output
directory.

## Progress

    R=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3; echo "shards $(ls $R/shards | grep -c '^shard_')/4201  failed $(ls $R/logs/failed 2>/dev/null | wc -l)  in flight $(ls $R/logs/claims 2>/dev/null | wc -l)"

Dry run of one array task's share (writes nothing):

    E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam; $E/bin/python -s $P/../run_staging.py --exposures $P/exposures_default.csv --targets $P/targets_all.csv --out-dir /tmp/none --log-dir /tmp/none --slice 0/8 --dry-run

# After staging: merge and fit

Sequence, per area: **stage -> merge -> fit**. Start each step when the previous one has finished; a merge of an
incomplete set of shards works, but its bundles are rebuilt when more shards arrive.

| Area | Stage | Merge | Fit | Directory under `.../smp/pilot_s1_c3/` |
|---|---|---|---|---|
| smoke (real targets, 12 CCDs) | `stage_smoke.sbatch` | `merge_smoke.sbatch` | `fit_smoke.sbatch` | `smoke/` |
| pilot (all targets and fakes) | `stage_pilot.sbatch` | `merge_pilot.sbatch` | `fit_pilot.sbatch` | (top) |

Each area holds `shards/`, `index.npz`, `bundles/<name>.h5`, `fits/` (one set of files per target and band,
`summary.csv`) and `logs/` (`slurm-*.out`, `merge_<job>/`, `fit_<job>_<task>/`).

    P=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3
    $P/../make_snapshot.sh                  # prints .../pkg_snapshots/campari-<sha8>
    # set CAMPARI_SNAPSHOT_NAME=campari-<sha8> in merge_*.sbatch and fit_*.sbatch
    sbatch $P/merge_smoke.sbatch            # debug, 1 node
    sbatch $P/fit_smoke.sbatch              # debug, 1 node
    sbatch $P/merge_pilot.sbatch            # regular, 1 node, 4 h
    sbatch $P/fit_pilot.sbatch              # regular, 4 one-node array tasks, 6 h

## Snapshots

Merge and fit import campari from a read-only `git archive` of one commit, never from the working tree.
`make_snapshot.sh` archives HEAD and refuses if there are uncommitted changes under `campari/`
(`--allow-dirty` archives HEAD anyway, without them). The fit scripts refuse a snapshot without the
`--fake-truth` option. `decam_cosmology` is the same frozen copy that staging uses (`post_env.sh`).

## Needed by the fit

`pilot_s1_c3/windows_real.csv`, for the pilot also `pilot_s1_c3/fakes/windows_fake.csv` and the truth tables
`shards/fakes/faketruth_*.parquet` written by staging with fake injection. Without truth tables the pilot fit stops;
`FIT_SKIP_FAKES=1` fits the real targets only. Bundles whose target has no window are not fitted (the job prints
both counts). The config is the packaged `decam_config.yaml` of the snapshot; an output directory holds one config.

## Resume and tune

Submit the same script again. Merge skips bundles already built from the same set of shards; fit skips fits
marked done with the same window and staging recipe, and redoes failed and skipped ones. For the pilot fit,
resubmit the whole array. Settings: `sbatch --export=ALL,FIT_PROCS=8,FIT_WORKERS=12 --time=...` (processes per
node, workers per process); `MERGE_CHUNK` (targets per chunk, default 25; memory grows with it).

The last lines of the SLURM log are `MERGE slices_failed=... bundles=... targets_with_stamps=...` and
`FIT attempted=... succeeded=... failed=... skipped=... already_done=... processes_died=...`. A fit job exits
non-zero only if a process died; failed fits are listed in the per-process logs and in `fits/summary.csv`.

# Environment and paths shared by the pilot staging jobs. Source, do not execute.
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CALIBRATION_ROOT=/global/cfs/cdirs/desicollab/users/xhall/CATALOGS
export SFFT_ROOT=/global/cfs/cdirs/desicollab/users/xhall/GitHub/sfft_archive
# The environment and the code snapshots are read through /dvs_ro, NERSC's cached read-only mount of CFS:
# Python start-up from /global/cfs is slow on compute nodes (about 200 s per process in the first smoke job).
# Everything read this way is immutable (the environment and read-only snapshots), so the cache cannot go stale.
E=/dvs_ro/cfs/cdirs/desicollab/users/xhall/envs/campari-decam
export PATH=$E/bin:$PATH
# Frozen, read-only copy of the decam_cosmology source. The staging recipe id includes a digest of that
# package, so the whole run must import one fixed state of it; the live repository may be edited meanwhile.
PACKAGE_SNAPSHOT=$E/pkg_snapshots/decam_cosmology-1ba6e3768d18
# Frozen copy of the campari package at one commit (git archive), so that a running job never imports a
# half-edited file from the working tree.
CAMPARI_SNAPSHOT=$E/pkg_snapshots/campari-1167747a
EXPECTED_RECIPE=SMPSTAGE1_d48cada92778
export PYTHONPATH=$CAMPARI_SNAPSHOT:$PACKAGE_SNAPSHOT
REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari
PILOT=$REPO/decam_runs/pilot_s1_c3
RUN=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3

# Pilot exposure list and directories. A script that needs another area reassigns these after sourcing (never taken from the caller).
EXPOSURES=$PILOT/exposures_default.csv
TARGETS=$PILOT/targets_all.csv
OUT_DIR=$RUN/shards
LOG_DIR=$RUN/logs
# Shared on-disk catalogue cache. Empty = off. Its entries are keyed per exposure cone, so different exposures
# of one field do not share them: it only helps when an exposure is staged again.
CATALOGUE_CACHE=

# run_driver [extra driver arguments]: forwards the walltime SIGTERM to the driver and waits for its tally.
run_driver() {
    echo "node $(hostname)  job ${SLURM_JOB_ID:-none}  start $(date -Is)"
    local recipe
    # -P: do not put the current directory on sys.path, so campari comes from the snapshot.
    recipe=$("$E/bin/python" -s -P -c "import campari, decam_cosmology; from campari.decam.staging import Recipe; print(campari.__file__); print(decam_cosmology.__file__); print(Recipe().id)" 2>/dev/null | tail -3)
    echo "imports and staging recipe:"; echo "$recipe"
    recipe=$(echo "$recipe" | tail -1)
    echo "expected recipe $EXPECTED_RECIPE  targets $TARGETS  exposures $EXPOSURES"
    if [ "$recipe" != "$EXPECTED_RECIPE" ]; then
        echo "recipe id differs from the one this run was set up for: refusing to start"; return 4
    fi
    local cache_args=()
    if [ -n "$CATALOGUE_CACHE" ]; then mkdir -p "$CATALOGUE_CACHE"; cache_args=(--catalogue-cache "$CATALOGUE_CACHE"); fi
    (cd /tmp && exec "$E/bin/python" -s -P "$REPO/decam_runs/run_staging.py" \
        --exposures "$EXPOSURES" --targets "$TARGETS" "${cache_args[@]}" \
        --out-dir "$OUT_DIR" --log-dir "$LOG_DIR" --deadline "${SLURM_JOB_END_TIME:-0}" "$@") &
    local pid=$!
    trap 'echo "SIGTERM $(date -Is)"; kill -TERM $pid 2>/dev/null' TERM
    wait $pid; local rc=$?
    while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done
    echo "node $(hostname)  end $(date -Is)  driver exit $rc"
    return $rc
}

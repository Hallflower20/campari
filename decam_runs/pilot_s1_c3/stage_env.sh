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
PACKAGE_SNAPSHOT=$E/pkg_snapshots/decam_cosmology-3b92d2d91a69
# Frozen copy of the campari package at one commit (git archive), so that a running job never imports a
# half-edited file from the working tree. Each job script sets CAMPARI_SNAPSHOT_NAME before sourcing this.
CAMPARI_SNAPSHOT=$E/pkg_snapshots/${CAMPARI_SNAPSHOT_NAME:?set CAMPARI_SNAPSHOT_NAME}
EXPECTED_RECIPE=SMPSTAGE1_b50c6f9e8471
export PYTHONPATH=$CAMPARI_SNAPSHOT:$PACKAGE_SNAPSHOT
PILOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=${REPO:-$(cd "$PILOT/../.." && pwd -P)}
RUN=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3

# Pilot exposure list and directories. A script that needs another area reassigns these after sourcing (never taken from the caller).
EXPOSURES=$PILOT/exposures_default.csv
TARGETS=$PILOT/targets_all.csv
OUT_DIR=$RUN/shards
LOG_DIR=$RUN/logs
# Shared on-disk catalogue cache. Empty = off. Its entries are keyed per exposure cone, so different exposures
# of one field do not share them: it only helps when an exposure is staged again.
CATALOGUE_CACHE=
# Directory of a fake plan (campari.decam.fakes), whose fakes are injected. Empty = none.
FAKE_PLAN=

# run_driver [extra driver arguments]: forwards the walltime SIGTERM to the driver and waits for its tally.
run_driver() {
    echo "node $(hostname)  job ${SLURM_JOB_ID:-none}  start $(date -Is)"
    echo "targets $TARGETS  exposures $EXPOSURES  fake plan ${FAKE_PLAN:-none}"
    # A missing snapshot would silently fall back to the installed (live) campari.
    [ -d "$CAMPARI_SNAPSHOT/campari" ] || { echo "no snapshot $CAMPARI_SNAPSHOT: refusing to start" >&2; return 2; }
    local extra=()
    if [ -n "$CATALOGUE_CACHE" ]; then mkdir -p "$CATALOGUE_CACHE"; extra+=(--catalogue-cache "$CATALOGUE_CACHE"); fi
    if [ -n "$FAKE_PLAN" ]; then extra+=(--fake-plan "$FAKE_PLAN"); fi
    # The driver checks the recipe id itself. -P: the current directory stays off sys.path, so campari comes from
    # the snapshot. DRIVER_ARGS adds options from the caller, e.g. DRIVER_ARGS=--dry-run or --restage-mismatched.
    (cd /tmp && exec "$E/bin/python" -s -P "$REPO/decam_runs/run_staging.py" \
        --exposures "$EXPOSURES" --targets "$TARGETS" --expected-recipe "$EXPECTED_RECIPE" "${extra[@]}" \
        --out-dir "$OUT_DIR" --log-dir "$LOG_DIR" --deadline "${SLURM_JOB_END_TIME:-0}" "$@" ${DRIVER_ARGS:-}) &
    local pid=$!
    trap 'echo "SIGTERM $(date -Is)"; kill -TERM $pid 2>/dev/null' TERM
    wait $pid; local rc=$?
    while kill -0 $pid 2>/dev/null; do wait $pid; rc=$?; done
    echo "node $(hostname)  end $(date -Is)  driver exit $rc"
    return $rc
}

# Shards, failures, seconds per exposure of this job. For test areas.
smoke_report() {
    echo "=== smoke report"
    echo "shards present: $(ls "$OUT_DIR" 2>/dev/null | grep -c '^shard_') (of $(($(wc -l < "$EXPOSURES") - 1)))"
    echo "failed markers: $(ls "$LOG_DIR/failed" 2>/dev/null | wc -l)"
    # Summary files are <host>.<jobid>.tsv: expnum, status, seconds, time.
    cat "$LOG_DIR"/summary/*."${SLURM_JOB_ID}".tsv 2>/dev/null | sort -t$'\t' -k3,3n | awk -F'\t' '
        $2 == "ok" { s[++n] = $3; next }
        { bad[$2]++ }
        END {
            if (n) printf "seconds per ok exposure: n=%d min=%d median=%.0f max=%d\n",
                          n, s[1], (s[int((n + 1) / 2)] + s[int(n / 2) + 1]) / 2, s[n]
            else print "no exposure finished"
            for (k in bad) print "not ok:", k, bad[k]
        }'
    echo "memory: see the MEMORY line above"
}

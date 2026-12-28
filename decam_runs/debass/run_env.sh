# Settings of the DEBASS run area, for the stage, merge, fit and gates jobs. Source, do not execute.
# The pilot's scripts do the work (stage_env.sh, merge_run.sh, fit_run.sh); this file gives them the DEBASS paths.
#
# Snapshot of the campari package (decam_runs/make_snapshot.sh). It must know every key of recipe.yaml, and all steps of
# one run must use snapshots that give the same recipe id.
CAMPARI_SNAPSHOT_NAME=${DEBASS_SNAPSHOT:-campari-81af7232}
DEBASS=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=${REPO:-$(cd "$DEBASS/../.." && pwd -P)}
PILOT_SCRIPTS=$REPO/decam_runs/pilot_s1_c3
source "$PILOT_SCRIPTS/stage_env.sh"
unset PILOT EXPECTED_RECIPE OUT_DIR LOG_DIR            # the pilot's own; nothing below may fall back on them
# Pin DEBASS to the exact same BFC2 decam_cosmology snapshot as DES-SN5YR freeze-3 (RECIPE_ID SMPSTAGE1_721a7384aa8f).
PACKAGE_SNAPSHOT=$E/pkg_snapshots/${DEBASS_DECAM_COSMOLOGY_SNAPSHOT:-decam_cosmology-3b92d2d91a69}
export PYTHONPATH=$CAMPARI_SNAPSHOT:$PACKAGE_SNAPSHOT
PYTHON=("$E/bin/python" -s -P)

RUN=${DEBASS_RUN:-/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/debass}
AREA=debass BASE=$RUN
SHARDS=$RUN/shards INDEX=$RUN/index.npz BUNDLES=$RUN/bundles LOGS=$RUN/logs
FITS=${DEBASS_FITS:-$RUN/${FITS_NAME:-fits_freeze3}}
GATES=${DEBASS_GATES:-$RUN/${GATES_NAME:-gates_freeze3}}
TRUTH=$RUN/faketruth.parquet
TARGETS=$DEBASS/targets_all.csv
TARGET_LISTS=("$TARGETS")
WINDOW_TABLES=("${DEBASS_WINDOWS_REAL:-$DEBASS/windows_real_freeze3.csv}" "$DEBASS/fakes/windows_fake.csv")
FAKE_PLAN=$DEBASS/fakes
RECIPE=$DEBASS/recipe.yaml
FIT_CONFIG=${FIT_CONFIG:-$DEBASS/freeze3.yaml}

# The exposure list is kept compressed in the repository. The driver needs plain CSV: a node-local copy.
unpack_exposures() {
    EXPOSURES=$(mktemp -d /tmp/debass_lists.XXXXXX)/exposures_run.csv
    EXPOSURE_LIST=$EXPOSURES
    gzip -dc "$DEBASS/exposures_run.csv.gz" > "$EXPOSURES" && [ -s "$EXPOSURES" ] ||
        { echo "cannot unpack $DEBASS/exposures_run.csv.gz" >&2; return 2; }
    trap 'rm -rf "$(dirname "$EXPOSURES")"' EXIT
}

# Sets EXPECTED_RECIPE to the id of recipe.yaml under this snapshot. The first staging job records it in the run area;
# a later one refuses to start if recipe or snapshot have changed since. (Move RECIPE_ID away to start over.)
expected_recipe() {
    [ -s "$RECIPE" ] || { echo "no recipe $RECIPE" >&2; return 2; }
    [ -d "$CAMPARI_SNAPSHOT/campari" ] || { echo "no snapshot $CAMPARI_SNAPSHOT" >&2; return 2; }
    [ -d "$PACKAGE_SNAPSHOT/decam_cosmology" ] || { echo "no snapshot $PACKAGE_SNAPSHOT" >&2; return 2; }
    EXPECTED_RECIPE=$(cd /tmp && "${PYTHON[@]}" -c 'import sys
from campari.decam.staging import Recipe
print(Recipe.from_yaml(sys.argv[1]).id)' "$RECIPE") || { echo "$RECIPE does not load" >&2; return 2; }
    if [ -s "$RUN/RECIPE_ID" ]; then
        [ "$(cat "$RUN/RECIPE_ID")" = "$EXPECTED_RECIPE" ] ||
            { echo "recipe id $EXPECTED_RECIPE, but this run began with $(cat "$RUN/RECIPE_ID")" >&2; return 4; }
    elif [[ " ${DRIVER_ARGS:-} " != *" --dry-run "* ]]; then
        mkdir -p "$RUN" && echo "$EXPECTED_RECIPE" > "$RUN/RECIPE_ID"
    fi
}

start_report() {
    echo "node $(hostname)  job ${SLURM_JOB_ID:-none}  area $AREA  start $(date -Is)"
    [ -d "$CAMPARI_SNAPSHOT/campari" ] || { echo "no snapshot $CAMPARI_SNAPSHOT" >&2; return 2; }
    [ -d "$PACKAGE_SNAPSHOT/decam_cosmology" ] || { echo "no snapshot $PACKAGE_SNAPSHOT" >&2; return 2; }
    (cd /tmp && "${PYTHON[@]}" -c 'import campari, decam_cosmology
print("campari", campari.__file__); print("decam_cosmology", decam_cosmology.__file__)')
}

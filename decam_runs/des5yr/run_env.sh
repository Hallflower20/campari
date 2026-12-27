# Settings of one field of the DES-SN 5-year run, for the stage, merge, fit and gates jobs. Source, do not execute.
# The pilot's scripts do the work (stage_env.sh, merge_run.sh, fit_run.sh); this file gives them the field's paths.
#
#     DES5YR_FIELD   C1 C2 E1 E2 S2 X1 X2 (shallow) or X3 (deep); required. S1 and C3 are the pilot's.
#     run area       /pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/des5yr/<field>/     lists: <field>/ next to this file
#
# The staging recipe is the default one and stage_env.sh's EXPECTED_RECIPE (SMPSTAGE1_b50c6f9e8471) is kept: the
# driver refuses to start under any other id.
CAMPARI_SNAPSHOT_NAME=${DES5YR_SNAPSHOT:-campari-81af7232}
DES5YR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=${REPO:-$(cd "$DES5YR/../.." && pwd -P)}
PILOT_SCRIPTS=$REPO/decam_runs/pilot_s1_c3
case "${DES5YR_FIELD:-}" in
    C1|C2|E1|E2|S2|X1|X2) DEPTH=shallow ;;
    X3) DEPTH=deep ;;
    *) echo "set DES5YR_FIELD to one of C1 C2 E1 E2 S2 X1 X2 X3 (got '${DES5YR_FIELD:-}')" >&2; return 2 ;;
esac
source "$PILOT_SCRIPTS/stage_env.sh"
unset PILOT OUT_DIR LOG_DIR                            # the pilot's own; nothing below may fall back on them
PYTHON=("$E/bin/python" -s -P)

LISTS=$DES5YR/$DES5YR_FIELD
RUN=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/des5yr/$DES5YR_FIELD
AREA=des5yr_$DES5YR_FIELD BASE=$RUN
SHARDS=$RUN/shards INDEX=$RUN/index.npz BUNDLES=$RUN/bundles LOGS=$RUN/logs
FITS=${DES5YR_FITS:-$RUN/${FITS_NAME:-fits_freeze3}}
GATES=${DES5YR_GATES:-$RUN/${GATES_NAME:-gates_freeze3}}
TRUTH=$RUN/faketruth.parquet
TARGETS=$LISTS/targets_all.csv
TARGET_LISTS=("$TARGETS")
WINDOW_TABLES=("${DES5YR_WINDOWS_REAL:-$LISTS/windows_real_freeze3.csv}" "$LISTS/fakes/windows_fake.csv")
FAKE_PLAN=$LISTS/fakes
for f in "$TARGETS" "${WINDOW_TABLES[@]}" "$FAKE_PLAN/fakes.parquet"; do
    [ -s "$f" ] || { echo "no list $f (build_lists.py $DES5YR_FIELD)" >&2; return 2; }
done

# The exposure list (default_use) is kept compressed in the repository. The driver needs plain CSV: a node-local copy.
unpack_exposures() {
    EXPOSURES=$(mktemp -d /tmp/des5yr_lists.XXXXXX)/exposures_default.csv
    EXPOSURE_LIST=$EXPOSURES
    trap 'rm -rf "$(dirname "$EXPOSURES")"' EXIT
    gzip -dc "$LISTS/exposures_default.csv.gz" > "$EXPOSURES" && [ -s "$EXPOSURES" ] ||
        { echo "cannot unpack $LISTS/exposures_default.csv.gz" >&2; return 2; }
}

start_report() {
    echo "node $(hostname)  job ${SLURM_JOB_ID:-none}  area $AREA  start $(date -Is)"
    # A missing snapshot would silently fall back to the installed (live) campari.
    [ -d "$CAMPARI_SNAPSHOT/campari" ] || { echo "no snapshot $CAMPARI_SNAPSHOT" >&2; return 2; }
    (cd /tmp && "${PYTHON[@]}" -c 'import campari, decam_cosmology
print("campari", campari.__file__); print("decam_cosmology", decam_cosmology.__file__)')
}

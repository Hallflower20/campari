#!/bin/bash
#SBATCH --job-name=smp-scan-posdeep
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=03:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/position/logs/slurm-%x-%j.out
# Position fit of faint deep-field fakes, whose windows hold hundreds of epochs without light: do the weights from the
# light curve (variants "new" and "final") help over "wide"? Refits the injected fakes of scan/names_position_deep.txt
# (field C3, no supernova candidates) from the pilot's bundles into $OUT/fits_<variant>_<sigma>/, and prints the
# comparison. Variants and errors of the input position as in scan_position_smoke_fakes.sbatch.
#   CAMPARI_SNAPSHOT_NAME=campari-<name> decam_runs/run_interactive.sh \
#       decam_runs/pilot_s1_c3/scan_position_deep.sbatch 120
{  # read to the closing brace before anything runs, so that an edit cannot change a running job
: "${CAMPARI_SNAPSHOT_NAME:?set it to a snapshot that has gate_after_fit}"
AREA=pilot
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
grep -q gate_after_fit "$CAMPARI_SNAPSHOT/campari/decam/position.py" ||
    { echo "$CAMPARI_SNAPSHOT has no gate_after_fit: make a snapshot of a newer commit" >&2; exit 2; }
"${PYTHON[@]}" "$PILOT/scan/make_position_configs.py" --check \
    --config "$CAMPARI_SNAPSHOT/campari/decam/decam_config.yaml" || exit 2
NAMES=$PILOT/scan/names_position_deep.txt
OUT=${SCAN_OUT:-/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/position/deep}
LOGS=$OUT/logs
mkdir -p "$LOGS"

status=0
for run in ${SCAN_RUNS:-today:0 final:0 today:1.0 final:1.0}; do
    variant=${run%%:*} sigma=${run##*:}
    (
        FITS=$OUT/fits_${variant}_$sigma
        if [ "$variant" != today ]; then FIT_CONFIG=$PILOT/scan/config_position_$variant.yaml; fi
        FIT_EXTRA_ARGS="--reject --fit-position joint --error-model"
        if [ "$sigma" != 0 ]; then
            FIT_EXTRA_ARGS+=" --validate-position-error $sigma --validate-position-seed 1"
        fi
        FIT_NAME_REGEX="^($(paste -sd'|' "$NAMES"))\$"
        # A deep-field target needs up to 6 GB, and a node has 512 GB.
        FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-8} FIT_TASK=0 FIT_TASKS=1
        echo "=== $variant, input error $sigma px  $(date -Is)"
        source "$PILOT/fit_run.sh"
    ) || status=1
done

runs=()
for sigma in 0 1.0; do
    for variant in today wide new final; do
        folder=$OUT/fits_${variant}_$sigma
        [ -d "$folder" ] && runs+=("${variant}_$sigma=$folder")
    done
done
cd /tmp
"${PYTHON[@]}" "$PILOT/scan/position_scan_report.py" --reference "$OUT/fits_today_0" --fakes "$SHARDS/fakes" \
    --plan "$PILOT/v2/fakes/fakes.parquet" --out "$OUT/report" --workers 32 "${runs[@]}" || status=1
exit $status
}

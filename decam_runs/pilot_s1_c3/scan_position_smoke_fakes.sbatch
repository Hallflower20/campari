#!/bin/bash
#SBATCH --job-name=smp-scan-position
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=04:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/position/logs/slurm-%x-%j.out
# Settings of the position fit, compared on the smoke_fakes bundles: refits fakes, blank positions and calibration stars
# (never supernova candidates) into $OUT/fits_<variant>_<sigma>/, then prints the comparison.
# All runs have rejection, the joint position fit and the error model, as in the pilot. Variants:
#   today    the packaged settings
#   gate     S/N limit tested after the fit instead of at the input position
#   wide     gate, and positions accepted up to 3.5 px from the input instead of 2 px
#   new      wide, and epochs weighted by the light their neighbours in time show
#   snr12    new, and an S/N limit of 12 instead of 15
#   final    snr12, and up to 40 instead of 20 steps: the proposed settings
#   forced   new without the S/N and uncertainty limits: what those protect faint fakes and blank sky from
# scan/config_position_<variant>.yaml holds the settings, written by scan/make_position_configs.py.
# <sigma> is the Gaussian error per axis, in pixels, given to the input positions (seed 1): 0, 0.3 or 1.0. The errors of
# a target are the same in all variants, and those of 0.3 and 1.0 px point the same way.
#
# Give it the name of a code snapshot, and in SCAN_RUNS what to run; finished fits are kept on a rerun:
#   CAMPARI_SNAPSHOT_NAME=campari-<name> SCAN_RUNS="today:1.0 new:1.0" \
#       decam_runs/run_interactive.sh decam_runs/pilot_s1_c3/scan_position_smoke_fakes.sbatch 120
# About 17 minutes per run.
{  # read to the closing brace before anything runs, so that an edit cannot change a running job
: "${CAMPARI_SNAPSHOT_NAME:?set it to a snapshot that has gate_after_fit}"
AREA=smoke_fakes
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
grep -q gate_after_fit "$CAMPARI_SNAPSHOT/campari/decam/position.py" ||
    { echo "$CAMPARI_SNAPSHOT has no gate_after_fit: make a snapshot of a newer commit" >&2; exit 2; }
"${PYTHON[@]}" "$PILOT/scan/make_position_configs.py" --check \
    --config "$CAMPARI_SNAPSHOT/campari/decam/decam_config.yaml" || exit 2

OUT=${SCAN_OUT:-/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/dev/position/smoke}
LOGS=$OUT/logs
mkdir -p "$LOGS"
SCAN_RUNS=${SCAN_RUNS:-today:0 final:0 today:0.3 final:0.3 today:1.0 final:1.0}
status=0
for run in $SCAN_RUNS; do
    variant=${run%%:*} sigma=${run##*:}
    (
        FITS=$OUT/fits_${variant}_$sigma
        if [ "$variant" != today ]; then FIT_CONFIG=$PILOT/scan/config_position_$variant.yaml; fi
        FIT_EXTRA_ARGS="--reject --fit-position joint --error-model"
        if [ "$sigma" != 0 ]; then
            FIT_EXTRA_ARGS+=" --validate-position-error $sigma --validate-position-seed 1"
        fi
        FIT_NAME_REGEX='^(FAKE_|BLANK_|STAR_)'
        FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-14} FIT_TASK=0 FIT_TASKS=1
        echo "=== $variant, input error $sigma px  $(date -Is)"
        source "$PILOT/fit_run.sh"
    ) || status=1
done

# The comparison covers every finished run, also those of earlier jobs. The reference is today:0.
runs=()
for sigma in 0 0.3 1.0; do
    for variant in today gate wide new snr12 final forced; do
        folder=$OUT/fits_${variant}_$sigma
        [ -d "$folder" ] && runs+=("${variant}_$sigma=$folder")
    done
done
cd /tmp
"${PYTHON[@]}" "$PILOT/scan/position_scan_report.py" --reference "$OUT/fits_today_0" \
    --fakes "$SHARDS/fakes" --plan "$PILOT/fakes/fakes.parquet" --out "$OUT/report" --workers 64 \
    "${runs[@]}" || status=1
exit $status
}

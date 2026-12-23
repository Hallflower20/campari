#!/bin/bash
#SBATCH --job-name=smp-scan-rejpos
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=03:30:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke_fakes/logs/slurm-%x-%j.out
# Validation of pixel/epoch rejection and of the position fit on the smoke_fakes bundles: refit fakes, blank-sky
# positions and calibration stars (never supernova candidates) with each variant into smoke_fakes/fits_<variant>/.
# The reference, smoke_fakes/fits/, has no rejection and fixed, exact positions.
#   reject          rejection on
#   reject_joint    rejection on, position fitted jointly over bands, input positions exact
#   pert_none       input positions moved by 0.3 px per axis (seeded), position fixed
#   pert_band       same input errors, position fitted per band, rejection on
#   pert_joint      same input errors, position fitted jointly over bands, rejection on
CAMPARI_SNAPSHOT_NAME=campari-f99df6fd
AREA=smoke_fakes
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
declare -A OPTS=(
    [reject]="--reject"
    [reject_joint]="--reject --fit-position joint"
    [pert_none]="--validate-position-error 0.3 --validate-position-seed 1"
    [pert_band]="--validate-position-error 0.3 --validate-position-seed 1 --reject --fit-position band"
    [pert_joint]="--validate-position-error 0.3 --validate-position-seed 1 --reject --fit-position joint"
)
status=0
for variant in ${SCAN_VARIANTS:-reject pert_joint pert_none reject_joint pert_band}; do
    (
        FITS=$BASE/fits_$variant
        FIT_EXTRA_ARGS=${OPTS[$variant]}
        FIT_NAME_REGEX='^(FAKE_|BLANK_|STAR_)'
        FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-14} FIT_TASK=0 FIT_TASKS=1
        echo "=== variant $variant  $(date -Is)"
        source "$PILOT/fit_run.sh"
    ) || status=1
done
exit $status

#!/bin/bash
#SBATCH --job-name=smp-scan-spacing
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=03:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke_fakes/logs/slurm-%x-%j.out
# Grid-spacing scan on the smoke_fakes bundles: refit only fakes and blank-sky positions (stars have no grid) with
# each scan/config_spacing_<s>.yaml into smoke_fakes/fits_spacing_<s>/. The packaged default (1.5 px) is already in
# smoke_fakes/fits/. Fit settings are tuned on fakes and blank sky only, never on supernova fluxes.
CAMPARI_SNAPSHOT_NAME=campari-6892812d
AREA=smoke_fakes
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
status=0
for spacing in ${SCAN_SPACINGS:-2.0 1.0 0.75}; do
    (
        FITS=$BASE/fits_spacing_$spacing
        FIT_CONFIG=$PILOT/scan/config_spacing_$spacing.yaml
        FIT_NAME_REGEX='^(FAKE_|BLANK_)'
        FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-14} FIT_TASK=0 FIT_TASKS=1
        echo "=== spacing $spacing  $(date -Is)"
        source "$PILOT/fit_run.sh"
    ) || status=1
done
exit $status

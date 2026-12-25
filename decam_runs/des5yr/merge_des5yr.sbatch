#!/bin/bash
#SBATCH --job-name=smp-merge-des5yr
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=04:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/des5yr/logs/slurm-%x-%j.out
# Index and merge the shards of one field (DES5YR_FIELD) into one bundle per target. One node. Submit again to resume.
# Measured on the pilot (S1 + C3 together): 23.4 million stamps, 41 minutes with 48 processes, peak 444 GB of
# 512 GB, which is too close. X3 has only deep targets (about 3,300 epochs, so every process holds a large chunk at
# once): 32 processes, about 300 GB expected. A shallow field (about 800 epochs per target) keeps 48.
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/des5yr/run_env.sh" || exit 2
unpack_exposures || exit 2
if [ $DEPTH = deep ]; then MERGE_PROCS=${MERGE_PROCS:-32}; else MERGE_PROCS=${MERGE_PROCS:-48}; fi
source "$PILOT_SCRIPTS/merge_run.sh"

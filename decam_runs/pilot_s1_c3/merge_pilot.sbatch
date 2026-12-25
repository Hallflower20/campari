#!/bin/bash
#SBATCH --job-name=smp-merge-pilot
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=04:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/logs/slurm-%x-%j.out
# Index and merge the pilot shards (4 node-hours at most, about 1 expected). Submit again to resume.
# Memory per process: index of 24e6 stamps 1.7 GB (name 52 B + 16 B each), one chunk of 25 C3 targets
# x 3400 epochs x 45 kB = 3.8 GB, temporaries and Python 1 GB: about 6.5 GB, budget 8 GB.
# 48 processes x 8 GB = 384 GB of 512 GB.
CAMPARI_SNAPSHOT_NAME=${CAMPARI_SNAPSHOT_NAME:-campari-2a7110e0}
AREA=pilot
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/pilot_s1_c3/post_env.sh"
MERGE_PROCS=${MERGE_PROCS:-48}
source "$PILOT/merge_run.sh"

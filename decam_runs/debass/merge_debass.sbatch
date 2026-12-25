#!/bin/bash
#SBATCH --job-name=smp-merge-debass
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=03:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/debass/logs/slurm-%x-%j.out
# Index and merge the DEBASS shards into one bundle per target. Submit again to resume.
# Expected well under an hour: 1.5 million stamps in 54,000 shards, 40 GB. The index is read by one process.
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/debass/run_env.sh" || exit 2
unpack_exposures || exit 2
MERGE_PROCS=${MERGE_PROCS:-48}
source "$PILOT_SCRIPTS/merge_run.sh"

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
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/debass/run_env.sh || exit 2
unpack_exposures || exit 2
MERGE_PROCS=${MERGE_PROCS:-48}
source "$PILOT_SCRIPTS/merge_run.sh"

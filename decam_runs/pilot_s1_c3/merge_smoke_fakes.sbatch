#!/bin/bash
#SBATCH --job-name=smp-merge-smoke-fakes
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=00:30:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke_fakes/logs/slurm-%x-%j.out
# Index and merge the smoke_fakes shards and join their fake truth. A few minutes. Submit again to resume.
# Memory: as merge_smoke, 32 processes x 1.5 GB = 48 GB.
CAMPARI_SNAPSHOT_NAME=campari-6892812d
AREA=smoke_fakes
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
MERGE_PROCS=32
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/merge_run.sh

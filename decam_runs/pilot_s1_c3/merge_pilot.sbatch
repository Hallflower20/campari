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
CAMPARI_SNAPSHOT_NAME=campari-6892812d
AREA=pilot
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
MERGE_PROCS=48
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/merge_run.sh

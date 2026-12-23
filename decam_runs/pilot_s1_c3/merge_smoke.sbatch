#!/bin/bash
#SBATCH --job-name=smp-merge-smoke
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=00:30:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke/logs/slurm-%x-%j.out
# Index and merge the smoke shards (0.5 node-hours at most). Submit again to resume.
# Memory: a few hundred thousand stamps of 45 kB; a chunk of 25 targets x 800 epochs is 0.9 GB, so
# 32 processes x 1.5 GB = 48 GB.
CAMPARI_SNAPSHOT_NAME=campari-28100f77
AREA=smoke
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
MERGE_PROCS=32
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/merge_run.sh

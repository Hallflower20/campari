#!/bin/bash
#SBATCH --job-name=smp-fit-smoke
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=00:30:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke/logs/slurm-%x-%j.out
# Fit the smoke bundles on one node (0.5 node-hours at most). Submit again to resume.
# Tunables: sbatch --export=ALL,FIT_PROCS=..,FIT_WORKERS=.. and --time.
CAMPARI_SNAPSHOT_NAME=campari-28100f77
AREA=smoke
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-16} FIT_TASK=0 FIT_TASKS=1
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/fit_run.sh

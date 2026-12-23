#!/bin/bash
#SBATCH --job-name=smp-fit-smoke-fakes
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=01:30:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke_fakes/logs/slurm-%x-%j.out
# Fit the smoke_fakes bundles (real targets and fakes) on one node. Submit again to resume.
# 128 workers x 3.5 GB = 448 GB at most; the smoke fits stayed well inside one node.
CAMPARI_SNAPSHOT_NAME=campari-6892812d
AREA=smoke_fakes
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-16} FIT_TASK=0 FIT_TASKS=1
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/fit_run.sh

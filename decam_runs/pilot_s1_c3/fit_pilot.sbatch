#!/bin/bash
#SBATCH --job-name=smp-fit-pilot
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=06:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/logs/slurm-%x-%A_%a.out
#SBATCH --array=0-3
# Fit the pilot bundles on 4 independent nodes (24 node-hours at most, about 7 expected). Submit all four
# tasks again to resume. Assumes 0.1 s per epoch per fit and at most 3.5 GB per worker (neither
# measured at pilot scale): about 660 core-hours, and 96 workers x 3.5 GB = 336 GB of 512 GB per node.
# Tunables: sbatch --export=ALL,FIT_PROCS=..,FIT_WORKERS=..,FIT_SKIP_FAKES=1 and --time.
CAMPARI_SNAPSHOT_NAME=campari-6892812d
AREA=pilot
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-12} FIT_TASK=$SLURM_ARRAY_TASK_ID FIT_TASKS=4
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/fit_run.sh

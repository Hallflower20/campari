#!/bin/bash
#SBATCH --job-name=smp-stage-pilot
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --array=0-7
#SBATCH --time=05:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/logs/slurm-%x-%A_%a.out
# 8 independent one-node tasks (40 node-hours requested, about 18-20 expected). Resubmit to resume.
CAMPARI_SNAPSHOT_NAME=campari-6892812d
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/stage_env.sh
FAKE_PLAN=$PILOT/fakes    # targets_all.csv holds its fakes
# 120 processes x 3.5 GB (peak seen in the smoke run, before fakes) = 420 GB of 512 GB.
run_driver --workers 120 --slice "${SLURM_ARRAY_TASK_ID:-0}/8" --steal

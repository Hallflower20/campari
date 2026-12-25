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
CAMPARI_SNAPSHOT_NAME=${CAMPARI_SNAPSHOT_NAME:-campari-2a7110e0}
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/pilot_s1_c3/stage_env.sh"
# The pilot uses the corrected (v2) validation lists and their fake plan; the smoke-era lists stay in $PILOT.
TARGETS=$PILOT/v2/targets_all.csv
FAKE_PLAN=$PILOT/v2/fakes
# 110 processes: single processes peaked at 4.0 GB in the smoke run with fakes (440 GB of 512 GB if all did at once;
# the average was under 2 GB). No new process starts below 30 GB free.
# SLICE=i/n comes from run_interactive_nodes.sh; under sbatch the array task id gives the slice.
run_driver --workers "${STAGE_WORKERS:-110}" --slice "${SLICE:-${SLURM_ARRAY_TASK_ID:-0}/8}" --steal

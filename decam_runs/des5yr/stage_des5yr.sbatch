#!/bin/bash
#SBATCH --job-name=smp-stage-des5yr
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=05:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/des5yr/logs/slurm-%x-%j.out
# Stage one field (DES5YR_FIELD), one process per exposure, all CCDs. Submit again to resume.
# Interactive, several nodes sharing the list:  run_interactive_nodes.sh stage_des5yr.sbatch 4 240
# Measured on the pilot: 4,201 exposures (10,902 targets) took 4 nodes x 3.5 h with 110 workers per node and about
# 205 GB peak per node, so about 300 exposures per node-hour: a shallow field (about 800 exposures) 3 node-hours,
# X3 (about 3,000) 11.
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/des5yr/run_env.sh" || exit 2
unpack_exposures || exit 2
OUT_DIR=$SHARDS LOG_DIR=$LOGS
# SLICE=i/n comes from run_interactive_nodes.sh; under sbatch --array=0-(n-1) the task id gives the slice.
run_driver --workers "${STAGE_WORKERS:-110}" --slice "${SLICE:-${SLURM_ARRAY_TASK_ID:-0}/${SLURM_ARRAY_TASK_COUNT:-1}}" --steal

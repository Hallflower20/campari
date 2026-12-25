#!/bin/bash
#SBATCH --job-name=smp-stage-debass
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=08:00:00
#SBATCH --signal=B:TERM@180
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/debass/logs/slurm-%x-%j.out
# Stage the DEBASS exposures, one process per exposure, 1.5 CCDs each on average. Submit again to resume.
# Interactive, several nodes sharing the list:  run_interactive_nodes.sh stage_debass.sbatch 4 240
# Expected 5 to 6 node-hours: 19 s per CCD and 6 s of start-up on a quiet node, half as much again on a full one (as in
# the pilot). Memory: 1.6 GB per process, 240 GB for 150.
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/debass/run_env.sh" || exit 2
unpack_exposures || exit 2
expected_recipe || exit $?
OUT_DIR=$SHARDS LOG_DIR=$LOGS
# Short tasks, so launches must be closer together than the driver's default of 0.5 s.
run_driver --recipe "$RECIPE" --workers "${STAGE_WORKERS:-150}" --stagger 0.15 --exposure-min 5 --timeout-min 40 \
    --slice "${SLICE:-0/1}" --steal

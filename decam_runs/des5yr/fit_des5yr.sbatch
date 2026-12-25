#!/bin/bash
#SBATCH --job-name=smp-fit-des5yr
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=06:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/des5yr/logs/slurm-%x-%j.out
# Fit the bundles of one field (DES5YR_FIELD). Without further settings only stars, blanks and fakes: supernova
# candidates are fitted with DES5YR_FIT_SN=1, once the gates have passed. Submit again to resume.
# Interactive, several nodes:  run_interactive_nodes.sh fit_des5yr.sbatch 4 240   (SLICE=i/n splits the targets)
# Measured on the pilot: a deep-field target (about 3,300 epochs) takes about 470 s and 5.9 GB per worker, a shallow
# one about 115 s and 2.2 GB. Hence 8 processes x 8 workers per node for X3, 8 x 14 for a shallow field.
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/des5yr/run_env.sh" || exit 2
if [ "${DES5YR_FIT_SN:-0}" != 1 ]; then FIT_NAME_REGEX=${FIT_NAME_REGEX:-'^(FAKE_|BLANK_|STAR_)'}; fi
if [ $DEPTH = deep ]; then FIT_WORKERS=${FIT_WORKERS:-8}; else FIT_WORKERS=${FIT_WORKERS:-14}; fi
FIT_PROCS=${FIT_PROCS:-8}
# Freeze-3 settings: freeze3.yaml, rejection, joint position fit, error model, and starting positions from
# <field>/positions_sn_freeze3.csv (both pre-gate and SN passes must share the same positions table digest; no fallback).
FIT_CONFIG=${FIT_CONFIG:-$PILOT_SCRIPTS/freeze3.yaml}
POSITIONS_TABLE=${POSITIONS_TABLE:-$LISTS/positions_sn_freeze3.csv}
[ -s "$POSITIONS_TABLE" ] || { echo "no $POSITIONS_TABLE: build it first with build_positions.py" >&2; exit 2; }
FIT_EXTRA_ARGS=${FIT_EXTRA_ARGS:-"--reject --fit-position joint --error-model --positions $POSITIONS_TABLE"}
# Under run_interactive_nodes.sh, NODE_INDEX and SLICE=i/n give this node's share; under sbatch an array does.
FIT_TASK=${NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
FIT_TASKS=${SLICE:+${SLICE#*/}}; FIT_TASKS=${FIT_TASKS:-${SLURM_ARRAY_TASK_COUNT:-1}}
source "$PILOT_SCRIPTS/fit_run.sh"

#!/bin/bash
#SBATCH --job-name=smp-fit-debass
#SBATCH --account=desi
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=06:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/debass/logs/slurm-%x-%j.out
# Fit the DEBASS bundles. Without further settings only stars, blanks and fakes: supernovae are fitted once the gates
# have passed, with DEBASS_FIT_ALL=1. Submit again to resume. SLICE=i/n (run_interactive_nodes.sh) splits the targets.
# Expected about 1 node-hour: 13 s per fake or blank position for four bands with rejection and joint position.
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/debass/run_env.sh" || exit 2
if [ "${DEBASS_FIT_SN:-${DEBASS_FIT_ALL:-0}}" != 1 ]; then FIT_NAME_REGEX=${FIT_NAME_REGEX:-'^(FAKE_|BLANK_|STAR_)'}; fi
# See freeze3.yaml for the settings (rejection, joint position_2, error_model_2).
FIT_EXTRA_ARGS=${FIT_EXTRA_ARGS:---reject --fit-position joint --error-model --min-epochs 5 --min-anchor-epochs 2}
FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-14}
slice=${SLICE:-0/1}
FIT_TASK=${slice%/*} FIT_TASKS=${slice#*/}
source "$PILOT_SCRIPTS/fit_run.sh"

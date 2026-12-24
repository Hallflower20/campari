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
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/des5yr/run_env.sh || exit 2
if [ "${DES5YR_FIT_SN:-0}" != 1 ]; then FIT_NAME_REGEX=${FIT_NAME_REGEX:-'^(FAKE_|BLANK_|STAR_)'}; fi
if [ $DEPTH = deep ]; then FIT_WORKERS=${FIT_WORKERS:-8}; else FIT_WORKERS=${FIT_WORKERS:-14}; fi
FIT_PROCS=${FIT_PROCS:-8}
# The pilot's settings (tag smp-pilot-freeze-2): rejection, joint position fit, error model, and starting positions of
# the supernova candidates from the field's positions_sn.csv (decam_runs/pilot_s1_c3/build_positions.py --targets
# <field>/targets_all.csv --out <field>/positions_sn.csv): the DES catalogue coordinates are about 1.3 px off.
[ -s "$LISTS/positions_sn.csv" ] || { echo "no $LISTS/positions_sn.csv: build it first" >&2; exit 2; }
FIT_EXTRA_ARGS=${FIT_EXTRA_ARGS:-"--reject --fit-position joint --error-model --positions $LISTS/positions_sn.csv"}
# Under run_interactive_nodes.sh, NODE_INDEX and SLICE=i/n give this node's share; under sbatch an array does.
FIT_TASK=${NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
FIT_TASKS=${SLICE:+${SLICE#*/}}; FIT_TASKS=${FIT_TASKS:-${SLURM_ARRAY_TASK_COUNT:-1}}
source "$PILOT_SCRIPTS/fit_run.sh"

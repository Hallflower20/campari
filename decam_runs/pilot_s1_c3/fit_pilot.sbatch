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
# Fit the pilot bundles on independent nodes. Submit all tasks again to resume.
# Measured on the login node with one worker (rejection, joint position fit, error model; all four bands): a C3 fake
# or blank (about 3,300 epochs) takes 400 to 430 s and peaks at 5.8 GiB, a C3 star 46 s and 1.8 GiB, an S1 target
# (about 770 epochs) 112 s and 2.0 GiB. On a full node fits ran 2 to 2.6 times slower. Workers: 8 x 8 = 64 per
# node, 64 x 5.8 GiB = 371 GiB of about 450 GiB free, since a whole stretch of the list is C3 targets.
# All 10,566 targets: about 2,000 core-hours (a projection, +/- 25 per cent), most of it C3.
# Tunables: sbatch --export=ALL,FIT_PROCS=..,FIT_WORKERS=..,FIT_SKIP_FAKES=1,FIT_NAME_REGEX=.. and --time.
CAMPARI_SNAPSHOT_NAME=campari-46a4fdad
AREA=pilot
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
# Under run_interactive_nodes.sh, NODE_INDEX and SLICE=i/n give this node's share; under sbatch the array does.
FIT_TASK=${NODE_INDEX:-${SLURM_ARRAY_TASK_ID:-0}}
FIT_TASKS=${SLICE:+${SLICE#*/}}; FIT_TASKS=${FIT_TASKS:-4}
FIT_PROCS=${FIT_PROCS:-8} FIT_WORKERS=${FIT_WORKERS:-8}
# The settings fixed on fakes, stars and blank sky: pixel and epoch rejection, a joint position fit over bands, the
# bright-host error model, and starting positions of the supernova candidates from v2/positions_sn.csv (the DES
# catalogue coordinates are 1.3 px off, see build_positions.py). FIT_NAME_REGEX and FITS_NAME can be set by the caller.
# Fits go to fits_pos2. The stars, blank positions and fakes were fitted into fits/ before the table existed; it does
# not list them, so their fits are the same and were not repeated (gates_pilot.sbatch reads fits/).
FIT_EXTRA_ARGS=${FIT_EXTRA_ARGS:-"--reject --fit-position joint --error-model --positions $PILOT/v2/positions_sn.csv"}
FITS=$BASE/${FITS_NAME:-fits_pos2}
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/fit_run.sh

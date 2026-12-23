#!/bin/bash
#SBATCH --job-name=smp-stage-smoke-fakes
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=02:30:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke_fakes/logs/slurm-%x-%j.out
# The smoke run with fakes: the same exposures (exposures_smoke.csv) and 12 CCDs, targets_all.csv and the fake
# plan, into its own area smoke_fakes/. About 1 hour on one node (estimated). Submit again to continue.
# 160 processes: the smoke run used 290 GB at its peak with 180, one process up to 3.5 GB; fakes add stamps. No
# new process starts below 30 GB free.
CAMPARI_SNAPSHOT_NAME=campari-6892812d
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/stage_env.sh
EXPOSURES=$PILOT/exposures_smoke.csv
TARGETS=$PILOT/targets_all.csv
FAKE_PLAN=$PILOT/fakes
OUT_DIR=$RUN/smoke_fakes/shards
LOG_DIR=$RUN/smoke_fakes/logs
CCDS="N4 N11 N9 N23 N7 N29 S4 S10 S12 S21 S1 S31"    # as in stage_smoke.sbatch
run_driver --workers 160 --stagger 0.2 --exposure-min 15 --detectors $CCDS
rc=$?
smoke_report
exit $rc

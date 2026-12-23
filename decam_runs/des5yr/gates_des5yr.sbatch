#!/bin/bash
#SBATCH --job-name=smp-gates-des5yr
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/des5yr/logs/slurm-%x-%j.out
# Validation gates on the fits of stars, blanks and fakes of one field (DES5YR_FIELD). Reads no supernova.
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/des5yr/run_env.sh || exit 2
start_report || exit 2
cd /tmp
"${PYTHON[@]}" -m campari.decam.gates --fits "$FITS" --targets "$TARGETS" --stars "$LISTS/targets_star.csv" \
    --fake-truth "$SHARDS/fakes" --zpstars "$SHARDS/zpstars" --shards "$SHARDS" \
    --plan "$LISTS/fakes/fakes.parquet" --out-dir "$RUN/gates" ${GATES_EXTRA_ARGS:-}

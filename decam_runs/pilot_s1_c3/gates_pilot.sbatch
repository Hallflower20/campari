#!/bin/bash
#SBATCH --job-name=smp-gates-pilot
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/logs/slurm-%x-%j.out
# Validation gates on the pilot's fits of stars, blank positions and fakes, with the epoch-quality cut table.
# The gates use targets of kind star, blank and fake only: no supernova fit is read.
# One process. On the smoke set (875 exposures x 12 CCDs, 3,791 fits) the gates took 3 minutes; the pilot has
# 4,200 exposures x 60 CCDs and about 23,000 fits, so allow up to two hours.
# Tunables: GATES_FITS (fit directory, default the area's fits), GATES_OUT (default <area>/gates),
# GATES_EXTRA_ARGS (further options of campari.decam.gates, e.g. --no-cuts).
CAMPARI_SNAPSHOT_NAME=${CAMPARI_SNAPSHOT_NAME:-campari-4c998c44}
AREA=pilot
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
start_report || exit 2
fits=${GATES_FITS:-$FITS}
out=${GATES_OUT:-$BASE/gates}
[ -d "$fits" ] || { echo "no fits in $fits" >&2; exit 2; }
echo "gates on $fits -> $out  $(date -Is)"
cd /tmp
"${PYTHON[@]}" -m campari.decam.gates --fits "$fits" --targets "${TARGET_LISTS[@]}" --stars "$PILOT/targets_star.csv" \
    --fake-truth "$SHARDS/fakes" --zpstars "$SHARDS/zpstars" --shards "$SHARDS" \
    --plan "$PILOT/v2/fakes/fakes.parquet" --out-dir "$out" ${GATES_EXTRA_ARGS:-}
rc=$?
echo "gates exit $rc  end $(date -Is)"
exit $rc

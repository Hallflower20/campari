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
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/des5yr/run_env.sh" || exit 2
start_report || exit 2
fits=${GATES_FITS:-$FITS}
out=${GATES_OUT:-$GATES}
[ -d "$fits" ] || { echo "no fits in $fits" >&2; exit 2; }
echo "gates on $fits -> $out  $(date -Is)"
cd /tmp
"${PYTHON[@]}" -m campari.decam.gates --fits "$fits" --targets "$TARGETS" --stars "$LISTS/targets_star.csv" \
    --fake-truth "$SHARDS/fakes" --zpstars "$SHARDS/zpstars" --shards "$SHARDS" \
    --plan "$LISTS/fakes/fakes.parquet" --out-dir "$out" ${GATES_EXTRA_ARGS:-}

#!/bin/bash
#SBATCH --job-name=smp-gates-debass
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=02:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/debass/logs/slurm-%x-%j.out
# Validation gates on the fits of stars, blanks and fakes. Reads no supernova.
_script_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
if [ -z "${REPO:-}" ]; then
    if [ -f "$_script_dir/../../decam_runs/run_staging.py" ]; then REPO=$(cd "$_script_dir/../.." && pwd -P)
    else REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari; fi
fi
source "$REPO/decam_runs/debass/run_env.sh" || exit 2
start_report || exit 2
cd /tmp
"${PYTHON[@]}" -m campari.decam.gates --fits "$FITS" --targets "$TARGETS" --stars "$DEBASS/targets_star.csv" \
    --fake-truth "$SHARDS/fakes" --zpstars "$SHARDS/zpstars" --shards "$SHARDS" --out-dir "$RUN/gates"

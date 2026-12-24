#!/bin/bash
#SBATCH --job-name=smp-gates-errors
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=03:00:00
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/logs/slurm-%x-%j.out
# Gates on the pilot's fits of stars, blank positions and fakes with the old and the new error model, without fitting
# again: apply_error_model.py rewrites the error columns and flux_cov_total into <area>/fits_<label>, and the gates run on
# the pilot's fits as they are (gates_default) and on the rewritten ones (gates_<label>).
# Needs a snapshot that has the settings of error_model_2.yaml and the gates' full diagonal (decam_runs/make_snapshot.sh).
# Tunables: ERRORS_LABEL (errors2), ERRORS_SETTINGS (error_model_2.yaml), ERRORS_WORKERS (32), GATES_EXTRA_ARGS.
: "${CAMPARI_SNAPSHOT_NAME:?set CAMPARI_SNAPSHOT_NAME to a snapshot with registration_drift_px}"
AREA=pilot
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/post_env.sh
start_report || exit 2
grep -q registration_drift_px "$CAMPARI_SNAPSHOT/campari/decam/errors.py" ||
    { echo "$CAMPARI_SNAPSHOT has no registration_drift_px" >&2; exit 2; }
label=${ERRORS_LABEL:-errors2}
cd /tmp
"${PYTHON[@]}" "$PILOT/apply_error_model.py" --fits "$FITS" --out "$BASE/fits_$label" \
    --settings "${ERRORS_SETTINGS:-$PILOT/error_model_2.yaml}" --workers "${ERRORS_WORKERS:-32}" || exit 1
status=0
for run in "$FITS $BASE/gates_default" "$BASE/fits_$label $BASE/gates_$label"; do
    read -r fits out <<< "$run"
    echo "gates on $fits -> $out  $(date -Is)"
    "${PYTHON[@]}" -m campari.decam.gates --fits "$fits" --targets "${TARGET_LISTS[@]}" \
        --stars "$PILOT/targets_star.csv" --fake-truth "$SHARDS/fakes" --zpstars "$SHARDS/zpstars" --shards "$SHARDS" \
        --plan "$PILOT/v2/fakes/fakes.parquet" --out-dir "$out" ${GATES_EXTRA_ARGS:-} &
    pids="$pids $!"
done
for pid in $pids; do wait "$pid" || status=1; done
echo "end $(date -Is)"
exit $status

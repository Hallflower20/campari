# Shared by the merge and fit jobs. Source, do not execute. Set before sourcing:
#   CAMPARI_SNAPSHOT_NAME  campari-<sha8>, made by decam_runs/make_snapshot.sh
#   AREA                   smoke, smoke_fakes or pilot
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export CALIBRATION_ROOT=/global/cfs/cdirs/desicollab/users/xhall/CATALOGS
export SFFT_ROOT=/global/cfs/cdirs/desicollab/users/xhall/GitHub/sfft_archive
# Software is read through the cached read-only mount of CFS where the node has it (faster to import).
E=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam
[ -x "/dvs_ro${E#/global}/bin/python" ] && E=/dvs_ro${E#/global}
export PATH=$E/bin:$PATH
CAMPARI_SNAPSHOT=$E/pkg_snapshots/${CAMPARI_SNAPSHOT_NAME:?set CAMPARI_SNAPSHOT_NAME}
PACKAGE_SNAPSHOT=$E/pkg_snapshots/decam_cosmology-3b92d2d91a69
export PYTHONPATH=$CAMPARI_SNAPSHOT:$PACKAGE_SNAPSHOT
PYTHON=("$E/bin/python" -s -P)

PILOT=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
REPO=${REPO:-$(cd "$PILOT/../.." && pwd -P)}
RUN=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3
case "${AREA:?set AREA}" in
    smoke) BASE=$RUN/smoke; TARGET_LISTS=("$PILOT/targets_real.csv"); EXPOSURE_LIST=$PILOT/exposures_smoke.csv
           WINDOW_TABLES=("$PILOT/windows_real.csv") ;;
    smoke_fakes)
           BASE=$RUN/smoke_fakes; TARGET_LISTS=("$PILOT/targets_all.csv"); EXPOSURE_LIST=$PILOT/exposures_smoke.csv
           WINDOW_TABLES=("$PILOT/windows_real.csv" "$PILOT/fakes/windows_fake.csv") ;;
    pilot) BASE=$RUN; TARGET_LISTS=("$PILOT/v2/targets_all.csv"); EXPOSURE_LIST=$PILOT/exposures_default.csv
           WINDOW_TABLES=("${PILOT_WINDOWS_REAL:-$PILOT/v2/windows_real_freeze3.csv}" "$PILOT/v2/fakes/windows_fake.csv") ;;
    *) echo "AREA must be smoke, smoke_fakes or pilot" >&2; return 2 ;;
esac
SHARDS=$BASE/shards
INDEX=$BASE/index.npz
BUNDLES=$BASE/bundles
FITS=$BASE/fits
TRUTH=$BASE/faketruth.parquet    # all fake truth of the shards in one file, written by the merge
LOGS=$BASE/logs

start_report() {
    echo "node $(hostname)  job ${SLURM_JOB_ID:-none}  area $AREA  start $(date -Is)"
    (cd /tmp && "${PYTHON[@]}" -c 'import campari, decam_cosmology
print("campari", campari.__file__); print("decam_cosmology", decam_cosmology.__file__)') || return 2
    # A missing snapshot would silently fall back to the installed (live) campari.
    [ -d "$CAMPARI_SNAPSHOT/campari" ] || { echo "no snapshot $CAMPARI_SNAPSHOT" >&2; return 2; }
}

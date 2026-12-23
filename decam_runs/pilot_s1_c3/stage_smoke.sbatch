#!/bin/bash
#SBATCH --job-name=smp-stage-smoke
#SBATCH --account=dessn
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=00:30:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=/pscratch/sd/x/xhall/DESIRT/COSMOLOGY/smp/pilot_s1_c3/smoke/logs/slurm-%x-%j.out
# Test of the chain on 12 CCDs per exposure (exposures_smoke.csv): first 101 exposures spread over both fields,
# all four bands and all five seasons, then every remaining S1 exposure. One job does not finish the list;
# submit it again to continue (finished exposures are skipped). 180 processes on one node
# (0.5 node-hours at most per job). The shards hold only those 12 CCDs, so they go to a separate smoke area and
# never count toward the pilot. To start over after a change of staging recipe, empty that area's shards first.
CAMPARI_SNAPSHOT_NAME=campari-1167747a
source /global/cfs/cdirs/desicollab/users/xhall/GitHub/campari/decam_runs/pilot_s1_c3/stage_env.sh
EXPOSURES=$PILOT/exposures_smoke.csv
TARGETS=$PILOT/targets_real.csv    # no fakes until the injection hook is wired into staging
OUT_DIR=$RUN/smoke/shards
LOG_DIR=$RUN/smoke/logs
# Centre to edge in all four quadrants; S7 (bad) and N30, S30 (DES-era hardware faults) avoided.
CCDS="N4 N11 N9 N23 N7 N29 S4 S10 S12 S21 S1 S31"
run_driver --workers 180 --stagger 0.2 --exposure-min 12 --detectors $CCDS
rc=$?

echo "=== smoke report"
echo "shards written: $(ls "$OUT_DIR" 2>/dev/null | grep -c '^shard_') (of $(($(wc -l < "$EXPOSURES") - 1)))"
echo "failed markers: $(ls "$LOG_DIR/failed" 2>/dev/null | wc -l)"
# Summary files are <host>.<jobid>.tsv: expnum, status, seconds, time.
cat "$LOG_DIR"/summary/*."${SLURM_JOB_ID}".tsv 2>/dev/null | sort -t$'\t' -k3,3n | awk -F'\t' '
    $2 == "ok" { s[++n] = $3; next }
    { bad[$2]++ }
    END {
        if (n) printf "seconds per ok exposure (12 CCDs): n=%d min=%d median=%.0f max=%d\n",
                      n, s[1], (s[int((n + 1) / 2)] + s[int(n / 2) + 1]) / 2, s[n]
        else print "no exposure finished"
        for (k in bad) print "not ok:", k, bad[k]
    }'
echo "memory: see the MEMORY line above"
exit $rc

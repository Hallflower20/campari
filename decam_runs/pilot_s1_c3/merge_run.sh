# Index the shards of an area and build its bundles. Source after post_env.sh; set MERGE_PROCS first.
start_report || exit 2
mkdir -p "$BUNDLES" "$LOGS"
logdir=$LOGS/merge_${SLURM_JOB_ID:-$$}
mkdir -p "$logdir"
cd /tmp
echo "shards: $(ls "$SHARDS" | grep -c '^shard_.*\.h5$') of $(($(wc -l < "$EXPOSURE_LIST") - 1)) listed exposures"
"${PYTHON[@]}" -m campari.decam.bundle index --shards "$SHARDS" --out "$INDEX" 2>&1 | tee "$logdir/index.log"
[ "${PIPESTATUS[0]}" = 0 ] || { echo "index failed" >&2; exit 1; }

# One file for the fit, so that its processes do not each open every truth table. Every fake with a stamp in an
# exposure has a row there, so no exposure that matters is missing from the joined table.
if compgen -G "$SHARDS/fakes/faketruth_*.parquet" > /dev/null; then
    "${PYTHON[@]}" - "$SHARDS/fakes" "$TRUTH" <<'EOF' || { echo "joining the fake truth failed" >&2; exit 1; }
import os, pathlib, sys
import pandas as pd
files = sorted(pathlib.Path(sys.argv[1]).glob("faketruth_*.parquet"))
table = pd.concat([pd.read_parquet(f, columns=["name", "expnum", "ccdnum", "status"]) for f in files], ignore_index=True)
table.attrs = {}
tmp = f"{sys.argv[2]}.tmp.{os.getpid()}"
table.to_parquet(tmp, index=False)
os.replace(tmp, sys.argv[2])
print(f"fake truth: {len(table)} rows of {len(files)} exposures in {sys.argv[2]}")
EOF
fi

echo "merge: $MERGE_PROCS slices in parallel, logs in $logdir  $(date -Is)"
pids=()
for ((i = 0; i < MERGE_PROCS; i++)); do
    "${PYTHON[@]}" -m campari.decam.bundle merge --index "$INDEX" --targets "${TARGET_LISTS[@]}" \
        --out-dir "$BUNDLES" --slice "$i/$MERGE_PROCS" --chunk "${MERGE_CHUNK:-25}" > "$logdir/slice_$i.log" 2>&1 &
    pids+=($!)
done
failed=0
for ((i = 0; i < MERGE_PROCS; i++)); do
    wait "${pids[$i]}" || { echo "slice $i FAILED (rc $?): $logdir/slice_$i.log"; tail -5 "$logdir/slice_$i.log"; failed=$((failed + 1)); }
done
# Last line of a good slice: "slice i/n: B bundles for T targets with stamps (...)".
read -r built wanted < <(cat "$logdir"/slice_*.log | awk '/^slice [0-9]+\/[0-9]+:/ { b += $3; t += $6 } END { print b + 0, t + 0 }')
echo "MERGE slices_failed=$failed/$MERGE_PROCS bundles=$built targets_with_stamps=$wanted" \
     "files_in_bundle_dir=$(ls "$BUNDLES" | grep -c '\.h5$')  end $(date -Is)"
[ "$failed" = 0 ] && [ "$built" = "$wanted" ]

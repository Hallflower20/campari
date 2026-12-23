# Fit the bundles of an area with FIT_PROCS independent fit_batch processes of FIT_WORKERS workers each.
# Source after post_env.sh; set FIT_PROCS, FIT_WORKERS, FIT_TASK (this node) and FIT_TASKS (nodes) first.
# Independent processes, because a worker killed for memory breaks its whole pool, after which fit_batch runs
# that pool's remaining targets one at a time: with several pools only one share slows down.
start_report || exit 2
grep -q -- '"--fake-truth"' "$CAMPARI_SNAPSHOT/campari/decam/fit_batch.py" ||
    { echo "$CAMPARI_SNAPSHOT has no --fake-truth option: make a snapshot of a newer commit" >&2; exit 2; }
for w in "${WINDOW_TABLES[@]}"; do [ -s "$w" ] || { echo "no windows table $w" >&2; exit 2; }; done
[ -d "$BUNDLES" ] || { echo "no bundles in $BUNDLES: run the merge job first" >&2; exit 2; }

# Time the import of the fit module on this node, so that a start-up stall (job 63766142 lost 50 minutes between
# launching its fit processes and their first log line) is seen in this log and not as a silent wait.
t0=$SECONDS
(cd /tmp && timeout 900 "${PYTHON[@]}" -c 'import campari.decam.fit_batch') ||
    echo "WARNING: importing campari.decam.fit_batch failed or took more than 900 s" >&2
echo "import of the fit module: $((SECONDS - t0)) s  $(date -Is)"

mkdir -p "$FITS" "$LOGS"
logdir=$LOGS/fit_${SLURM_ARRAY_JOB_ID:-${SLURM_JOB_ID:-$$}}_$FIT_TASK
mkdir -p "$logdir"

# Targets: bundles that have a window. Fit only those; fit_batch counts any other name as a failure.
ls "$BUNDLES" | sed -n 's/\.h5$//p' | sort > "$logdir/bundles.txt"
awk -F, 'FNR == 1 { for (i = 1; i <= NF; i++) if ($i == "name") c = i; next } { print $c }' "${WINDOW_TABLES[@]}" |
    sort -u > "$logdir/windowed.txt"
comm -12 "$logdir/bundles.txt" "$logdir/windowed.txt" > "$logdir/names.txt"
echo "bundles $(wc -l < "$logdir/bundles.txt"), with a window $(wc -l < "$logdir/names.txt")"
# Optional: FIT_NAME_REGEX keeps only matching target names (e.g. '^(FAKE_|BLANK_)' for a scan of fit settings on
# fakes and blank sky); FIT_CONFIG is a campari config file used in place of the packaged DECam one.
if [ -n "${FIT_NAME_REGEX:-}" ]; then
    grep -E -- "$FIT_NAME_REGEX" "$logdir/names.txt" > "$logdir/names.filtered" || true
    mv "$logdir/names.filtered" "$logdir/names.txt"
    echo "after name filter $FIT_NAME_REGEX: $(wc -l < "$logdir/names.txt")"
fi
config_args=()
if [ -n "${FIT_CONFIG:-}" ]; then
    [ -s "$FIT_CONFIG" ] || { echo "no config $FIT_CONFIG" >&2; exit 2; }
    config_args=(--config "$FIT_CONFIG"); echo "config $FIT_CONFIG"
fi
echo "fits go to $FITS"
# FIT_EXTRA_ARGS: further fit_batch options, e.g. "--reject --fit-position joint".
[ -n "${FIT_EXTRA_ARGS:-}" ] && echo "extra fit_batch options: $FIT_EXTRA_ARGS"

truth_args=()
if grep -q '^FAKE_' "$logdir/names.txt"; then
    if compgen -G "$SHARDS/fakes/faketruth_*.parquet" > /dev/null; then
        # The joined file, unless shards were added after it was written.
        if [ "$TRUTH" -nt "$SHARDS/fakes" ]; then truth_args=(--fake-truth "$TRUTH")
        else truth_args=(--fake-truth "$SHARDS/fakes"); fi
        echo "fake truth: ${truth_args[1]}"
    elif [ "${FIT_SKIP_FAKES:-0}" = 1 ]; then
        sed -i '/^FAKE_/d' "$logdir/names.txt"
        echo "no fake truth: fake targets left out"
    else
        echo "fake bundles but no $SHARDS/fakes/faketruth_*.parquet (FIT_SKIP_FAKES=1 leaves fakes out)" >&2
        exit 2
    fi
fi

cd /tmp
total=$((FIT_TASKS * FIT_PROCS))
echo "fit: task $FIT_TASK/$FIT_TASKS, $FIT_PROCS processes x $FIT_WORKERS workers, logs in $logdir  $(date -Is)"
pids=()
for ((k = 0; k < FIT_PROCS; k++)); do
    awk -v n="$total" -v s="$((FIT_TASK * FIT_PROCS + k))" '(NR - 1) % n == s' "$logdir/names.txt" > "$logdir/names_$k.txt"
    [ -s "$logdir/names_$k.txt" ] || continue
    "${PYTHON[@]}" -m campari.decam.fit_batch --bundles "$BUNDLES" --windows "${WINDOW_TABLES[@]}" \
        "${truth_args[@]}" "${config_args[@]}" ${FIT_EXTRA_ARGS:-} --out-dir "$FITS" \
        --names-file "$logdir/names_$k.txt" \
        --workers "$FIT_WORKERS" \
        > "$logdir/proc_$k.log" 2>&1 &
    pids[k]=$!
done
crashed=0
for k in "${!pids[@]}"; do
    wait "${pids[$k]}"; rc=$?
    # rc 1 with a count line means that some fits failed; without the line the process itself died.
    grep -q '^[0-9]* fits: ' "$logdir/proc_$k.log" ||
        { echo "process $k DIED (rc $rc): $logdir/proc_$k.log"; tail -5 "$logdir/proc_$k.log"; crashed=$((crashed + 1)); }
done
# "N fits: A succeeded, B failed, C skipped (too few epochs), D already finished"
cat "$logdir"/proc_*.log 2>/dev/null | awk -v c="$crashed" '
    /^[0-9]+ fits: / { n += $1; for (i = 3; i <= NF; i++) { if ($i ~ /^succeeded/) a += $(i-1); if ($i ~ /^failed/) f += $(i-1)
                       if ($i ~ /^skipped/) s += $(i-1); if ($i ~ /^already/) d += $(i-1) } }
    END { printf "FIT attempted=%d succeeded=%d failed=%d skipped=%d already_done=%d processes_died=%d\n",
                 n - d, a, f, s, d, c }'
echo "end $(date -Is)"
[ "$crashed" = 0 ]

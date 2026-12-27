# Fit the bundles of an area on a Perlmutter multi-GPU node (default: 4x A100 with per-GPU CUDA MPS).
# Source after post_env.sh (or run_env.sh) and switching PYTHON/E_GPU to campari-decam-gpu; set FIT_PROCS,
# FIT_WORKERS, FIT_TASK (this node) and FIT_TASKS (nodes) first.
#
# Multi-GPU CUDA MPS layout: NVIDIA CUDA MPS exposes 1 GPU per daemon, so we start one MPS daemon per physical GPU
# g in 0..FIT_NGPUS-1 with its own pipe/log directory under /tmp and pin process k to GPU g = k % FIT_NGPUS.
# If nvidia-cuda-mps-control fails or USE_CUDA_MPS=0, processes fall back cleanly to direct CUDA_VISIBLE_DEVICES=$g.
if command -v module >/dev/null 2>&1; then
    module load cudatoolkit/12.4
fi
[ -n "${CUDA_HOME:-}" ] && export CUDA_PATH="$CUDA_HOME"

FIT_NGPUS=${FIT_NGPUS:-4}
FIT_PROCS=${FIT_PROCS:-$FIT_NGPUS}
FIT_BACKEND=${FIT_BACKEND:-cupy}
FIT_GPU_MAX_CONCURRENT=${FIT_GPU_MAX_CONCURRENT:-4}
USE_CUDA_MPS=${USE_CUDA_MPS:-1}

start_report || exit 2
grep -q -- '"--fake-truth"' "$CAMPARI_SNAPSHOT/campari/decam/fit_batch.py" ||
    { echo "$CAMPARI_SNAPSHOT has no --fake-truth option: make a snapshot of a newer commit" >&2; exit 2; }
grep -q -- '"--backend"' "$CAMPARI_SNAPSHOT/campari/decam/fit_batch.py" ||
    { echo "$CAMPARI_SNAPSHOT has no --backend option: make a snapshot of a newer GPU commit" >&2; exit 2; }
for w in "${WINDOW_TABLES[@]}"; do [ -s "$w" ] || { echo "no windows table $w" >&2; exit 2; }; done
[ -d "$BUNDLES" ] || { echo "no bundles in $BUNDLES: run the merge job first" >&2; exit 2; }

# Time the import of the fit module and check CuPy package availability WITHOUT initializing a CUDA context.
t0=$SECONDS
(cd /tmp && timeout 900 "${PYTHON[@]}" -c '
import campari.decam.fit_batch
from campari.decam import psf_gpu
print("has_cupy_package:", psf_gpu.has_cupy_package())
') || echo "WARNING: importing campari.decam.fit_batch or psf_gpu failed or took more than 900 s" >&2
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
echo "backend=$FIT_BACKEND  ngpus=$FIT_NGPUS  gpu_max_concurrent=$FIT_GPU_MAX_CONCURRENT  use_cuda_mps=$USE_CUDA_MPS"
[ -n "${FIT_EXTRA_ARGS:-}" ] && echo "extra fit_batch options: $FIT_EXTRA_ARGS"

truth_args=()
if grep -q '^FAKE_' "$logdir/names.txt"; then
    if compgen -G "$SHARDS/fakes/faketruth_*.parquet" > /dev/null; then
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

# Start one isolated CUDA MPS control daemon per physical GPU on this node.
mps_root="/tmp/mps_${SLURM_JOB_ID:-$$}_${FIT_TASK}"
mps_log_root="/tmp/mps_log_${SLURM_JOB_ID:-$$}_${FIT_TASK}"
declare -A mps_active=()
pids=()

_cleanup_mps() {
    for pid in "${pids[@]}"; do
        kill -TERM "$pid" 2>/dev/null || true
    done
    for g in "${!mps_active[@]}"; do
        CUDA_MPS_PIPE_DIRECTORY="${mps_root}_gpu${g}" bash -c 'echo quit | nvidia-cuda-mps-control' 2>/dev/null || true
    done
    rm -rf "${mps_root}"_gpu* "${mps_log_root}"_gpu* 2>/dev/null || true
}
trap _cleanup_mps EXIT

if [ "$FIT_BACKEND" != "cpu" ] && [ "$USE_CUDA_MPS" = 1 ]; then
    if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
        for ((g = 0; g < FIT_NGPUS; g++)); do
            pipe="${mps_root}_gpu${g}"
            mlog="${mps_log_root}_gpu${g}"
            mkdir -p "$pipe" "$mlog"
            if CUDA_VISIBLE_DEVICES="$g" CUDA_MPS_PIPE_DIRECTORY="$pipe" CUDA_MPS_LOG_DIRECTORY="$mlog" \
                nvidia-cuda-mps-control -d; then
                mps_active[$g]=1
                echo "CUDA MPS started for GPU $g (pipe=$pipe)"
            else
                echo "WARNING: failed to start CUDA MPS for GPU $g; falling back to direct GPU access" >&2
                rm -rf "$pipe" "$mlog" 2>/dev/null || true
            fi
        done
    else
        echo "WARNING: nvidia-cuda-mps-control not found; running without CUDA MPS" >&2
    fi
fi

cd /tmp
total=$((FIT_TASKS * FIT_PROCS))
echo "fit-gpu: task $FIT_TASK/$FIT_TASKS, $FIT_PROCS processes x $FIT_WORKERS workers across $FIT_NGPUS GPUs, logs in $logdir  $(date -Is)"
for ((k = 0; k < FIT_PROCS; k++)); do
    awk -v n="$total" -v s="$((FIT_TASK * FIT_PROCS + k))" '(NR - 1) % n == s' "$logdir/names.txt" > "$logdir/names_$k.txt"
    [ -s "$logdir/names_$k.txt" ] || continue
    g=$((k % FIT_NGPUS))
    if [ -n "${mps_active[$g]:-}" ]; then
        # Inside per-GPU MPS daemon g (started with CUDA_VISIBLE_DEVICES=$g), physical GPU g is virtual device 0.
        CUDA_VISIBLE_DEVICES=0 \
        CUDA_MPS_PIPE_DIRECTORY="${mps_root}_gpu${g}" \
        CUDA_MPS_LOG_DIRECTORY="${mps_log_root}_gpu${g}" \
        "${PYTHON[@]}" -m campari.decam.fit_batch --bundles "$BUNDLES" --windows "${WINDOW_TABLES[@]}" \
            "${truth_args[@]}" "${config_args[@]}" ${FIT_EXTRA_ARGS:-} \
            --backend "$FIT_BACKEND" --gpu-max-concurrent "$FIT_GPU_MAX_CONCURRENT" \
            --out-dir "$FITS" \
            --names-file "$logdir/names_$k.txt" \
            --workers "$FIT_WORKERS" \
            > "$logdir/proc_$k.log" 2>&1 &
    else
        CUDA_VISIBLE_DEVICES="$g" \
        "${PYTHON[@]}" -m campari.decam.fit_batch --bundles "$BUNDLES" --windows "${WINDOW_TABLES[@]}" \
            "${truth_args[@]}" "${config_args[@]}" ${FIT_EXTRA_ARGS:-} \
            --backend "$FIT_BACKEND" --gpu-max-concurrent "$FIT_GPU_MAX_CONCURRENT" \
            --out-dir "$FITS" \
            --names-file "$logdir/names_$k.txt" \
            --workers "$FIT_WORKERS" \
            > "$logdir/proc_$k.log" 2>&1 &
    fi
    pids[k]=$!
    echo "launched proc_$k (pid ${pids[$k]}) on GPU $g (mps=${mps_active[$g]:-0})"
done

crashed=0
for k in "${!pids[@]}"; do
    wait "${pids[$k]}"; rc=$?
    unset 'pids[$k]'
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

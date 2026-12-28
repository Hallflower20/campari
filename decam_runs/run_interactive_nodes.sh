#!/bin/bash
# Run a one-node job script on several interactive CPU nodes at once, one copy per node, in the foreground.
#     run_interactive_nodes.sh <script.sbatch> <nodes, 1-4> [minutes, default 240]
# Copy i of n runs with SLICE=i/n and NODE_INDEX=i in its environment (a staging script passes SLICE to the
# driver; the copies share one output area and claim exposures from each other when their own share is done).
# Output of copy i goes to slurm-<jobname>-interactive-<time>-node<i>.out in the logs directory of the script's
# "#SBATCH --output". Exit status: 0 only if every copy exited 0.
# The interactive queue allows 4 hours and 4 nodes per job, and two jobs per user.
# Two jobs can share one list: with RIN_SLICES=<n> and RIN_FIRST=<k> in the environment the copies are slices
# k, k+1, ... of n (e.g. RIN_SLICES=8 RIN_FIRST=0 for one job of 4 nodes and RIN_SLICES=8 RIN_FIRST=4 for the other).
set -u
[ $# -ge 2 ] && [ $# -le 3 ] && [ -f "$1" ] || { echo "usage: $0 <script.sbatch> <nodes> [minutes]" >&2; exit 2; }
script=$(readlink -f "$1")
nodes=$2
minutes=${3:-240}
[[ $nodes =~ ^[1-4]$ ]] || { echo "nodes must be 1 to 4" >&2; exit 2; }
[[ $minutes =~ ^[0-9]+$ ]] && [ "$minutes" -ge 1 ] && [ "$minutes" -le 240 ] ||
    { echo "minutes must be 1 to 240 (the interactive limit)" >&2; exit 2; }
name=$(sed -n 's/^#SBATCH --job-name=//p' "$script" | head -1)
output=$(sed -n 's/^#SBATCH --output=//p' "$script" | head -1)
[ -n "$name" ] && [ -n "$output" ] || { echo "$script lacks #SBATCH --job-name or --output" >&2; exit 2; }
logs=$(dirname "$output")
mkdir -p "$logs" || exit 2
stamp=$(date +%Y%m%dT%H%M%S)
base=$logs/slurm-$name-interactive-$stamp
echo "$base-node<i>.out"
RIN_SLICES=${RIN_SLICES:-$nodes} RIN_FIRST=${RIN_FIRST:-0}
[[ $RIN_SLICES =~ ^[0-9]+$ ]] && [[ $RIN_FIRST =~ ^[0-9]+$ ]] && [ $((RIN_FIRST + nodes)) -le "$RIN_SLICES" ] ||
    { echo "RIN_FIRST + nodes must not exceed RIN_SLICES" >&2; exit 2; }
export RIN_SCRIPT=$script RIN_NODES=$nodes RIN_BASE=$base RIN_SLICES RIN_FIRST
salloc --account="${RIN_ACCOUNT:-desi}" --constraint=cpu --qos=interactive --nodes="$nodes" --time="$minutes" --job-name="$name-int" \
    bash -c '
        # Each copy is pinned to a named node. (--relative did not place steps on distinct nodes: in the first
        # pilot run one node stayed idle while the step meant for it waited for a busy one.)
        mapfile -t hosts < <(scontrol show hostnames "$SLURM_JOB_NODELIST")
        pids=()
        for ((i = 0; i < RIN_NODES; i++)); do
            k=$((RIN_FIRST + i))
            SLICE=$k/$RIN_SLICES NODE_INDEX=$k srun --nodes=1 --ntasks=1 --cpus-per-task=256 --nodelist="${hosts[$i]}" \
                --export=ALL bash "$RIN_SCRIPT" < /dev/null > "$RIN_BASE-node$k.out" 2>&1 &
            pids+=($!)
        done
        rc=0
        for p in "${pids[@]}"; do wait "$p" || rc=1; done
        exit $rc' < /dev/null

#!/bin/bash
# Run a job script now on one interactive CPU node, in the foreground.
#     run_interactive.sh <script.sbatch> [minutes, default 60]
# Output goes to slurm-<jobname>-interactive-<time>.out in the logs directory of the script's "#SBATCH --output".
# Exit status: that of the script.
set -u
[ $# -ge 1 ] && [ $# -le 2 ] && [ -f "$1" ] || { echo "usage: $0 <script.sbatch> [minutes]" >&2; exit 2; }
script=$(readlink -f "$1")
minutes=${2:-60}
[[ $minutes =~ ^[0-9]+$ ]] && [ "$minutes" -ge 1 ] && [ "$minutes" -le 240 ] ||
    { echo "minutes must be 1 to 240 (the interactive limit)" >&2; exit 2; }
name=$(sed -n 's/^#SBATCH --job-name=//p' "$script" | head -1)
output=$(sed -n 's/^#SBATCH --output=//p' "$script" | head -1)
[ -n "$name" ] && [ -n "$output" ] || { echo "$script lacks #SBATCH --job-name or --output" >&2; exit 2; }
grep -q '^#SBATCH --array' "$script" && { echo "$script is a job array: submit it with sbatch" >&2; exit 2; }
logs=$(dirname "$output")
mkdir -p "$logs" || exit 2
log=$logs/slurm-$name-interactive-$(date +%Y%m%dT%H%M%S).out
echo "$log"
salloc --account=dessn --constraint=cpu --qos=interactive --nodes=1 --time="$minutes" --job-name="$name-int" \
    srun --ntasks=1 --cpus-per-task=256 bash "$script" < /dev/null > "$log" 2>&1

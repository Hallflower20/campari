#!/bin/bash
# Freeze the campari package of the current HEAD commit for batch jobs, and print the snapshot's path.
#     make_snapshot.sh [--allow-dirty]
# The snapshot is <SNAPSHOTS>/campari-<sha8>/campari, read-only, created only if absent. It holds committed
# files only; with --allow-dirty, uncommitted changes under campari/ are left out, not refused.
set -euo pipefail
REPO=/global/cfs/cdirs/desicollab/users/xhall/GitHub/campari
SNAPSHOTS=/global/cfs/cdirs/desicollab/users/xhall/envs/campari-decam/pkg_snapshots

allow_dirty=0
case "${1:-}" in
    "") ;;
    --allow-dirty) allow_dirty=1 ;;
    *) echo "usage: $0 [--allow-dirty]" >&2; exit 2 ;;
esac

dirty=$(git --no-optional-locks -C "$REPO" status --porcelain -- campari)
if [ -n "$dirty" ]; then
    if [ "$allow_dirty" = 0 ]; then
        echo "uncommitted changes under campari/ (commit them, or --allow-dirty to archive HEAD without them):" >&2
        echo "$dirty" >&2
        exit 1
    fi
    echo "warning: uncommitted changes under campari/ are NOT in the snapshot, which is HEAD as committed" >&2
fi

sha=$(git -C "$REPO" rev-parse --short=8 HEAD)
dest=$SNAPSHOTS/campari-$sha
if [ ! -d "$dest" ]; then
    tmp=$(mktemp -d "$SNAPSHOTS/.campari-$sha.XXXXXX")
    git -C "$REPO" archive "$sha" campari | tar -x -C "$tmp"
    chmod -R g+rX,a-w "$tmp"
    mv -T "$tmp" "$dest"
fi
echo "$dest"

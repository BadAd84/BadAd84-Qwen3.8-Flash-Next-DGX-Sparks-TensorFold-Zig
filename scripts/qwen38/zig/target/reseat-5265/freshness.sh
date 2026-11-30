#!/usr/bin/env bash
# freshness.sh - the source series the package was CUT FROM against origin/main's, byte for byte, at this moment.
# reseat.py reads the series from this worktree (patches/main-1ece6e6db-r5-dev); that directory must equal origin/main's.
set -u
S=patches/main-1ece6e6db-r5-dev
git fetch -q origin
echo "origin/main $(git rev-parse --short=9 origin/main)  HEAD $(git rev-parse --short=9 HEAD)"
n=0; bad=0
for f in $(git ls-tree --name-only origin/main $S/ | grep -E '/0[0-9]{3}-.*\.patch$'); do
  n=$((n+1))
  a=$(git show origin/main:$f | sha256sum | cut -c1-64); b=$(sha256sum "$f" 2>/dev/null | cut -c1-64)
  [ "$a" = "$b" ] || { bad=$((bad+1)); echo "DIFFERS $f"; }
done
extra=$(ls $S/0*.patch | wc -l)
echo "patches on origin/main: $n, in this worktree: $extra, differing: $bad"
echo "series SHA256SUMS  origin/main: $(git show origin/main:$S/SHA256SUMS | sha256sum | cut -c1-16)  worktree: $(sha256sum $S/SHA256SUMS | cut -c1-16)"
[ "$bad" = 0 ] && [ "$n" = "$extra" ] && echo FRESH || { echo STALE; exit 1; }

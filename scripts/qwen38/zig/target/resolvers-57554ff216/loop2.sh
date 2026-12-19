#!/bin/bash
cd /home/adam/multica_workspaces/ots-afd8e7eae69b/ots-1907-6e838ff17fa0/workdir/up; R=$(cd ../Qwen3.8*; pwd)
for k in $(seq 60); do
  ( cd tf; git reset -q --hard 57554ff216; git clean -fdq )
  full=$(cd tf; python3 $R/scripts/qwen38/zig/target/reseat.py . ../out-series ../resolvers --series $PWD/../wseries 2>&1)
  last=$(echo "$full" | grep -E "STOPS|^reseat:" | tail -1)
  if [ -z "$last" ]; then m=$(echo "$full" | grep -o "wseries/[0-9]\{4\}" | tail -1 | cut -c9-12); last="$m-x.patch: STOPS on x: conflicts left in HARD"; fi
  echo "$last" | cut -c1-260
  case "$last" in
   *STOPS*) n=$(echo "$last" | cut -c1-4); files=$(echo "$last" | sed -n 's/.*conflicts left in //p')
      only=0; [ -n "$files" ] && only=1; for f in $files; do case $f in zig/src/platform/environment.zig|zig/src/platform/environment_valid_cases.zig) ;; *) only=0;; esac; done
      if [ $only = 1 ] && [ ! -e resolvers/resolve_$n.py ]; then sed "s/0005/$n/" resolvers/resolve_0005.py > resolvers/resolve_$n.py; echo "  auto env resolver $n"
      else echo "  DEFER $n"; mv wseries/$n-*.patch deferred/; fi;;
   *) break;;
  esac
done

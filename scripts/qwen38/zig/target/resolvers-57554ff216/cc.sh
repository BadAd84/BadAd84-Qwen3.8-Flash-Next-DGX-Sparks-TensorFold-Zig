#!/bin/bash
# cc.sh SERIES_DIR : reseat then compile on adams-wsl
cd /home/adam/multica_workspaces/ots-afd8e7eae69b/ots-1907-6e838ff17fa0/workdir/up/tf; git reset -q --hard 57554ff216; git clean -fdq
R=$(cd ../../Qwen3.8*; pwd); rm -rf ../out-series
python3 $R/scripts/qwen38/zig/target/reseat.py . ../out-series ../resolvers --series $(cd ..; pwd)/$1 2>&1 | grep -E "STOPS|reseat:|Error" | cut -c1-300 || exit 1
timeout 560 adams-run --mem 8 --name ots1907-compile -- zig build compile-config-server -Dtarget=aarch64-linux-gnu 2>&1 | grep -E "error|Build Summary|rc=" | head -${2:-25} | cut -c1-300

#!/usr/bin/env bash
# patcheval2.sh - the second evaluation batch: upstream v1.2.6 knobs that production's launcher never sets and our
# ported env never touched. Waits for the first batch, then the graph paths, the lane-wide attention, the window
# rows and the greedy width, at C=1 and C=4 with the target's settings, then production restored.
set -u
cd ~/work/target || exit 1
for i in $(seq 1 180); do [ -f PATCHEVAL-DONE ] && break; sleep 40; done
echo "=== batch 1 done, starting batch 2 $(date -Is)"
bash ./patcheval.sh \
  "decgraph:TF_FLASHNEXT_DECODE_GRAPH=1 TF_FLASHNEXT_SPLIT_DENSE=0" \
  "nowgraph:TF_FLASHNEXT_WINDOW_GRAPH=0" \
  "attnlanes:TF_FLASHNEXT_ATTN_LANES=1" \
  "windowrows:TF_FLASHNEXT_WINDOW_ROWS=32" \
  "greedywide:TF_FLASHNEXT_GREEDY_WIDE=8" \
  "chunksolo:TF_FLASHNEXT_CHUNK_SOLO=1536"
echo "=== batch 2 done $(date -Is)"
touch "$HOME/work/target/PATCHEVAL2-DONE"

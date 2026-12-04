#!/usr/bin/env python3
"""cold_ref.py BASE MODEL OUT BENCHDIR [RUNS] - A's prompt of every run (seeded: prompt_for(597, run, "A", 9000)) on a
cache-off boot: the cold reference token_sha256 per run."""
import json, sys
sys.path.insert(0, sys.argv[4])
import evict_oversubscribe as e
runs = int(sys.argv[5]) if len(sys.argv) > 5 else 3
out = []
for run in range(runs):
    r = e.stream(sys.argv[1], sys.argv[2], e.prompt_for(597, run, "A", 9000), 16)
    r["run"] = run
    out.append(r)
    print(json.dumps(r), flush=True)
json.dump(out, open(sys.argv[3], "w"), indent=2)

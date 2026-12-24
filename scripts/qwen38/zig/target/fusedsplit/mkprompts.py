"""mkprompts.py IDS OUTDIR - cold prompt token arrays of 2,048, 8,192, 32,768 and 65,536 ids for tools/bench_cache.py
--prompt-file: IDS (upstream's zig/tests/cuda/flashnext/lr7/long12k.ids, whitespace-separated ids) repeated end to end
and cut at each length. Prints each array's length and the sha256 bench_cache reports for it (fixture_sha256)."""
import hashlib
import json
import os
import re
import sys

ids = [int(x) for x in re.findall(r"\d+", open(sys.argv[1], encoding="utf-8").read())]
os.makedirs(sys.argv[2], exist_ok=True)
print(f"source {len(ids)} ids")
for n in (2048, 8192, 32768, 65536):
    arr = (ids * (n // len(ids) + 1))[:n]
    with open(os.path.join(sys.argv[2], f"cold{n}.json"), "w", encoding="utf-8") as f:
        json.dump(arr, f)
    print(n, hashlib.sha256(json.dumps(arr).encode()).hexdigest())

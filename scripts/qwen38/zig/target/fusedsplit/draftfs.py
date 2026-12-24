"""draftfs.py TOOLS URL MODEL OUT - one stream, drafted against "draft": false, with TOOLS/bench_concurrent.py's own
stream() and prompts (code and chat), greedy and temperature 1.0 seed 1234, 256 tokens, two runs a side alternating.
Writes each run's decode tok/s and token hash, and per cell the medians and whether every reply hashed the same."""
import json
import statistics
import sys

sys.path.insert(0, sys.argv[1])
import bench_concurrent as bc  # noqa: E402

url, model, out = sys.argv[2].rstrip("/"), sys.argv[3], sys.argv[4]
rows = []
for item in bc.PROMPTS:
    for temp in (0.0, 1.0):
        for rep in range(2):
            for draft in (True, False):
                r = bc.stream(url, model, item, 256, temp, 1234, draft=draft)
                rows.append({"prompt": item["name"], "temperature": temp, "rep": rep, "draft": draft,
                             "decode_tps": r.get("decode_tps"), "tokens": r.get("tokens"),
                             "token_sha256": r.get("token_sha256"), "error": r.get("error")})
cells = []
for item in bc.PROMPTS:
    for temp in (0.0, 1.0):
        sel = [x for x in rows if x["prompt"] == item["name"] and x["temperature"] == temp]
        on = [x["decode_tps"] for x in sel if x["draft"] and x["decode_tps"]]
        off = [x["decode_tps"] for x in sel if not x["draft"] and x["decode_tps"]]
        hashes = {x["token_sha256"] for x in sel}
        cells.append({"prompt": item["name"], "temperature": temp,
                      "drafted_tps": statistics.median(on) if on else None,
                      "plain_tps": statistics.median(off) if off else None,
                      "runs": len(sel), "equal": len(hashes) == 1 and None not in hashes,
                      "errors": [x["error"] for x in sel if x["error"]]})
with open(out, "w", encoding="utf-8") as f:
    json.dump({"rows": rows, "cells": cells}, f, indent=1)
for c in cells:
    print(f"{c['prompt']} t{c['temperature']}: drafted {c['drafted_tps']} plain {c['plain_tps']} tok/s, "
          f"equal {c['equal']}, errors {c['errors']}")

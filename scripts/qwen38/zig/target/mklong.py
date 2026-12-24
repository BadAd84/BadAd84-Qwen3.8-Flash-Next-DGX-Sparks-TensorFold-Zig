"""mklong.py TEXT_FILE - bench_concurrent --prompts input: three long text prompts (about 1.5k, 5k and 15k tokens).

Each prompt is a slice of TEXT_FILE followed by one instruction, so every prompt pass of the fused read-out's
receipt runs 768 rows or more and its replies can be compared across images by token hash.
"""
import json
import sys

text = open(sys.argv[1], encoding="utf-8", errors="replace").read()
while len(text) < 70000:
    text += "\n" + text
out = []
for name, chars in (("long-1500", 6000), ("long-5000", 20000), ("long-15000", 60000)):
    body = text[:chars]
    out.append({"name": name, "kind": "chat", "prompt": body + "\n\nSummarize the text above in three sentences."})
json.dump(out, sys.stdout, indent=1)

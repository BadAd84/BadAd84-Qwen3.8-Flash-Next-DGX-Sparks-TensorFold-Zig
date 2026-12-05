#!/usr/bin/env python3
"""score_arm.py - score one raw arm file (run_arm.py output) into fp8kv_eval_stats.py rows. Off spark6.
  score_arm.py MANIFEST RAW.jsonl OUT.jsonl [--sandbox python@sha256:...]
Code rows need --sandbox (docker, forge); without it they are written with error="code not scored" so they are never
silently counted wrong. Rows with a transport/HTTP error keep that error (dropped from every arm by the stats script).
Row: id, stratum, correct, finish, ntok, reply_sha, error."""
import argparse, json, sys
import fp8kv_common as C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest"); ap.add_argument("raw"); ap.add_argument("out"); ap.add_argument("--sandbox")
    o = ap.parse_args()
    man = {r["id"]: r for r in map(json.loads, (l for l in open(o.manifest) if l.strip()))}
    n = 0
    with open(o.out, "w") as f:
        for line in open(o.raw):
            if not line.strip():
                continue
            r = json.loads(line); m = man[r["id"]]; s = m["stratum"]; g = m["gold"]
            row = {"id": r["id"], "stratum": s, "correct": 0, "finish": r["finish"], "ntok": r["ntok"],
                   "reply_sha": r["reply_sha"], "error": r["error"]}
            if r["error"] is None:
                rep = r["content"] or ""
                if s == "math": row["correct"] = int(C.score_math(rep, g))
                elif s == "long": row["correct"] = int(C.score_long(rep, g))
                elif s == "chat": row["correct"] = int(C.score_chat(m["messages"][0]["content"], g, rep))
                elif not o.sandbox: row["error"] = "code not scored (no --sandbox)"
                else:
                    if g["kind"] == "humaneval":
                        prog = C.assemble_he({"prompt": g["prompt"], "entry_point": g["entry_point"], "test": g["test"]}, rep)
                    else:
                        prog = C.assemble_mbpp({"test_imports": g["test_imports"], "test_list": g["test_list"]}, rep)
                    row["correct"] = int(C.run_sandboxed(prog, o.sandbox))
            f.write(json.dumps(row) + "\n"); n += 1
    print(f"SCORED {n} rows -> {o.out}")


main()

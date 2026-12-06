#!/usr/bin/env python3
"""Dry runs of the scoring path over a manifest. Gold must score 100%, empty replies 0%.
  dry_run.py MANIFEST [--sandbox IMAGE@sha256:...]
Host (no --sandbox): math, long, chat and the code ASSEMBLY (ast.parse only; no model/dataset code runs).
Forge (--sandbox): additionally runs every assembled code program in the throwaway container."""
import argparse, ast, json, sys
import fp8kv_common as C


def code_gold_replies(g):
    if g["kind"] == "humaneval":
        yield "full", "```python\n" + g["prompt"] + g["canonical_solution"] + "```"
        yield "body", "```python\n" + g["canonical_solution"] + "```"
    else:
        yield "full", "```python\n" + g["code"] + "\n```"


def assemble(row, reply):
    g = row["gold"]
    if g["kind"] == "humaneval":
        return C.assemble_he({"prompt": g["prompt"], "entry_point": g["entry_point"], "test": g["test"]}, reply)
    return C.assemble_mbpp({"test_imports": g["test_imports"], "test_list": g["test_list"]}, reply)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("manifest"); ap.add_argument("--sandbox")
    o = ap.parse_args()
    rows = [json.loads(l) for l in open(o.manifest) if l.strip()]
    res = {}
    def put(k, ok):
        a = res.setdefault(k, [0, 0]); a[0] += ok; a[1] += 1
    for r in rows:
        s, g = r["stratum"], r["gold"]
        if s == "math":
            put("math gold", C.score_math(f"step\nAnswer: {g}", g))
            put("math gold decorated", C.score_math(f"so ${int(g):,}.00 in total.\nAnswer: ${int(g):,}.00", g))
            put("math empty", C.score_math("", g))
        elif s == "long":
            msgs, val = C.long_messages(r["gen"]["item_seed"], r["gen"]["n_lines"], r["gen"]["needle_pos"])
            put("long regen sha == manifest", int(C.messages_sha(msgs) == r["messages_sha256"] and val == g))
            put("long gold", C.score_long(val, g)); put("long empty", C.score_long("", g))
        elif s == "chat":
            p = r["messages"][0]["content"]
            put("chat empty", C.score_chat(p, g, ""))
            put("chat checkers build+run on non-empty reply (no crash)", int(C.score_chat(p, g, "x y z.") in (0, 1)))
        else:
            for kind, reply in code_gold_replies(g):
                prog = assemble(r, reply)
                try:
                    ast.parse(prog); okp = 1
                except SyntaxError:
                    okp = 0
                put(f"code {g['kind']}/{kind} assembled program parses", okp)
                if o.sandbox:
                    put(f"code {g['kind']}/{kind} gold", C.run_sandboxed(prog, o.sandbox))
            if o.sandbox:
                put(f"code {g['kind']} empty", C.run_sandboxed(assemble(r, ""), o.sandbox))
    bad = False
    for k, (a, n) in sorted(res.items()):
        want = 0 if k.endswith("empty") else n
        ok = a == want
        bad |= not ok
        print(f"{'OK  ' if ok else 'BAD '} {k}: {a}/{n} ({100*a/n:.1f}%)")
    sys.exit(1 if bad else 0)


main()

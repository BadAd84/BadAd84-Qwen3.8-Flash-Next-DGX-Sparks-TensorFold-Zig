#!/usr/bin/env python3
"""Build manifest.jsonl (first pass, N=900) and manifest-reserve.jsonl (N=881). Deterministic.
Usage: build_manifest.py --tokenizer tokenizer.json --out DIR
Long items store generator params + messages_sha256 instead of ~120 KB of text; fp8kv_common.long_messages
regenerates them exactly. Row order IS the run order (seeded shuffle across strata)."""
import argparse, json, os, random
import fp8kv_common as C


def long_row(idx, base, target, tok):
    seed = f"{base}-{idx}"
    avg = 17.0
    n = int(target / avg)
    for _ in range(6):
        msgs, val = C.long_messages(seed, n, 0)
        toks = len(tok.encode(C.TEMPLATE_PRE + msgs[0]["content"] + C.TEMPLATE_POST).ids)
        if abs(toks - target) <= 0.01 * target:
            break
        n = max(10, int(n * target / toks))
    pos = random.Random(f"{seed}-pos").randrange(n)
    msgs, val = C.long_messages(seed, n, pos)
    toks = len(tok.encode(C.TEMPLATE_PRE + msgs[0]["content"] + C.TEMPLATE_POST).ids)
    assert abs(toks - target) <= 0.02 * target, (toks, target)
    return {"id": f"long-{base}-{idx:03d}", "stratum": "long", "source": "synthetic-kv",
            "gen": {"item_seed": seed, "n_lines": n, "needle_pos": pos}, "messages_sha256": C.messages_sha(msgs),
            "gold": val, "max_tokens": C.MAX_TOKENS["long"],
            "proxy_prompt_tokens": toks, "target_tokens": target}


def rows(part, tok):
    rng = random.Random(C.SEED)  # one stream, fixed consumption order => deterministic
    first = part == "first"
    out = []
    g = C.gsm8k(); perm = rng.sample(range(len(g)), len(g)); sel = perm[:300] if first else perm[300:600]
    for i in sorted(sel):
        gold = g[i]["answer"].split("####")[-1].strip().replace(",", "")
        out.append({"id": f"math-{i:05d}", "stratum": "math", "source": "gsm8k-test", "source_id": i,
                    "messages": C.math_messages(g[i]["question"]), "gold": gold, "max_tokens": C.MAX_TOKENS["math"]})
    he = C.humaneval()
    if first:
        for r in he:
            out.append({"id": "code-" + r["task_id"].replace("/", "-"), "stratum": "code", "source": "humaneval",
                        "source_id": r["task_id"], "messages": C.he_messages(r["prompt"]),
                        "gold": {"kind": "humaneval", "prompt": r["prompt"], "entry_point": r["entry_point"],
                                 "test": r["test"], "canonical_solution": r["canonical_solution"]},
                        "max_tokens": C.MAX_TOKENS["code"]})
    mb = C.mbpp(); perm = rng.sample(range(len(mb)), len(mb)); sel = perm[:136] if first else perm[136:]
    for i in sorted(sel):
        r = mb[i]; name = C.mbpp_name(r)
        out.append({"id": f"code-mbpp-{r['task_id']:04d}", "stratum": "code", "source": "mbpp-sanitized",
                    "source_id": r["task_id"], "messages": C.mbpp_messages(r, name),
                    "gold": {"kind": "mbpp", "name": name, "code": r["code"], "test_imports": r["test_imports"],
                             "test_list": r["test_list"]}, "max_tokens": C.MAX_TOKENS["code"]})
    f = C.ifeval(); perm = rng.sample(range(len(f)), len(f)); sel = perm[:200] if first else perm[200:400]
    for i in sorted(sel):
        out.append({"id": f"chat-{f[i]['key']:05d}", "stratum": "chat", "source": "ifeval", "source_id": f[i]["key"],
                    "messages": C.chat_messages(f[i]["prompt"]),
                    "gold": {"instruction_id_list": f[i]["instruction_id_list"], "kwargs": f[i]["kwargs"]},
                    "max_tokens": C.MAX_TOKENS["chat"]})
    base = 561 if first else 5610
    for k in range(100):
        out.append(long_row(k, base, 8192 if k % 2 == 0 else 30000, tok))
    random.Random(C.SEED + 1 + (0 if first else 1)).shuffle(out)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--tokenizer", required=True); ap.add_argument("--out", required=True)
    o = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(o.tokenizer)
    for part, name in (("first", "manifest.jsonl"), ("reserve", "manifest-reserve.jsonl")):
        r = rows(part, tok)
        with open(os.path.join(o.out, name), "w") as f:
            for row in r:
                f.write(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n")
        from collections import Counter
        print(name, len(r), dict(Counter(x["stratum"] for x in r)))

#!/usr/bin/env python3
"""resume.r3.py - resumed == fresh check for the prompt cache (OTS-830 erratum, OTS-961 rev 2, OTS-1534 rev 3).

rev 3: this engine admits no end-of-prompt state for a raw completion (whole-prompt cache not ported, OTS-700), so the
prime is RESUME_PRIMES (default 2) sibling chat requests S+U[Z]; the engine learns the shared prefix and the resumed
request must land in [len(S)-64, len(S)+1]. Run on a quiet booted box only: a busy cache evicts the learned state.
Fail closed: any miss is RESUME-NOCACHE (rc 1) and --compare refuses a pair containing one. The rev-2 text follows.


  run:     resume.py OUT.json ORDER [--seed N]      ORDER is AB or BA; one run per boot
  compare: resume.py --compare RUN_AB.json RUN_BA.json

Shared prefix S (~7k tokens, from --seed, default 4242) + two ~700-token suffixes A and B.
One run, ORDER=XY:
  fresh    S + U[X]  chat request; must be cold (cached_tokens <= 64), else exit 3.
  prime    raw completion of "<|im_start|>user\\n" + S, max_tokens=1: a cache checkpoint at the branch point.
           Must be raw: a chat message holding only S closes the user turn, so it ends on a different token.
  resumed  S + U[Y]  must resume from the branch point: len(S) - 64 <= cached_tokens <= len(S).
           Below the window = cache miss (OTS-830); above it = a deeper hit that skips the suffix prefill.
Within one server lifetime a prompt can't be both cold and branch-resumed (its own end-of-prompt checkpoint
is reused, cached ~= prompt_tokens), so the pairing is across boots: AB on one boot, BA on the other boot of
the same arm, same seed. --compare then checks fresh X (boot AB) == resumed X (boot BA) for both prompts.

Exit codes: 0 PASS; 1 RESUME-NOCACHE / RESUME-FAIL; 2 bad args or incomparable runs; 3 fresh request not cold.
"""
import hashlib, json, os, sys, time, urllib.request
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import qf_harness as H

MODEL = "Qwen3.8-Flash-Next"
SLACK = 64
PRIMES = int(os.environ.get("RESUME_PRIMES", "2"))
COMMON = "\n\nQuestion"  # text every suffix U[x] starts with: the branch point is the end of S + COMMON, not of S alone
TIMEOUT = 900


def post(path, payload):
    req = urllib.request.Request(H.API + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
        return json.loads(r.read())


def usage(j):
    u = j.get("usage") or {}
    return (u.get("prompt_tokens_details") or {}).get("cached_tokens"), u.get("prompt_tokens")


def chat(content):
    t0 = time.time()
    j = post("/v1/chat/completions", {"model": MODEL, "messages": [{"role": "user", "content": content}],
                                      "max_tokens": 128, "temperature": 0.0, "stream": False,
                                      "chat_template_kwargs": {"enable_thinking": False}})
    txt = j["choices"][0]["message"].get("content") or ""
    cached, ptoks = usage(j)
    return {"id": j.get("id"), "sha": hashlib.sha256(txt.encode()).hexdigest(), "text": txt, "cached": cached,
            "prompt_tokens": ptoks, "secs": round(time.time() - t0, 3)}


def measure(S):
    j = post("/v1/completions", {"model": MODEL, "prompt": "<|im_start|>user\n" + S, "max_tokens": 1,
                                 "temperature": 0.0, "stream": False})
    return usage(j)[1]


def prime(S, Z):
    # OTS-1534: a raw completion no longer stores a state ("kept 0"); the engine learns the shared prefix when a
    # second chat request diverges from the first inside the same prefix, so prime = a sibling chat S+U[Z].
    return chat(S + Z)


def run(out, order, seed):
    S = "Read this reference material carefully.\n\n" + H.prose(7000, seed)
    U = {"A": "\n\nQuestion A: list, in order, the first five items mentioned above and then explain the last one.\n\n"
              + H.prose(700, seed + 1),
         "B": "\n\nQuestion B: summarise the middle third of the material above in three sentences.\n\n"
              + H.prose(700, seed + 2)}
    x, y = order
    fr = chat(S + U[x])
    for i in range(PRIMES):
        pr = prime(S, f"\n\nQuestion Z{i}: name the longest word in the material above.\n\n" + H.prose(700, seed + 3 + i))
        print(f"RESUME-PRIME {i} cached={pr["cached"]} ptoks={pr["prompt_tokens"]} (sibling chat; learns the branch point)")
    rs = chat(S + U[y])
    s_tok = measure(S + COMMON)  # last: a raw completion before the pair perturbs which prefix the engine learns
    lo, hi = s_tok - SLACK, s_tok + 1  # +1: the learned shared state lands at len(S)+1 (OTS-1534 ruling); width unchanged
    rc = 0
    print(f"RESUME-INFO seed={seed} order={order} len_S_tokens={s_tok} window=[{lo},{hi}]")
    print(f"RESUME prompt={x} role=fresh cached={fr['cached']} ptoks={fr['prompt_tokens']} sha={fr['sha'][:16]} id={fr['id']}")
    print(f"RESUME prompt={y} role=resumed cached={rs['cached']} ptoks={rs['prompt_tokens']} sha={rs['sha'][:16]} id={rs['id']}")
    if fr["cached"] is None or fr["cached"] > SLACK:
        print(f"FRESH-NOT-COLD prompt={x} cached={fr['cached']} - pairing invalid (cache not cold or not reported)")
        rc = 3
    elif rs["cached"] is None or not lo <= rs["cached"] <= hi:
        print(f"RESUME-NOCACHE prompt={y} cached={rs['cached']} window=[{lo},{hi}] id={rs['id']}")
        rc = 1
    json.dump({"seed": seed, "order": order, "len_S_tokens": s_tok, "window": [lo, hi], "rc": rc,
               "rows": [{"role": "fresh", "key": x, **fr}, {"role": "resumed", "key": y, **rs}]},
              open(out, "w"), indent=1)
    return rc


def compare(p1, p2):
    a, b = json.load(open(p1)), json.load(open(p2))
    if a["seed"] != b["seed"] or {a["order"], b["order"]} != {"AB", "BA"}:
        print(f"RESUME-BADPAIR seeds={a['seed']},{b['seed']} orders={a['order']},{b['order']}")
        return 2
    if a["rc"] or b["rc"]:
        print(f"RESUME-BADPAIR run rc={a['rc']},{b['rc']} - a run failed its cold/cache check")
        return 2
    rows = {(r["role"], r["key"]): r for d in (a, b) for r in d["rows"]}
    rc = 0
    for k in "AB":
        f, r = rows[("fresh", k)], rows[("resumed", k)]
        ok = f["sha"] == r["sha"]
        print(f"RESUME prompt={k} fresh_sha={f['sha'][:16]} resumed_sha={r['sha'][:16]} cached={r['cached']} "
              f"{'PASS' if ok else 'FAIL'}")
        if not ok:
            print(f"RESUME-FAIL resumed != fresh for prompt {k}")
            rc = 1
    return rc


def main():
    args = sys.argv[1:]
    if args[:1] == ["--compare"] and len(args) == 3:
        sys.exit(compare(args[1], args[2]))
    if len(args) < 2 or args[1] not in ("AB", "BA"):
        print(__doc__)
        sys.exit(2)
    seed = int(args[args.index("--seed") + 1]) if "--seed" in args else 4242
    sys.exit(run(args[0], args[1], seed))


if __name__ == "__main__":
    main()

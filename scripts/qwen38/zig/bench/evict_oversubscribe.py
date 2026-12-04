#!/usr/bin/env python3
"""evict_oversubscribe.py BASE MODEL [--runs 3] [--tokens 9000] [--output FILE]

OTS-597's oversubscribed resume workload: the TF_CACHE_EVICT=decayed_resume arm's fair re-test. The 2026-11-20
KnobTest w3 resume cell kept one ~8.6k-token conversation against 24 fillers - 8.56 GiB of states in a 16 GiB
pool - so `victim()` never had a choice and the null measured the control twice. This recipe oversubscribes the
pool for certain, then resumes the conversation the policies disagree on.

Sizing (from the served tree's own numbers, shown in the output JSON):
  - a kept state of `at` tokens takes bytesFor(kv, at, head=true) (families/flashnext/cuda_snap.zig): fixed
    DeltaNet conv + state per layer (36 x 3,207,168 B) plus 2,368 B a token a layer over 12 attention layers and
    2,304 B a token for the MTP head's rows (bf16 KV) - a 8,607-token state is ~363 MiB, ~270 MiB on FP8 KV;
  - the pool is `--prompt-cache-gib` or its 16 GiB default (promptCacheBytes); the recipe reads the live budget
    and per-state bytes off GET /stats (prompt_cache.budget_bytes, prompt_cache.bytes / prompt_cache.states)
    instead of trusting either constant, and computes the state capacity C = budget / bytes_per_state;
  - one fresh ~`--tokens`-token conversation keeps one state (~prompt.len - 1 rows), so C conversations fill it.
    A must SURVIVE the fill before its resumes, so the recipe sends K = C - 1 fillers first: A1 + K states
    exactly fill the pool with nothing evicted, A the oldest. A is then resumed twice (A2a, A2b), earning the
    resume credit's u2 cap of 2, and M = C + 7 further fillers follow. The credit is worth 8 store clocks a
    point (prompt_cache_decay.zig `age`): under `main` A is the oldest victim at post-resume eviction #C
    (evicted by F2_(C-1)); under `decayed_resume` not until #(K+16) = #(C+15). M = C + 7 sits mid-window,
    seven evictions of margin each way. Filling past capacity BEFORE the resumes would evict A under both
    arms and the run would measure the control twice - the recipe refuses to run once the counters say that
    happened (a conversation that kept more than one state shifts the windows; the recipe reports it).

Sequence, per run (one stream, greedy, thinking off; every prompt is seeded from `--seed`, the run and its label, so a
cold boot sends the same A prompt):
  X_0..      flush (warm boots only): C + 18 throwaway conversations evict every state an earlier run left,
             credited ones included (a leftover credit is worth 16 clocks; the flush sends past it). Without
             this the next run's fill eats its own newest states around the leftover credit.
  A1         conversation A, ~--tokens tokens, 16 reply tokens: the reply that A3 is exactness-checked against
  F1_0..K-1  distinct fillers: fill the pool exactly (C - 1 of them); A must still be cached at A2a
  A2a, A2b   A again, twice: the resumes that earn the credit to its u2 cap (their cached_tokens must be A1's)
  F2_0..M-1  more distinct fillers: the pressure that evicts A under main order and spares it under the credit
  A3         A again: the measurement - cached_tokens, resume TTFT, and token_sha256 against A1's
With --cold-url, A's prompt is also sent once to that base (a cold boot of the same image, e.g. cache off) and
its token_sha256 is compared: the exactness check against a cold run of the same prompt. A's prompt depends only
on (seed, run, "A"), so the cold boot sends the same tokens A1 did - a uuid4 filler made that comparison void.

Per arm the leg reports: A3's TTFT (median of --runs), A3's cached_tokens, the eviction count and which policy
picked the victims (prompt_cache.evictions_by_policy deltas over the run, from /stats - OTS-597's 0053 counter),
the credited victims, and exactness (A3 == A1 == cold, token_sha256). Engagement: evictions > 0 on both arms, the
arm's own policy counted picks, credited victims > 0 on the B arm, and A3's cached_tokens differs (kept ~prompt
tokens under decayed_resume, 0 under main).

credited_victims is reported both ways: `credited_victims` is the per-run delta (counter after A3 minus the
post-flush reading), and `credited_victims_boot_total` is the /stats boot total at the end of each run. The delta
is not the engagement check: the flush evicts credited leftovers from earlier runs before the window opens, and A,
the only credited state, is never a victim inside it, so the delta reads 0 while the boot counted credited picks
(OTS-597 leg 2: B boots 3 and 2, A 0). Read the boot total.
"""
import argparse
import json
import statistics
import sys
import time
import urllib.error
import urllib.request
from random import Random

WORDS = ("lattice probe ferrule datum spindle gauge trellis offset stylus kinematic fixture wafer cosine baseline "
         "granite bearing encoder servo axis spline tolerance flatness runout").split()

# Timeouts and the demand cap, each with the source its number comes from:
# - /stats is answered from memory on localhost; 30 s is 3x the harness's own model-list read
#   (`curl -s --max-time 10 "$URL/v1/models"` in docs/knob-receipt-2026-11-20/scripts/run_knobs.sh).
STATS_TIMEOUT_S = 30
# - a generation may not outlive the harness's boot cap: run_knobs.sh boots every arm under `timeout 1800`.
STREAM_TIMEOUT_S = 1800
# - the leg-2 workload demands 2.39x its pool (docs/receipts/OTS-597-evict-leg2/RESULT.md); 3x refuses only a
#   pool mis-sized below the measured shape.
DEMAND_CAP_X = 3


def filler(tokens: int, rnd: Random) -> str:
    """One conversation prompt. Deterministic for a given Random: no uuid4, so a prompt is reproducible from its seed."""
    lines = max(1, int(tokens / 21.8))
    out = [f"Record {rnd.getrandbits(32):08x} of the number set."]
    for i in range(lines):
        out.append(f"{i + 1}. " + " ".join(rnd.choice(WORDS) for _ in range(12)))
    return "\n".join(out)


def prompt_for(seed: int, run: int, label: str, tokens: int) -> str:
    """A prompt that depends only on (seed, run, label): the same label is the same prompt on every boot, and a
    cold boot can send A's prompt A1 sent (OTS-597: a uuid4 filler made the cold exactness check compare two
    different prompts)."""
    return filler(tokens, Random(f"{seed}:{run}:{label}"))


def get_json(base: str, path: str):
    with urllib.request.urlopen(base + path, timeout=STATS_TIMEOUT_S) as resp:
        return json.load(resp)


def prompt_cache_stats(base: str) -> dict:
    st = get_json(base, "/stats")
    pc = st.get("prompt_cache")
    if not isinstance(pc, dict):
        raise SystemExit("/stats has no prompt_cache block: this build predates the OTS-597 counters; rebuild "
                         "with patches/main-b25ea98de-r5-dev 0053")
    if "evictions_by_policy" not in pc:
        raise SystemExit("/stats prompt_cache has no evictions_by_policy: the 0053 counter is missing; the "
                         "engagement check would be blind")
    if "credited_victims" not in pc:
        raise SystemExit("/stats prompt_cache has no credited_victims: the 0054 counter is missing; the credit's "
                         "own effect would be invisible")
    return pc


def size_pool(pc0: dict):
    """(per_state_bytes, capacity_states) from a /stats prompt_cache block.

    Sized from the conversation-sized states only. /stats bytes/states is NOT the per-conversation figure: a
    live pool also holds tiny resident entries (a hot 2-token branched state of ~110 MiB that every request
    resumes at, a 9-token one) that halved the 2026-12-03 spark6 estimate (194.6 MiB against the real ~364 MiB
    for 8.6k tokens), so the "exactly full" fill overflowed the pool and evicted A before its resume.
    Capacity keeps one state of headroom: the fit is within a percent of the next integer at the 4 GiB pool."""
    entries = pc0.get("entries") or []
    big = sorted(e["bytes"] for e in entries if e.get("at", 0) >= 1000)
    if big:
        per_state = big[len(big) // 2]
        resident_small = sum(e["bytes"] for e in entries if e.get("at", 0) < 1000)
    else:
        per_state = pc0["bytes"] / pc0["states"]
        resident_small = 0
    return per_state, int((pc0["budget_bytes"] - resident_small) // per_state) - 1


def evictions(pc: dict) -> int:
    return sum(pc.get("evictions_by_policy", {}).values())


def credited(pc: dict) -> int:
    return pc.get("credited_victims", 0)


def credited_boot_totals(runs) -> list:
    """The /stats `credited_victims` boot total at the end of each run (cumulative for the boot).

    Not the per-run delta: the flush evicts earlier runs' credited leftovers before the window opens, so a run
    whose boot counted credited picks can still report a delta of 0 (OTS-597 leg 2: B boots 3 and 2, A 0).
    """
    return [r["credited_boot_total"] for r in runs]


def stream(base: str, model: str, prompt: str, tokens: int) -> dict:
    body = {
        "model": model,
        "max_tokens": tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    first = None
    texts = []
    runtime = {}
    usage = {}
    with urllib.request.urlopen(req, timeout=STREAM_TIMEOUT_S) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except ValueError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            tf = obj.get("tensorfold")
            if isinstance(tf, dict):
                runtime.update(tf)
            for choice in obj.get("choices") or []:
                delta = choice.get("delta") or {}
                text = delta.get("content") or delta.get("reasoning_content") or ""
                if choice.get("delta", {}).get("tool_calls"):
                    text = text or "\x00"
                if text:
                    if first is None:
                        first = time.perf_counter()
                    texts.append(text)
    end = time.perf_counter()
    return {
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "ttft_s": (first - t0) if first is not None else None,
        "elapsed_s": end - t0,
        "token_sha256": runtime.get("token_sha256") or runtime.get("token_sha"),
        "complete": first is not None,
    }


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("base", help="the arm's serve, http://127.0.0.1:<port>")
    p.add_argument("model")
    p.add_argument("--runs", type=int, default=3, help="independent sequences; A3's TTFT is their median")
    p.add_argument("--tokens", type=int, default=9000, help="per-conversation prompt size")
    p.add_argument("--reply", type=int, default=16)
    p.add_argument("--post-resume-margin", type=int, default=7,
                   help="fillers past capacity after the resumes (M - C); the discriminator window is "
                        "[C, C+15) with the credit at its cap of 2, so 7 sits mid-window")
    p.add_argument("--cap", type=int, default=DEMAND_CAP_X, help="hard cap on demand/budget: the leg-2 workload runs "
                   "at 2.39x (docs/receipts/OTS-597-evict-leg2/RESULT.md), so 3x refuses only a pool mis-sized below "
                   "the measured shape")
    p.add_argument("--cold-url", help="optional second base (cold boot of the same image): exactness check")
    p.add_argument("--seed", type=int, default=597)
    p.add_argument("--output")
    a = p.parse_args(argv)
    base = a.base.rstrip("/")

    pc0 = prompt_cache_stats(base)
    if pc0["states"] < 1 or pc0["bytes"] < 1:
        raise SystemExit("send one warm-up request first: the recipe needs a kept state to read per-state bytes")
    per_state, capacity = size_pool(pc0)
    if capacity < 4:
        raise SystemExit(f"pool capacity {capacity} states is too small to oversubscribe")
    k = capacity - 1  # A1 + K states exactly fill the pool: A survives to its resumes, nothing evicted yet
    m = capacity + a.post_resume_margin
    total = 1 + k + 2 + m
    demand_gib = total * per_state / (1 << 30)
    budget_gib = pc0["budget_bytes"] / (1 << 30)
    print(f"pool {pc0['budget_bytes'] >> 20} MiB, per-state {per_state / (1 << 20):.1f} MiB -> capacity "
          f"{capacity} states; K={k} fillers pre-resume, M={m} post-resume; {total} conversations "
          f"(~{total * a.tokens} tokens) demanding {demand_gib:.1f} GiB of a {budget_gib:.1f} GiB pool "
          f"({demand_gib / budget_gib:.2f}x)", flush=True)
    if demand_gib > a.cap * budget_gib:
        raise SystemExit(f"demand {demand_gib:.1f} GiB passes the --cap {a.cap}x guard")

    runs = []
    for run in range(a.runs):
        rows = []
        ev0 = evictions(prompt_cache_stats(base))
        cr0 = credited(prompt_cache_stats(base))

        def send(label: str, prompt: str) -> dict:
            r = stream(base, a.model, prompt, a.reply)
            r["label"] = label
            rows.append(r)
            print(f"run{run} {label} prompt {r['prompt_tokens']} cached {r['cached_tokens']} "
                  f"ttft {r['ttft_s']:.3f} sha {str(r['token_sha256'])[:12]}", flush=True)
            return r

        conv = prompt_for(a.seed, run, "A", a.tokens)
        st0 = prompt_cache_stats(base)
        if st0["states"] > 0:  # a warm boot: evict every leftover first, credited ones included
            for i in range(st0["states"] + capacity + 18):
                send(f"X_{i}", prompt_for(a.seed, run, f"X_{i}", a.tokens))
        ev0 = evictions(prompt_cache_stats(base))
        cr0 = credited(prompt_cache_stats(base))
        a1 = send("A1", conv)
        for i in range(k):
            send(f"F1_{i}", prompt_for(a.seed, run, f"F1_{i}", a.tokens))
        evicted_pre = evictions(prompt_cache_stats(base)) - ev0
        if evicted_pre > 0:
            # expected on a warm boot: the fill evicts earlier runs' leftovers first; A's own survival
            # is decided at A2a below, and a run whose A2a misses cannot discriminate
            print(f"run{run} {evicted_pre} evictions before the resumes (earlier runs' leftovers; "
                  f"the check is A2a's cached_tokens)", flush=True)
        a2a = send("A2a", conv)
        a2b = send("A2b", conv)  # the second resume lifts the credit to its u2 cap of 2
        if a2a["cached_tokens"] is None or a2a["cached_tokens"] < a2a["prompt_tokens"] * 0.9:
            print(f"run{run} WARNING: A was not cached at its resume (A2a cached_tokens "
                  f"{a2a['cached_tokens']}): the fill evicted it, this run cannot discriminate", flush=True)
        for i in range(m):
            send(f"F2_{i}", prompt_for(a.seed, run, f"F2_{i}", a.tokens))
        a3 = send("A3", conv)
        pc1 = prompt_cache_stats(base)
        run_rows = {
            "run": run,
            "capacity_states": capacity,
            "fillers_pre": k,
            "fillers_post": m,
            "evictions_start": ev0,
            "evictions_end": evictions(pc1),
            "evictions_by_policy_end": pc1.get("evictions_by_policy"),
            "credited_start": cr0,
            "credited_end": credited(pc1),
            "credited_boot_total": credited(pc1),
            "evicted_pre_resume_at_filler": evicted_pre,
            "rows": rows,
            "a1": a1, "a2a": a2a, "a2b": a2b, "a3": a3,
            "a2_resumed": a2a["cached_tokens"] is not None and a2a["cached_tokens"] >= a2a["prompt_tokens"] * 0.9,
            "a3_kept": a3["cached_tokens"] is not None and a3["cached_tokens"] >= a3["prompt_tokens"] * 0.9,
            "exact_in_boot": a3["token_sha256"] is not None and a3["token_sha256"] == a1["token_sha256"],
        }
        if a.cold_url:
            cold = stream(a.cold_url.rstrip("/"), a.model, conv, a.reply)
            run_rows["cold"] = cold
            run_rows["exact_vs_cold"] = (cold["token_sha256"] is not None and
                                         cold["token_sha256"] == a3["token_sha256"])
            print(f"run{run} cold sha {str(cold['token_sha256'])[:12]} exact_vs_cold "
                  f"{run_rows['exact_vs_cold']}", flush=True)
        runs.append(run_rows)
        print(f"run{run} evictions {ev0} -> {run_rows['evictions_end']} "
              f"({run_rows['evictions_by_policy_end']}), credited {run_rows['credited_end'] - run_rows['credited_start']} "
              f"(boot total {run_rows['credited_boot_total']}); "
              f"A3 cached {a3['cached_tokens']}, exact_in_boot {run_rows['exact_in_boot']}", flush=True)

    ttfts = [r["a3"]["ttft_s"] for r in runs if r["a3"]["ttft_s"] is not None]
    summary = {
        "base": base,
        "model": a.model,
        "tokens": a.tokens,
        "runs": runs,
        "pool_budget_bytes": pc0["budget_bytes"],
        "per_state_bytes": per_state,
        "capacity_states": capacity,
        "fillers_pre": k,
        "fillers_post": m,
        "a3_ttft_median_s": statistics.median(ttfts) if ttfts else None,
        "a2_resumed_all": all(r["a2_resumed"] for r in runs),
        "a3_cached_tokens": [r["a3"]["cached_tokens"] for r in runs],
        "evictions_total": [r["evictions_end"] - r["evictions_start"] for r in runs],
        "evictions_by_policy": [r["evictions_by_policy_end"] for r in runs],
        "credited_victims": [r["credited_end"] - r["credited_start"] for r in runs],
        "credited_victims_boot_total": credited_boot_totals(runs),
        "exact_in_boot_all": all(r["exact_in_boot"] for r in runs),
        "exact_vs_cold_all": (all(r["exact_vs_cold"] for r in runs) if a.cold_url else None),
    }
    print(f"SUMMARY a3_ttft_median {summary['a3_ttft_median_s']} cached {summary['a3_cached_tokens']} "
          f"evictions {summary['evictions_total']} by_policy {summary['evictions_by_policy']} "
          f"credited {summary['credited_victims']} "
          f"credited_boot_total {summary['credited_victims_boot_total']} "
          f"exact_in_boot {summary['exact_in_boot_all']}", flush=True)
    if a.output:
        open(a.output, "w", encoding="utf-8").write(json.dumps(summary, indent=2) + "\n")
    ok = (all(r["complete"] for run in runs for r in run["rows"]) and summary["exact_in_boot_all"] and
          summary["a2_resumed_all"] and
          (summary["exact_vs_cold_all"] is None or summary["exact_vs_cold_all"]))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""evict_replay.py - shape-faithful real-traffic replay harness for TF_CACHE_EVICT (OTS-905).

Drives a shape-faithful multi-conversation trace extracted from real qwen3.8-local serve metadata
(spark6 rank0 logs + optional LiteLLM SpendLogs timing) against a TensorFold serve at its production
pool size, without copying any prompt contents or secrets off the serving host.

Subcommands:
  extract   Parse spark6 rank0-*.log metadata (timestamps, prompt/cached/completion token counts)
            into a frozen, deterministic, shape-faithful JSON trace (zero prompt text, zero secrets).
  run       Replay a trace JSON against a live serve at its configured pool size and record per-turn
            TTFT, cached_tokens, /stats eviction counters by policy, credited_victims, and optional
            cold-run exactness checks.
  cold-ref  Run only the deterministic exactness sample of a trace against a cache-off cold boot
            (--prompt-cache-gib 0) so single-GPU boxes (spark6) can verify exactness across ABBA boots.
  compare   Evaluate ABBA arm outputs + cold-ref JSON against the pre-registered OTS-905 pass rule.

Standard library only; reuses HTTP streaming and /stats helpers from evict_oversubscribe.py.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import hashlib
import json
import math
import os
from random import Random
import re
import statistics
import sys
import threading
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import evict_oversubscribe as eo  # noqa: E402

SCHEMA_VERSION = 1

# Prompt-size strata for per-cell non-regression checks (derived from Dec 4-6 qwen3.8-local
# prompt_tokens distribution: p10 ~12k, p50 ~41-46k, p90 ~80k, max ~146k).
PROMPT_STRATA = (
    ("lt16k", 0, 16000),
    ("16k_48k", 16000, 48000),
    ("48k_80k", 48000, 80000),
    ("ge80k", 80000, 10**9),
)

# Log line patterns from tensorfold-native serve (spark6 ~/qwen38-logs/rank0-*.log).
RE_DONE = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)\s+\[tensorfold\] done chatcmpl-\w+\s+"
    r"prompt=(\d+)\s+cached=(\d+)\s+thinking=(\w+)\s+effort=(\S+)\s+tokens=(\d+)"
)
RE_PC = re.compile(
    r"^(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d+Z)\s+info: prompt cache:\s+"
    r"(\d+) tokens, resumed at (\d+), kept (\d+);\s+(\d+) states,\s+"
    r"(\d+) MiB and (\d+) MiB spare of (\d+) MiB\s+\(hits (\d+), misses (\d+), evicted (\d+)"
)

# Reconstruction constants, each with its empirical source from spark6 rank0-20261204..06.log:
# - Chat template closing tokens between a kept prompt and the next resumed prefix are 5 tokens on
#   Qwen3.8-Flash-Next (e.g. prompt=32828 -> resumed at 32823); 64 allows tool/role framing delta.
RESUME_SUFFIX_TOLERANCE_TOKENS = 64
# - Minimum cached_tokens to count as a real conversation prefix hit rather than a 2-token template hit
#   (OTS-597/0054: template entries sit at 2..21 tokens; real prompts are >= 1000 tokens).
MIN_CONV_HIT_TOKENS = 100
# - Minimum prompt size to treat a cold miss as a candidate evicted-resume continuation (excludes
#   short health/canary probes at 13..59 tokens and fresh ~7.6k system-prompt turn-0 starts).
MIN_EVICTED_RESUME_PROMPT = 12000
# - Minimum prior conversation length eligible to own an evicted-resume continuation (excludes
#   13-token health probes so they can never be linked to a real conversation).
MIN_PARENT_PROMPT_FOR_EVICT_LINK = 4000
# - Maximum extra tool-output growth beyond prev completion_tokens when linking an evicted resume
#   (observed agent turn deltas in 2026-12-04T18:00Z..18:30Z: 100..9,500 tokens).
MAX_TOOL_RESULT_GROWTH_TOKENS = 10000
# - Maximum wall gap between a conversation's prior turn end and its evicted-resume turn end
#   (observed turn_gap_s p90 = 203 s, max = 555 s in 2026-12-04T18:00Z..18:30Z).
MAX_EVICT_LINK_GAP_S = 600.0
# - Token-per-line factor calibrated directly against Qwen3.8's tokenizer in evict_oversubscribe.py:77
#   (int(tokens / 21.8) produces ~8,600..9,000 tokens for --tokens 9000).
TOKENS_PER_SYNTH_LINE = 21.8
# - Resumed-turn hit threshold: a turn with cached_tokens >= 50% of its previous turn's prompt_tokens
#   recovered the conversation's kept state rather than only a 2-token template entry.
RESUMED_HIT_FRACTION = 0.50
# - Cross-boot prompt-cache pool budget tolerance: live spark6 MemAvailable drift across boots inside
#   one window stays within 5% (spark6 rank0-20261204..06.log), while a 4 GiB test pool vs 6.2 GiB
#   production pool differs by >35%.
POOL_BUDGET_DRIFT_TOLERANCE = 0.05


def stratum_for(prompt_tokens: int) -> str:
    for name, lo, hi in PROMPT_STRATA:
        if lo <= prompt_tokens < hi:
            return name
    return PROMPT_STRATA[-1][0]


def percentile(values: list, q: float):
    """Linear-interpolated percentile matching PostgreSQL percentile_cont(q)."""
    if not values:
        return None
    s = sorted(values)
    if len(s) == 1:
        return float(s[0])
    pos = q * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(lo + 1, len(s) - 1)
    frac = pos - lo
    return float(s[lo] + frac * (s[hi] - s[lo]))


def _parse_iso_ts(ts: str) -> float:
    return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()


def extract_trace_from_rank0_lines(lines, start_iso: str, end_iso: str, source_label: str,
                                   skip_probes: bool = True) -> dict:
    """Extract a shape-faithful, zero-content trace dict from rank0-*.log lines.

    Only numeric/structural metadata is parsed: timestamps (converted to relative offsets),
    prompt_tokens, cached_tokens, completion_tokens, thinking flag, and cache budget/eviction stats.
    No prompt text, chatcmpl IDs, or secrets are kept.
    """
    rows = []
    budgets = set()
    ev_first = None
    ev_last = None
    for line in lines:
        mp = RE_PC.match(line)
        if mp:
            ts = mp.group(1)
            if start_iso <= ts <= end_iso:
                budgets.add(int(mp.group(8)))
                ev = int(mp.group(11))
                if ev_first is None:
                    ev_first = ev
                ev_last = ev
            continue
        md = RE_DONE.match(line)
        if md:
            ts, p_s, c_s, th_s, _ef, out_s = md.groups()
            if start_iso <= ts <= end_iso:
                p_tok = int(p_s)
                c_tok = int(c_s)
                out_tok = int(out_s)
                if skip_probes and out_tok <= 2 and (p_tok <= 100 or (p_tok == c_tok and th_s == "False")):
                    continue
                rows.append({
                    "t": _parse_iso_ts(ts),
                    "prompt_tokens": p_tok,
                    "prod_cached_tokens": c_tok,
                    "thinking": th_s == "True",
                    "reply_tokens": out_tok,
                })

    if not rows:
        raise ValueError(f"no matching completed requests in [{start_iso}, {end_iso}]")

    # Step 1: exact prefix-resume chain linking (cached > MIN_CONV_HIT_TOKENS matching prev_prompt - k).
    chains = []
    prewindow_hits = 0
    for idx, r in enumerate(rows):
        p = r["prompt_tokens"]
        c = r["prod_cached_tokens"]
        matched = None
        if c > MIN_CONV_HIT_TOKENS:
            for ch in reversed(chains):
                if 0 <= ch["last_p"] - c <= RESUME_SUFFIX_TOLERANCE_TOKENS and p >= c:
                    matched = ch
                    break
            if matched is None:
                for ch in reversed(chains):
                    for tr in reversed(ch["turns"]):
                        if 0 <= tr["prompt_tokens"] - c <= RESUME_SUFFIX_TOLERANCE_TOKENS and p >= c:
                            matched = ch
                            break
                    if matched is not None:
                        break
            if matched is None:
                prewindow_hits += 1
        if matched is None:
            matched = {"id": len(chains), "turns": [], "last_p": p}
            chains.append(matched)
        tr = dict(r, _idx=idx, evicted_resume_link=False)
        matched["turns"].append(tr)
        matched["last_p"] = p

    # Step 2: link post-eviction resumes (large cold miss continuing a recently ended conversation).
    active = {ch["id"]: ch for ch in chains}
    used_prev = set()
    evicted_resume_links = 0
    for ch in list(chains):
        first = ch["turns"][0]
        if first["prompt_tokens"] >= MIN_EVICTED_RESUME_PROMPT and first["prod_cached_tokens"] <= MIN_CONV_HIT_TOKENS:
            best = None
            for pid, pch in active.items():
                if pid >= ch["id"] or pid in used_prev:
                    continue
                last = pch["turns"][-1]
                if last["prompt_tokens"] < MIN_PARENT_PROMPT_FOR_EVICT_LINK:
                    continue
                if last["_idx"] < first["_idx"]:
                    growth = first["prompt_tokens"] - last["prompt_tokens"]
                    gap_s = first["t"] - last["t"]
                    max_growth = last["reply_tokens"] + MAX_TOOL_RESULT_GROWTH_TOKENS
                    if 20 <= growth <= max_growth and 0.0 <= gap_s <= MAX_EVICT_LINK_GAP_S:
                        score = (abs(growth - last["reply_tokens"]), gap_s)
                        if best is None or score < best[0]:
                            best = (score, pid)
            if best is not None:
                pid = best[1]
                used_prev.add(pid)
                target = active[pid]
                for tr in ch["turns"]:
                    if tr is first:
                        tr["evicted_resume_link"] = True
                    target["turns"].append(tr)
                del active[ch["id"]]
                evicted_resume_links += 1

    # Assign stable conversation IDs ordered by first appearance.
    final_chains = sorted(active.values(), key=lambda c: c["turns"][0]["_idx"])
    conv_map = {}
    for cid, ch in enumerate(final_chains):
        conv_name = f"C{cid:02d}"
        ch["turns"].sort(key=lambda tr: tr["_idx"])
        for tidx, tr in enumerate(ch["turns"]):
            conv_map[tr["_idx"]] = (conv_name, tidx, tr["evicted_resume_link"])

    t0 = rows[0]["t"]
    turns = []
    conv_prev_t = {}
    conv_prev_p = {}
    for seq, r in enumerate(rows):
        conv_id, turn_idx, ev_link = conv_map[seq]
        t_off = round(r["t"] - t0, 3)
        prev_t = conv_prev_t.get(conv_id)
        think_gap_s = round(max(0.0, t_off - prev_t), 3) if prev_t is not None else 0.0
        prev_p = conv_prev_p.get(conv_id)
        turns.append({
            "seq": seq,
            "t_offset_s": t_off,
            "think_gap_s": think_gap_s,
            "conv_id": conv_id,
            "turn_idx": turn_idx,
            "shared_prefix_group": None,
            "shared_prefix_tokens": 0,
            "prompt_tokens": r["prompt_tokens"],
            "prev_prompt_tokens": prev_p,
            "reply_tokens": r["reply_tokens"],
            "thinking": r["thinking"],
            "prod_cached_tokens": r["prod_cached_tokens"],
            "is_evicted_resume": ev_link,
        })
        conv_prev_t[conv_id] = t_off
        conv_prev_p[conv_id] = r["prompt_tokens"]

    prompts = [t["prompt_tokens"] for t in turns]
    replies = [t["reply_tokens"] for t in turns]
    gaps = [t["think_gap_s"] for t in turns if t["turn_idx"] >= 1]
    multi_convs = sum(1 for ch in final_chains if len(ch["turns"]) >= 2)
    meta = {
        "source": source_label,
        "window_start": start_iso,
        "window_end": end_iso,
        "requests": len(turns),
        "conversations": len(final_chains),
        "multi_turn_conversations": multi_convs,
        "resumed_turns": sum(1 for t in turns if t["turn_idx"] >= 1),
        "evicted_resume_links": evicted_resume_links,
        "prewindow_or_shared_hits": prewindow_hits,
        "prod_budget_mib": sorted(budgets),
        "prod_evictions_delta": (ev_last - ev_first) if (ev_first is not None and ev_last is not None) else None,
        "prompt_tokens_p50": int(round(percentile(prompts, 0.50) or 0)),
        "prompt_tokens_p95": int(round(percentile(prompts, 0.95) or 0)),
        "prompt_tokens_max": max(prompts),
        "reply_tokens_p50": int(round(percentile(replies, 0.50) or 0)),
        "reply_tokens_p95": int(round(percentile(replies, 0.95) or 0)),
        "turn_gap_p50_s": round(percentile(gaps, 0.50) or 0.0, 2),
        "turn_gap_p90_s": round(percentile(gaps, 0.90) or 0.0, 2),
        "contains_prompt_text": False,
        "contains_secrets": False,
    }
    return {"schema_version": SCHEMA_VERSION, "meta": meta, "turns": turns}


class PromptSynthesizer:
    """Deterministic, prefix-preserving synthetic prompt builder for shape-faithful replays.

    Every (seed, conv_id) maps to a deterministic line stream:
    - If a turn specifies shared_prefix_group and shared_prefix_tokens > 0, the prompt begins with
      the deterministic line stream for (seed, "shared", shared_prefix_group) of that token length.
    - The conversation-specific body starts with a unique seeded header so distinct conversations
      never collide accidentally, then extends line-by-line as prompt_tokens grows across turns.
    - Turn k >= 1 strictly extends turn k-1's exact string whenever prompt_tokens[k] >= prompt_tokens[k-1],
      so TensorFold's prompt cache sees the exact same shared-prefix structure as real multi-turn chats.
    - Prompts depend ONLY on (seed, shared_prefix_group, shared_prefix_tokens, conv_id, prompt_tokens),
      never on arrival order or other conversations, so cold-ref sends byte-identical prompts.
    """

    def __init__(self, seed: int):
        self.seed = seed
        self._lock = threading.Lock()
        self._streams = {}  # key -> {"rnd": Random, "lines": [str, ...]}

    def _lines_for(self, key: str, header: str, count: int) -> list:
        with self._lock:
            st = self._streams.get(key)
            if st is None:
                rnd = Random(f"{self.seed}:{key}")
                first = f"{header} {rnd.getrandbits(32):08x} of the number set."
                st = {"rnd": rnd, "lines": [first]}
                self._streams[key] = st
            lines = st["lines"]
            rnd = st["rnd"]
            while len(lines) < count:
                idx = len(lines)
                lines.append(f"{idx}. " + " ".join(rnd.choice(eo.WORDS) for _ in range(12)))
            return list(lines[:count])

    def prompt_for_turn(self, turn: dict) -> str:
        target_tokens = int(turn["prompt_tokens"])
        shared_tokens = int(turn.get("shared_prefix_tokens") or 0)
        shared_group = turn.get("shared_prefix_group")
        parts = []
        if shared_group and shared_tokens > 0:
            s_lines = max(1, int(round(shared_tokens / TOKENS_PER_SYNTH_LINE)))
            parts.extend(self._lines_for(f"shared:{shared_group}", f"Shared {shared_group}", s_lines))
            rem_tokens = max(0, target_tokens - shared_tokens)
        else:
            rem_tokens = target_tokens
        if rem_tokens > 0 or not parts:
            c_lines = max(1, int(round(rem_tokens / TOKENS_PER_SYNTH_LINE)))
            conv_id = turn["conv_id"]
            parts.extend(self._lines_for(f"conv:{conv_id}", f"Record {conv_id}", c_lines))
        return "\n".join(parts)


def select_exact_sample(turns: list, sample_size: int) -> list:
    """Deterministically select up to sample_size resumed turns stratified across prompt sizes.

    Prefers resumed turns (turn_idx >= 1), prioritizing reconstructed evicted resumes first within
    each stratum so the exactness check covers the exact turns where eviction policies disagree.
    """
    if sample_size <= 0:
        return []
    resumed = [t for t in turns if t["turn_idx"] >= 1]
    if not resumed:
        resumed = list(turns)
    by_stratum = {name: [] for name, _, _ in PROMPT_STRATA}
    for t in resumed:
        by_stratum[stratum_for(t["prompt_tokens"])].append(t)
    for name in by_stratum:
        by_stratum[name].sort(key=lambda t: (0 if t.get("is_evicted_resume") else 1, -t["turn_idx"], t["seq"]))

    picked = []
    seen = set()
    # Round-robin across strata so every populated prompt-size bucket is represented.
    while len(picked) < sample_size:
        progressed = False
        for name, _, _ in PROMPT_STRATA:
            bucket = by_stratum[name]
            while bucket and bucket[0]["seq"] in seen:
                bucket.pop(0)
            if bucket and len(picked) < sample_size:
                item = bucket.pop(0)
                picked.append(item["seq"])
                seen.add(item["seq"])
                progressed = True
        if not progressed:
            break
    return sorted(picked)


def stream_turn(base: str, model: str, prompt: str, max_tokens: int, enable_thinking: bool = False) -> dict:
    """Send one greedy chat completion request and measure client TTFT + usage + token_sha256."""
    body = {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
        "messages": [{"role": "user", "content": prompt}],
    }
    import urllib.request
    req = urllib.request.Request(
        base + "/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first = None
    runtime = {}
    usage = {}
    with urllib.request.urlopen(req, timeout=eo.STREAM_TIMEOUT_S) as resp:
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
                if delta.get("tool_calls"):
                    text = text or "\x00"
                if text and first is None:
                    first = time.perf_counter()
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


def _policy_delta(after: dict, before: dict) -> dict:
    keys = sorted(set(after.keys()) | set(before.keys()))
    return {k: int(after.get(k, 0)) - int(before.get(k, 0)) for k in keys}


def summarize_rows(rows: list) -> dict:
    """Compute overall, resumed-turn, and per-stratum TTFT and cache hit metrics."""
    def _metrics(subset: list) -> dict:
        ttfts = [r["ttft_s"] for r in subset if r.get("ttft_s") is not None]
        ptoks = sum(r["prompt_tokens"] for r in subset if r.get("prompt_tokens"))
        ctoks = sum(r["cached_tokens"] for r in subset if r.get("cached_tokens") is not None)
        resumed_sub = [r for r in subset if r["turn_idx"] >= 1]
        resumed_hits = 0
        for r in resumed_sub:
            prev_p = r.get("prev_prompt_tokens") or r.get("prompt_tokens") or 0
            c = r.get("cached_tokens") or 0
            if prev_p > 0 and c >= prev_p * RESUMED_HIT_FRACTION:
                resumed_hits += 1
        return {
            "count": len(subset),
            "complete_count": sum(1 for r in subset if r.get("complete") and not r.get("error")),
            "ttft_p50_s": percentile(ttfts, 0.50),
            "ttft_p95_s": percentile(ttfts, 0.95),
            "ttft_mean_s": statistics.mean(ttfts) if ttfts else None,
            "prompt_tokens_sum": ptoks,
            "cached_tokens_sum": ctoks,
            "cached_token_ratio": (ctoks / ptoks) if ptoks > 0 else None,
            "resumed_count": len(resumed_sub),
            "resumed_hit_count": resumed_hits,
            "resumed_hit_rate": (resumed_hits / len(resumed_sub)) if resumed_sub else None,
        }

    resumed_all = [r for r in rows if r["turn_idx"] >= 1]
    evicted_resumes = [r for r in rows if r.get("is_evicted_resume")]
    by_stratum = {}
    for name, _, _ in PROMPT_STRATA:
        sub = [r for r in resumed_all if stratum_for(r["target_prompt_tokens"]) == name]
        if sub:
            by_stratum[name] = _metrics(sub)
    return {
        "all_turns": _metrics(rows),
        "resumed_turns": _metrics(resumed_all),
        "evicted_resume_turns": _metrics(evicted_resumes),
        "resumed_by_stratum": by_stratum,
    }


def load_trace(path: str) -> tuple:
    with open(path, "rb") as f:
        raw = f.read()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode("utf-8"))
    if doc.get("schema_version") != SCHEMA_VERSION or not isinstance(doc.get("turns"), list):
        raise SystemExit(f"invalid trace schema in {path}: expected schema_version={SCHEMA_VERSION} and turns list")
    return doc, sha


def run_replay(base: str, model: str, trace_doc: dict, trace_sha: str, *,
               concurrency: int = 8, time_scale: float = 0.0, reply_tokens: int = 16,
               thinking_mode: str = "off", seed: int = 905, min_pool_gib: float = 0.0,
               exact_sample: int = 8, cold_url: str = None, serial_reverify: bool = True,
               output: str = None) -> tuple:
    """Execute a trace replay against base and return (exit_code, result_dict)."""
    base = base.rstrip("/")
    turns = trace_doc["turns"]
    if not turns:
        raise SystemExit("trace contains zero turns")
    if concurrency < 1:
        raise SystemExit(f"concurrency must be >= 1, got {concurrency}")

    pc_before = eo.prompt_cache_stats(base)
    budget_bytes = int(pc_before.get("budget_bytes") or 0)
    budget_gib = budget_bytes / (1 << 30)
    if min_pool_gib > 0.0 and budget_gib < min_pool_gib:
        raise SystemExit(
            f"live prompt cache budget {budget_gib:.2f} GiB is below --min-pool-gib {min_pool_gib:.2f} "
            "(refusing to measure a mis-sized test pool)"
        )

    synth = PromptSynthesizer(seed)
    sample_seqs = set(select_exact_sample(turns, exact_sample))

    # Pre-build per-conversation ordering events so turn k+1 never starts before turn k completes.
    turn_done = {t["seq"]: threading.Event() for t in turns}
    prev_seq_for = {}
    last_seq_by_conv = {}
    for t in turns:
        cid = t["conv_id"]
        if cid in last_seq_by_conv:
            prev_seq_for[t["seq"]] = last_seq_by_conv[cid]
        last_seq_by_conv[cid] = t["seq"]

    start_mono = time.perf_counter()
    results_by_seq = {}
    res_lock = threading.Lock()
    print_lock = threading.Lock()

    def _run_one(turn: dict) -> dict:
        seq = turn["seq"]
        prev_seq = prev_seq_for.get(seq)
        if prev_seq is not None:
            turn_done[prev_seq].wait()
        if time_scale > 0.0:
            target_t = start_mono + float(turn["t_offset_s"]) * time_scale
            wait_s = target_t - time.perf_counter()
            if wait_s > 0:
                time.sleep(wait_s)
        prompt = synth.prompt_for_turn(turn)
        max_toks = reply_tokens if reply_tokens > 0 else max(1, int(turn["reply_tokens"]))
        enable_thinking = bool(turn["thinking"]) if thinking_mode == "trace" else False
        error = None
        try:
            r = stream_turn(base, model, prompt, max_toks, enable_thinking=enable_thinking)
        except Exception as exc:  # noqa: BLE001 - recorded loudly and fails exit code
            error = f"{type(exc).__name__}: {exc}"
            r = {
                "prompt_tokens": None,
                "cached_tokens": None,
                "completion_tokens": None,
                "ttft_s": None,
                "elapsed_s": None,
                "token_sha256": None,
                "complete": False,
            }
        row = {
            "seq": seq,
            "conv_id": turn["conv_id"],
            "turn_idx": turn["turn_idx"],
            "is_evicted_resume": bool(turn.get("is_evicted_resume")),
            "target_prompt_tokens": int(turn["prompt_tokens"]),
            "prev_prompt_tokens": turn.get("prev_prompt_tokens"),
            "max_tokens_sent": max_toks,
            "thinking_sent": enable_thinking,
            "in_exact_sample": seq in sample_seqs,
            "error": error,
            **r,
        }
        with res_lock:
            results_by_seq[seq] = row
        turn_done[seq].set()
        with print_lock:
            ttft_str = f"{row['ttft_s']:.3f}s" if row["ttft_s"] is not None else "ERR"
            sha_str = str(row["token_sha256"])[:12] if row["token_sha256"] else "none"
            print(
                f"seq={seq:03d} {row['conv_id']}#t{row['turn_idx']} "
                f"prompt={row['prompt_tokens']} cached={row['cached_tokens']} "
                f"ttft={ttft_str} sha={sha_str}"
                + (f" ERR={error}" if error else ""),
                flush=True,
            )
        return row

    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futs = [pool.submit(_run_one, t) for t in turns]
        for f in futs:
            f.result()

    wall_s = time.perf_counter() - start_mono
    rows = [results_by_seq[t["seq"]] for t in turns]
    pc_after = eo.prompt_cache_stats(base)

    # Optional post-replay serial exactness probe for sampled turns when concurrency > 1:
    # Separates cache corruption from FP8 concurrent-batch near-tie flips (docs/FP8-KV-QUALITY-EVAL.md).
    serial_probes = {}
    if serial_reverify and sample_seqs:
        turns_by_seq = {t["seq"]: t for t in turns}
        for seq in sorted(sample_seqs):
            t = turns_by_seq[seq]
            prompt = synth.prompt_for_turn(t)
            max_toks = reply_tokens if reply_tokens > 0 else max(1, int(t["reply_tokens"]))
            enable_thinking = bool(t["thinking"]) if thinking_mode == "trace" else False
            try:
                sr = stream_turn(base, model, prompt, max_toks, enable_thinking=enable_thinking)
                sr["error"] = None
            except Exception as exc:  # noqa: BLE001
                sr = {"complete": False, "token_sha256": None, "error": f"{type(exc).__name__}: {exc}"}
            serial_probes[str(seq)] = sr

    cold_checks = None
    exact_vs_cold_all = None
    if cold_url:
        cold_base = cold_url.rstrip("/")
        turns_by_seq = {t["seq"]: t for t in turns}
        cold_checks = []
        for seq in sorted(sample_seqs):
            t = turns_by_seq[seq]
            prompt = synth.prompt_for_turn(t)
            max_toks = reply_tokens if reply_tokens > 0 else max(1, int(t["reply_tokens"]))
            enable_thinking = bool(t["thinking"]) if thinking_mode == "trace" else False
            cr = stream_turn(cold_base, model, prompt, max_toks, enable_thinking=enable_thinking)
            arm_row = results_by_seq[seq]
            direct_eq = (cr["token_sha256"] is not None and cr["token_sha256"] == arm_row["token_sha256"])
            serial_row = serial_probes.get(str(seq))
            serial_eq = (
                serial_row is not None
                and cr["token_sha256"] is not None
                and cr["token_sha256"] == serial_row.get("token_sha256")
            )
            cold_checks.append({
                "seq": seq,
                "conv_id": t["conv_id"],
                "turn_idx": t["turn_idx"],
                "arm_sha": arm_row["token_sha256"],
                "serial_sha": serial_row.get("token_sha256") if serial_row else None,
                "cold_sha": cr["token_sha256"],
                "cold_cached_tokens": cr["cached_tokens"],
                "exact_direct": direct_eq,
                "exact_serial": serial_eq if serial_row is not None else None,
                "exact_ok": direct_eq or (concurrency > 1 and serial_eq),
            })
        exact_vs_cold_all = all(c["exact_ok"] for c in cold_checks)

    ev_pol_before = pc_before.get("evictions_by_policy") or {}
    ev_pol_after = pc_after.get("evictions_by_policy") or {}
    ev_pol_delta = _policy_delta(ev_pol_after, ev_pol_before)
    ev_start = eo.evictions(pc_before)
    ev_end = eo.evictions(pc_after)
    cr_start = eo.credited(pc_before)
    cr_end = eo.credited(pc_after)

    metrics = summarize_rows(rows)
    complete_all = all(r["complete"] and r["error"] is None for r in rows)
    result = {
        "schema_version": SCHEMA_VERSION,
        "base": base,
        "model": model,
        "trace_sha256": trace_sha,
        "trace_meta": trace_doc.get("meta"),
        "config": {
            "concurrency": concurrency,
            "time_scale": time_scale,
            "reply_tokens": reply_tokens,
            "thinking_mode": thinking_mode,
            "seed": seed,
            "exact_sample": sorted(sample_seqs),
            "serial_reverify": serial_reverify,
        },
        "wall_s": round(wall_s, 3),
        "pool_budget_bytes": budget_bytes,
        "pool_budget_gib": round(budget_gib, 3),
        "stats_delta": {
            "evictions_start": ev_start,
            "evictions_end": ev_end,
            "evictions_delta": ev_end - ev_start,
            "evictions_by_policy_start": ev_pol_before,
            "evictions_by_policy_end": ev_pol_after,
            "evictions_by_policy_delta": ev_pol_delta,
            "credited_victims_start": cr_start,
            "credited_victims_end": cr_end,
            "credited_victims_delta": cr_end - cr_start,
            "credited_victims_boot_total": cr_end,
            "hits_delta": int(pc_after.get("hits", 0)) - int(pc_before.get("hits", 0)),
            "misses_delta": int(pc_after.get("misses", 0)) - int(pc_before.get("misses", 0)),
            "refused_delta": int(pc_after.get("refused", 0)) - int(pc_before.get("refused", 0)),
            "failed_delta": int(pc_after.get("failed", 0)) - int(pc_before.get("failed", 0)),
        },
        "metrics": metrics,
        "complete_all": complete_all,
        "serial_exact_probes": serial_probes,
        "cold_checks": cold_checks,
        "exact_vs_cold_all": exact_vs_cold_all,
        "rows": rows,
    }

    rt = metrics["resumed_turns"]
    print(
        f"SUMMARY wall={result['wall_s']}s pool={budget_gib:.2f}GiB "
        f"resumed_p50={rt['ttft_p50_s']} resumed_p95={rt['ttft_p95_s']} "
        f"hit_rate={rt['resumed_hit_rate']} cached_ratio={rt['cached_token_ratio']} "
        f"evict_delta={result['stats_delta']['evictions_delta']} "
        f"by_policy_delta={ev_pol_delta} credited_boot_total={cr_end} "
        f"complete_all={complete_all} exact_vs_cold={exact_vs_cold_all}",
        flush=True,
    )
    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2)
            f.write("\n")

    ok = complete_all and (exact_vs_cold_all is None or exact_vs_cold_all)
    return (0 if ok else 1), result


def run_cold_ref(base: str, model: str, trace_doc: dict, trace_sha: str, *,
                 reply_tokens: int = 16, thinking_mode: str = "off", seed: int = 905,
                 exact_sample: int = 8, output: str = None) -> tuple:
    """Run the deterministic exactness sample on a cache-off cold boot (--prompt-cache-gib 0)."""
    base = base.rstrip("/")
    turns = trace_doc["turns"]
    turns_by_seq = {t["seq"]: t for t in turns}
    sample_seqs = select_exact_sample(turns, exact_sample)
    synth = PromptSynthesizer(seed)
    items = []
    for seq in sample_seqs:
        t = turns_by_seq[seq]
        prompt = synth.prompt_for_turn(t)
        max_toks = reply_tokens if reply_tokens > 0 else max(1, int(t["reply_tokens"]))
        enable_thinking = bool(t["thinking"]) if thinking_mode == "trace" else False
        r = stream_turn(base, model, prompt, max_toks, enable_thinking=enable_thinking)
        if r["cached_tokens"] not in (0, None):
            raise SystemExit(
                f"cold-ref seq={seq} reported cached_tokens={r['cached_tokens']} "
                "(expected 0 on a --prompt-cache-gib 0 cold boot)"
            )
        item = {
            "seq": seq,
            "conv_id": t["conv_id"],
            "turn_idx": t["turn_idx"],
            "max_tokens_sent": max_toks,
            "thinking_sent": enable_thinking,
            **r,
        }
        items.append(item)
        print(
            f"COLD seq={seq:03d} {t['conv_id']}#t{t['turn_idx']} "
            f"prompt={r['prompt_tokens']} cached={r['cached_tokens']} "
            f"sha={str(r['token_sha256'])[:12]} complete={r['complete']}",
            flush=True,
        )
    doc = {
        "schema_version": SCHEMA_VERSION,
        "base": base,
        "model": model,
        "trace_sha256": trace_sha,
        "seed": seed,
        "reply_tokens": reply_tokens,
        "thinking_mode": thinking_mode,
        "items": items,
        "complete_all": all(i["complete"] and i["token_sha256"] for i in items),
    }
    if output:
        with open(output, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
    return (0 if doc["complete_all"] else 1), doc


def _noise_floor(vals: list) -> float:
    """Within-arm A-vs-A spread across ABBA repeats (OTS-407 noise-band rule)."""
    if len(vals) < 2:
        return 0.0
    return float(max(vals) - min(vals))


def _load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_abba(arm_a_docs: list, arm_b_docs: list, cold_doc: dict = None,
                  allow_no_cold: bool = False) -> tuple:
    """Evaluate ABBA replay results against the pre-registered OTS-905 pass rule.

    Returns (exit_code, verdict_dict) where exit_code is:
      0  = PASS
      10 = FAIL (regression, exactness mismatch, or hit-rate loss)
      2  = INVALID (incomplete runs, trace mismatch, pool mismatch, missing cold-ref, or engagement failure)
    """
    invalid_reasons = []
    fail_reasons = []

    if len(arm_a_docs) < 2 or len(arm_b_docs) < 2:
        invalid_reasons.append(f"ABBA requires >=2 boots per arm (got A={len(arm_a_docs)}, B={len(arm_b_docs)})")

    all_docs = [("A", i, d) for i, d in enumerate(arm_a_docs)] + [("B", i, d) for i, d in enumerate(arm_b_docs)]
    trace_shas = {d.get("trace_sha256") for _, _, d in all_docs}
    if len(trace_shas) != 1:
        invalid_reasons.append(f"arms ran different traces: {sorted(str(s) for s in trace_shas)}")

    # Pool-size consistency guard across boots (prevents mixing a 4 GiB test boot with production pool boots).
    budgets = [int(d.get("pool_budget_bytes") or 0) for _, _, d in all_docs]
    if budgets and min(budgets) > 0:
        if (max(budgets) - min(budgets)) / max(budgets) > POOL_BUDGET_DRIFT_TOLERANCE:
            invalid_reasons.append(
                f"pool_budget_bytes drifted >{int(POOL_BUDGET_DRIFT_TOLERANCE * 100)}% across boots: "
                f"min={min(budgets)} max={max(budgets)}"
            )

    # 1. Completeness & engagement checks (every boot).
    for arm, idx, d in all_docs:
        label = f"{arm}{idx + 1}"
        if not d.get("complete_all"):
            invalid_reasons.append(f"{label}: incomplete or errored turns")
        sd = d.get("stats_delta") or {}
        pol = sd.get("evictions_by_policy_delta") or {}
        ev_main = int(pol.get("main", 0))
        ev_dec = int(pol.get("decayed_resume", 0))
        cr_tot = int(sd.get("credited_victims_boot_total", 0))
        if arm == "A":
            if ev_main <= 0:
                invalid_reasons.append(f"{label}: zero main evictions (pool not oversubscribed)")
            if ev_dec != 0:
                invalid_reasons.append(f"{label}: unexpected decayed_resume evictions ({ev_dec}) on A arm")
            if cr_tot != 0:
                invalid_reasons.append(f"{label}: unexpected credited_victims ({cr_tot}) on A arm")
        else:
            if ev_dec <= 0:
                invalid_reasons.append(f"{label}: zero decayed_resume evictions (arm did not engage)")
            if ev_main != 0:
                invalid_reasons.append(f"{label}: unexpected main evictions ({ev_main}) on B arm")
            if cr_tot <= 0:
                invalid_reasons.append(f"{label}: credited_victims_boot_total=0 on B arm (credit never discriminated)")

    # 2. Exactness check against cold-ref (required unless explicitly waived).
    exact_summary = None
    if cold_doc is None:
        if not allow_no_cold:
            invalid_reasons.append("cold-ref missing: exactness check cannot be skipped (pass --cold)")
    else:
        if not cold_doc.get("complete_all"):
            invalid_reasons.append("cold-ref is incomplete")
        cold_by_seq = {int(i["seq"]): i["token_sha256"] for i in cold_doc.get("items") or []}
        if not cold_by_seq:
            invalid_reasons.append("cold-ref contains zero sampled items")
        exact_summary = {}
        for arm, idx, d in all_docs:
            label = f"{arm}{idx + 1}"
            rows_by_seq = {int(r["seq"]): r for r in d.get("rows") or []}
            serial_probes = d.get("serial_exact_probes") or {}
            conc = int((d.get("config") or {}).get("concurrency") or 1)
            mismatches = []
            for seq, cold_sha in sorted(cold_by_seq.items()):
                r = rows_by_seq.get(seq)
                arm_sha = r.get("token_sha256") if r else None
                direct_ok = (cold_sha is not None and arm_sha == cold_sha)
                ser = serial_probes.get(str(seq))
                ser_ok = (ser is not None and cold_sha is not None and ser.get("token_sha256") == cold_sha)
                if not (direct_ok or (conc > 1 and ser_ok)):
                    mismatches.append({"seq": seq, "cold_sha": cold_sha, "arm_sha": arm_sha,
                                       "serial_sha": ser.get("token_sha256") if ser else None})
            exact_summary[label] = {"checked": len(cold_by_seq), "mismatches": mismatches}
            if mismatches:
                fail_reasons.append(f"{label}: {len(mismatches)}/{len(cold_by_seq)} exactness mismatches vs cold")

    # 3. Performance & hit-rate checks (ABBA means + A-vs-A noise floor).
    def _extract(docs, key):
        return [float(d["metrics"]["resumed_turns"][key]) for d in docs
                if d["metrics"]["resumed_turns"].get(key) is not None]

    a_p50 = _extract(arm_a_docs, "ttft_p50_s")
    b_p50 = _extract(arm_b_docs, "ttft_p50_s")
    a_p95 = _extract(arm_a_docs, "ttft_p95_s")
    b_p95 = _extract(arm_b_docs, "ttft_p95_s")
    a_hr = _extract(arm_a_docs, "resumed_hit_rate")
    b_hr = _extract(arm_b_docs, "resumed_hit_rate")
    a_cr = _extract(arm_a_docs, "cached_token_ratio")
    b_cr = _extract(arm_b_docs, "cached_token_ratio")

    comparisons = {}
    if a_p50 and b_p50:
        floor_p50 = _noise_floor(a_p50)
        ma, mb = statistics.mean(a_p50), statistics.mean(b_p50)
        comparisons["resumed_ttft_p50_s"] = {"a_mean": ma, "b_mean": mb, "delta_b_minus_a": mb - ma, "a_floor": floor_p50}
        if mb > ma + floor_p50:
            fail_reasons.append(f"resumed_ttft_p50_s regressed: B={mb:.3f}s > A={ma:.3f}s + floor {floor_p50:.3f}s")
    if a_p95 and b_p95:
        floor_p95 = _noise_floor(a_p95)
        ma, mb = statistics.mean(a_p95), statistics.mean(b_p95)
        comparisons["resumed_ttft_p95_s"] = {"a_mean": ma, "b_mean": mb, "delta_b_minus_a": mb - ma, "a_floor": floor_p95}
        if mb > ma + floor_p95:
            fail_reasons.append(f"resumed_ttft_p95_s regressed: B={mb:.3f}s > A={ma:.3f}s + floor {floor_p95:.3f}s")
    if a_hr and b_hr:
        floor_hr = _noise_floor(a_hr)
        ma, mb = statistics.mean(a_hr), statistics.mean(b_hr)
        comparisons["resumed_hit_rate"] = {"a_mean": ma, "b_mean": mb, "delta_b_minus_a": mb - ma, "a_floor": floor_hr}
        if mb < ma - floor_hr:
            fail_reasons.append(f"resumed_hit_rate dropped: B={mb:.4f} < A={ma:.4f} - floor {floor_hr:.4f}")
    if a_cr and b_cr:
        floor_cr = _noise_floor(a_cr)
        ma, mb = statistics.mean(a_cr), statistics.mean(b_cr)
        comparisons["resumed_cached_token_ratio"] = {"a_mean": ma, "b_mean": mb, "delta_b_minus_a": mb - ma, "a_floor": floor_cr}
        if mb < ma - floor_cr:
            fail_reasons.append(f"resumed_cached_token_ratio dropped: B={mb:.4f} < A={ma:.4f} - floor {floor_cr:.4f}")

    # 4. Per-stratum cell non-regression check (no cell slower beyond its own A-vs-A floor).
    cell_checks = {}
    for name, _, _ in PROMPT_STRATA:
        sa = [float(d["metrics"]["resumed_by_stratum"][name]["ttft_p50_s"])
              for d in arm_a_docs
              if name in (d["metrics"].get("resumed_by_stratum") or {})
              and d["metrics"]["resumed_by_stratum"][name].get("ttft_p50_s") is not None]
        sb = [float(d["metrics"]["resumed_by_stratum"][name]["ttft_p50_s"])
              for d in arm_b_docs
              if name in (d["metrics"].get("resumed_by_stratum") or {})
              and d["metrics"]["resumed_by_stratum"][name].get("ttft_p50_s") is not None]
        if sa and sb:
            fl = _noise_floor(sa)
            ma, mb = statistics.mean(sa), statistics.mean(sb)
            cell_checks[name] = {"a_mean": ma, "b_mean": mb, "delta_b_minus_a": mb - ma, "a_floor": fl}
            if mb > ma + fl:
                fail_reasons.append(f"cell {name} p50 regressed: B={mb:.3f}s > A={ma:.3f}s + floor {fl:.3f}s")

    if invalid_reasons:
        verdict, rc = "INVALID", 2
    elif fail_reasons:
        verdict, rc = "FAIL", 10
    else:
        verdict, rc = "PASS", 0

    report = {
        "verdict": verdict,
        "invalid_reasons": invalid_reasons,
        "fail_reasons": fail_reasons,
        "comparisons": comparisons,
        "cell_checks": cell_checks,
        "exact_summary": exact_summary,
    }
    return rc, report


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract", help="extract a shape-faithful zero-content trace from rank0-*.log")
    pe.add_argument("log", help="path to spark6 rank0-*.log")
    pe.add_argument("--start", required=True, help="window start ISO timestamp (e.g. 2026-12-04T18:00:00)")
    pe.add_argument("--end", required=True, help="window end ISO timestamp (e.g. 2026-12-04T18:30:00)")
    pe.add_argument("--source-label", default="spark6:rank0", help="provenance label recorded in trace meta")
    pe.add_argument("--keep-probes", action="store_true", help="include tiny health/canary probe lines")
    pe.add_argument("--output", required=True, help="output trace JSON path")

    pr = sub.add_parser("run", help="replay a trace JSON against a live TensorFold serve")
    pr.add_argument("base", help="serve base URL, e.g. http://127.0.0.1:8080")
    pr.add_argument("model", help="model name from /v1/models")
    pr.add_argument("trace", help="path to trace JSON")
    pr.add_argument("--concurrency", type=int, default=8, help="max in-flight requests (production --parallel 8)")
    pr.add_argument("--time-scale", type=float, default=0.0,
                    help="inter-arrival multiplier (0.0 = arrival-ordered as fast as concurrency allows; 1.0 = real time)")
    pr.add_argument("--reply-tokens", type=int, default=16,
                    help="fixed max_tokens per turn (16 matches evict_oversubscribe.py; 0 = use trace reply_tokens)")
    pr.add_argument("--thinking", choices=("off", "trace"), default="off",
                    help="off = deterministic greedy exactness; trace = mirror original thinking flag")
    pr.add_argument("--seed", type=int, default=905, help="deterministic prompt seed")
    pr.add_argument("--min-pool-gib", type=float, default=0.0,
                    help="refuse to run if live /stats prompt_cache.budget_bytes is smaller than this GiB floor")
    pr.add_argument("--exact-sample", type=int, default=8, help="number of resumed turns in the exactness sample")
    pr.add_argument("--cold-url", help="optional live cold-boot URL for immediate exactness checking")
    pr.add_argument("--no-serial-reverify", action="store_true",
                    help="skip post-replay serial re-query of sampled turns")
    pr.add_argument("--output", help="write full result JSON to this path")

    pc = sub.add_parser("cold-ref", help="run the exactness sample on a cache-off cold boot (--prompt-cache-gib 0)")
    pc.add_argument("base", help="cold serve base URL")
    pc.add_argument("model", help="model name")
    pc.add_argument("trace", help="path to trace JSON")
    pc.add_argument("--reply-tokens", type=int, default=16)
    pc.add_argument("--thinking", choices=("off", "trace"), default="off")
    pc.add_argument("--seed", type=int, default=905)
    pc.add_argument("--exact-sample", type=int, default=8)
    pc.add_argument("--output", required=True)

    pcomp = sub.add_parser("compare", help="evaluate ABBA arm outputs + cold-ref against the pass rule")
    pcomp.add_argument("--arm-a", nargs="+", required=True, help="result JSON files for arm A (main)")
    pcomp.add_argument("--arm-b", nargs="+", required=True, help="result JSON files for arm B (decayed_resume)")
    pcomp.add_argument("--cold", help="cold-ref JSON file")
    pcomp.add_argument("--allow-no-cold", action="store_true",
                       help="explicitly waive cold-ref exactness check (diagnostic only; never for a promotion verdict)")
    pcomp.add_argument("--output", help="optional verdict report JSON path")

    args = p.parse_args(argv)
    if args.cmd == "extract":
        with open(args.log, encoding="utf-8", errors="replace") as f:
            doc = extract_trace_from_rank0_lines(
                f, args.start, args.end, args.source_label, skip_probes=not args.keep_probes
            )
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        m = doc["meta"]
        print(
            f"EXTRACTED {args.output}: reqs={m['requests']} convs={m['conversations']} "
            f"(multi={m['multi_turn_conversations']}) resumed={m['resumed_turns']} "
            f"ev_links={m['evicted_resume_links']} p50={m['prompt_tokens_p50']} "
            f"p95={m['prompt_tokens_p95']} prod_evict_delta={m['prod_evictions_delta']}",
            flush=True,
        )
        return 0

    if args.cmd == "run":
        doc, sha = load_trace(args.trace)
        rc, _ = run_replay(
            args.base, args.model, doc, sha,
            concurrency=args.concurrency,
            time_scale=args.time_scale,
            reply_tokens=args.reply_tokens,
            thinking_mode=args.thinking,
            seed=args.seed,
            min_pool_gib=args.min_pool_gib,
            exact_sample=args.exact_sample,
            cold_url=args.cold_url,
            serial_reverify=not args.no_serial_reverify,
            output=args.output,
        )
        return rc

    if args.cmd == "cold-ref":
        doc, sha = load_trace(args.trace)
        rc, _ = run_cold_ref(
            args.base, args.model, doc, sha,
            reply_tokens=args.reply_tokens,
            thinking_mode=args.thinking,
            seed=args.seed,
            exact_sample=args.exact_sample,
            output=args.output,
        )
        return rc

    if args.cmd == "compare":
        a_docs = [_load_json(path) for path in args.arm_a]
        b_docs = [_load_json(path) for path in args.arm_b]
        cold_doc = _load_json(args.cold) if args.cold else None
        rc, report = evaluate_abba(a_docs, b_docs, cold_doc=cold_doc, allow_no_cold=args.allow_no_cold)
        print(json.dumps(report, indent=2), flush=True)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
        return rc

    return 2


if __name__ == "__main__":
    sys.exit(main())

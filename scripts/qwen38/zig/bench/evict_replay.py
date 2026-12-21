#!/usr/bin/env python3
"""evict_replay.py - shape-faithful real-traffic replay harness for TF_CACHE_EVICT (OTS-905).

Drives a shape-faithful multi-conversation trace extracted from real qwen3.8-local serve metadata
(spark6 rank0 logs + optional LiteLLM SpendLogs timing) against a TensorFold serve at its production
pool size, without copying any prompt contents or secrets off the serving host.

Subcommands:
  extract    Parse spark6 rank0-*.log metadata (timestamps, prompt/cached/completion token counts)
             into a frozen, deterministic, shape-faithful JSON trace (zero prompt text, zero secrets).
  rebuild    Rebuild tree links (resume_parent_seq, branch_id, prev_prompt_tokens) on an existing
             zero-content trace JSON without touching spark6.
  check-env  Preflight-diff a container env.txt against prod.env for every TENSORFOLD_PROMPT_CACHE_*,
             TENSORFOLD_WARM_TURNS, TENSORFOLD_MEMORY_RESERVE_GIB, and TF_FLASHNEXT_* knob so arms
             cannot silently drift from production's prompt-cache configuration.
  run        Replay a trace JSON against a live serve at its configured pool size and record per-turn
             TTFT, cached_tokens, /stats eviction counters by policy, credited_victims, and optional
             cold-run exactness checks.
  cold-ref   Run only the deterministic exactness sample of a trace against a cache-off cold boot
             (--prompt-cache-gib 0) so single-GPU boxes (spark6) can verify exactness across ABBA boots.
  compare    Evaluate ABBA arm outputs + cold-ref JSON against the pre-registered OTS-905 pass rule.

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
import urllib.request

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

import evict_oversubscribe as eo  # noqa: E402

SCHEMA_VERSION = 2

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
#   in no-timing fallback mode (only unique 1-candidate matches are linked without timing;
#   ambiguous >1-candidate cold misses stay roots).
MAX_EVICT_LINK_GAP_S = 600.0
# - CT105 SpendLogs to spark6 rank0 numeric join tolerance on endTime vs rank0 done timestamp:
#   observed ct_end - rank0_done across all 130 rows in 2026-12-04T18:00Z..18:30Z is 0.001..0.705 s
#   (p50 0.035 s, p95 0.467 s); 2.0 s (~3x max) joins 130/130 unambiguously.
CT105_JOIN_END_TOLERANCE_S = 2.0
# - Timing-based evicted-resume window (child startTime - parent endTime):
#   observed across all 83 verified cache-hit links in 2026-12-04T18:00Z..18:30Z:
#   min 0.016 s, p50 0.067 s, p90 1.310 s, p95 5.283 s; 6.0 s covers p95 while excluding >10 s
#   coincidental completions from unrelated sessions.
MAX_TIMING_EVICT_GAP_S = 6.0
# - Clock-skew tolerance for checking parent_end <= child_start on exact cache-hit links (0.5 s).
CACHE_HIT_START_AFTER_END_TOLERANCE_S = 0.5
# - Token-per-line factor calibrated directly against Qwen3.8's tokenizer in evict_oversubscribe.py:77
#   (int(tokens / 21.8) produces ~8,600..9,000 tokens for --tokens 9000).
TOKENS_PER_SYNTH_LINE = 21.8
# - Resumed-turn hit threshold: a turn with cached_tokens >= 50% of its parent turn's prompt_tokens
#   recovered the parent's kept state rather than only a 2-token template entry.
RESUMED_HIT_FRACTION = 0.50
# - Cross-boot prompt-cache pool budget tolerance: live spark6 MemAvailable drift across boots inside
#   one window stays within 5% (spark6 rank0-20261204..06.log), while a 4 GiB test pool vs 6.1-6.5 GiB
#   production-matched pool differs by >34%.
POOL_BUDGET_DRIFT_TOLERANCE = 0.05

# Config keys that MUST match identically across all ABBA boots in compare() (OTS-905 D3).
CONSISTENT_CONFIG_KEYS = (
    "concurrency",
    "seed",
    "reply_tokens",
    "time_scale",
    "thinking_mode",
    "exact_sample",
)

# Env prefixes audited by check-env against the exports of scripts/qwen38/zig/target/env/prod.env (OTS-905 D2). Since the
# r2 record (OTS-2013) prod.env has no section 1: every `export` row is carried, so all of them are read.
PROD_ENV_AUDIT_PREFIXES = (
    "TENSORFOLD_PROMPT_CACHE_",
    "TF_FLASHNEXT_",
)
PROD_ENV_AUDIT_EXACT = (
    "TENSORFOLD_WARM_TURNS",
    "TENSORFOLD_MEMORY_RESERVE_GIB",
)

# Documented main-composition differences vs the production record's exports. Re-checked against the r2 record
# (OTS-2013): the three required values below equal prod.env's own exports (CUDA_KERNELS, KV_PAGES at prod.env:594,
# MTP_WEIGHTS at prod.env:626), so they now state a floor rather than a difference.
# (sources: docs/ENV-REGISTER.md, scripts/qwen38/zig/target/env/dev.env:80,521).
MAIN_ENV_REQUIRED = {
    "TENSORFOLD_CUDA_KERNELS": "native",
    "TF_FLASHNEXT_KV_PAGES": "4096",
    "TF_FLASHNEXT_MTP_WEIGHTS": "mxfp8",
}
# The r2 record no longer carries TF_FLASHNEXT_MTP_FP8 (it is not an export row of prod.env), so that entry is never
# consulted and is kept only so a container that still carries it is not blamed for it. TF_FLASHNEXT_HC_Q12 is 0 in
# dev.env (dev.env:333) and 1 in checkpoint.env's overlay and in prod.env (prod.env:546); both are accepted.
MAIN_ENV_PROD_EXCEPTIONS = {
    # Vestigial since r2 (OTS-2013): no prod.env row, so check-env never consults it. Kept, not deleted.
    "TF_FLASHNEXT_MTP_FP8": None,  # absent on main (replaced by TF_FLASHNEXT_MTP_WEIGHTS=mxfp8)
    "TF_FLASHNEXT_HC_Q12": ("0", "1"),  # 0 is the dev.env value (dev.env:333), 1 is prod.env:546
}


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


def parse_ct105_timing_tsv(lines) -> list:
    """Parse numeric-only CT105 SpendLogs TSV rows (start_iso, first_tok_iso, end_iso, prompt, cached, out).

    Zero prompt text, zero secrets, zero request IDs.
    """
    rows = []
    for line in lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split("\t")
        if len(parts) < 6:
            raise ValueError(f"expected 6 tab-separated numeric timing columns, got {len(parts)}")
        start_iso, first_iso, end_iso, p_s, c_s, out_s = parts[:6]
        rows.append({
            "start_t": _parse_iso_ts(start_iso),
            "first_t": _parse_iso_ts(first_iso),
            "end_t": _parse_iso_ts(end_iso),
            "prompt_tokens": int(p_s),
            "cached_tokens": int(c_s),
            "reply_tokens": int(out_s),
        })
    return rows


def join_ct105_timing(rank0_rows: list, ct105_rows: list,
                      end_tolerance_s: float = CT105_JOIN_END_TOLERANCE_S) -> dict:
    """Join CT105 startTime/completionStartTime/endTime onto rank0 rows using numeric fields only.

    Matches on exact (prompt_tokens, reply_tokens) and closest abs(ct_end - rank0_done) <= end_tolerance_s,
    consuming each CT105 row at most once (global closest-first). Returns join stats dict.
    """
    candidates = []
    for i, r in enumerate(rank0_rows):
        for j, c in enumerate(ct105_rows):
            if c["prompt_tokens"] == r["prompt_tokens"] and c["reply_tokens"] == r["reply_tokens"]:
                diff = abs(c["end_t"] - r["t"])
                if diff <= end_tolerance_s:
                    candidates.append((diff, i, j))
    candidates.sort()
    used_r = set()
    used_c = set()
    diffs = []
    for diff, i, j in candidates:
        if i in used_r or j in used_c:
            continue
        used_r.add(i)
        used_c.add(j)
        c = ct105_rows[j]
        rank0_rows[i]["start_t"] = c["start_t"]
        rank0_rows[i]["first_t"] = c["first_t"]
        rank0_rows[i]["end_t"] = c["end_t"]
        diffs.append(abs(c["end_t"] - rank0_rows[i]["t"]))
    return {
        "ct105_timing_joined": len(used_r),
        "ct105_timing_total": len(rank0_rows),
        "ct105_join_tolerance_s": end_tolerance_s,
        "ct105_end_diff_max_s": round(max(diffs), 3) if diffs else None,
    }


def build_trace_tree(raw_rows: list) -> tuple:
    """Reconstruct a conversation forest (supporting branching) from chronological raw turn rows.

    Each row must have: t_offset_s, prompt_tokens, prod_cached_tokens, reply_tokens, thinking.
    When start_offset_s and end_offset_s are present (from CT105 numeric timing join), rows are ordered
    by start_offset_s and evicted resumes are disambiguated globally best-first by shortest
    (child.start_offset_s - parent.end_offset_s) within [0.0, MAX_TIMING_EVICT_GAP_S].
    Without timing evidence, only unambiguous 1-candidate evicted resumes are linked; cold misses
    with >1 candidate stay roots (link_method='root_ambiguous_no_timing') rather than guessing.
    """
    n = len(raw_rows)
    if n == 0:
        raise ValueError("cannot build trace tree from zero rows")

    has_timing = all(r.get("start_offset_s") is not None and r.get("end_offset_s") is not None for r in raw_rows)
    if has_timing:
        rows = sorted(raw_rows, key=lambda r: (float(r["start_offset_s"]), float(r["end_offset_s"])))
    else:
        rows = list(raw_rows)

    parent_of = [None] * n
    children_of = [[] for _ in range(n)]
    evicted_link = [False] * n
    link_method = ["root"] * n
    link_candidates = [0] * n
    link_gap_s = [None] * n
    prewindow_hits = 0

    # Step 1: exact prefix-resume parent matching across all prior turns.
    # Score by (suffix_delta, recency/timing_gap) so an exact 5-token template delta beats a looser match.
    for seq, r in enumerate(rows):
        p = int(r["prompt_tokens"])
        c = int(r["prod_cached_tokens"])
        if c > MIN_CONV_HIT_TOKENS:
            cands = []
            for p_seq in range(seq - 1, -1, -1):
                pp = int(rows[p_seq]["prompt_tokens"])
                delta = pp - c
                if 0 <= delta <= RESUME_SUFFIX_TOLERANCE_TOKENS and p >= c:
                    if has_timing:
                        gap = float(r["start_offset_s"]) - float(rows[p_seq]["end_offset_s"])
                        if gap < -CACHE_HIT_START_AFTER_END_TOLERANCE_S:
                            continue
                        score = (delta, abs(gap), seq - p_seq)
                    else:
                        gap = float(r["t_offset_s"]) - float(rows[p_seq]["t_offset_s"])
                        score = (delta, seq - p_seq)
                    cands.append((score, p_seq, gap))
            if cands:
                cands.sort()
                _, p_seq, gap = cands[0]
                parent_of[seq] = p_seq
                children_of[p_seq].append(seq)
                link_method[seq] = "cache_hit"
                link_candidates[seq] = len(cands)
                link_gap_s[seq] = round(max(0.0, gap), 3)
            else:
                prewindow_hits += 1

    # Step 2: evicted-resume linking.
    evicted_resume_links = 0
    ambiguous_unlinked_roots = 0
    if has_timing:
        # Global best-first by shortest (child.start_offset_s - leaf.end_offset_s) in [0.0, MAX_TIMING_EVICT_GAP_S].
        # Eliminates order dependence: a 0.026 s match always beats a slower link to the same leaf.
        while True:
            best_pair = None
            for seq, r in enumerate(rows):
                if parent_of[seq] is not None:
                    continue
                p = int(r["prompt_tokens"])
                c = int(r["prod_cached_tokens"])
                if p < MIN_EVICTED_RESUME_PROMPT or c > MIN_CONV_HIT_TOKENS:
                    continue
                cands = []
                for leaf_seq in range(seq):
                    if children_of[leaf_seq]:
                        continue
                    lp = int(rows[leaf_seq]["prompt_tokens"])
                    if lp < MIN_PARENT_PROMPT_FOR_EVICT_LINK or lp >= p:
                        continue
                    gap = float(r["start_offset_s"]) - float(rows[leaf_seq]["end_offset_s"])
                    if 0.0 <= gap <= MAX_TIMING_EVICT_GAP_S:
                        cands.append((gap, leaf_seq))
                if cands:
                    cands.sort()
                    g0, leaf0 = cands[0]
                    if best_pair is None or (g0, seq) < (best_pair[0], best_pair[2]):
                        best_pair = (g0, leaf0, seq, len(cands))
            if best_pair is None:
                break
            g0, leaf0, seq0, n_cands = best_pair
            parent_of[seq0] = leaf0
            children_of[leaf0].append(seq0)
            evicted_link[seq0] = True
            link_method[seq0] = "timing_evict_resume"
            link_candidates[seq0] = n_cands
            link_gap_s[seq0] = round(g0, 3)
            evicted_resume_links += 1
    else:
        # Without start-time evidence, ONLY link cold misses that have exactly 1 eligible leaf candidate;
        # leave >1-candidate cold misses as roots rather than guessing (D6 rule 3).
        for seq, r in enumerate(rows):
            if parent_of[seq] is not None:
                continue
            p = int(r["prompt_tokens"])
            c = int(r["prod_cached_tokens"])
            if p < MIN_EVICTED_RESUME_PROMPT or c > MIN_CONV_HIT_TOKENS:
                continue
            cands = []
            for leaf_seq in range(seq):
                if children_of[leaf_seq]:
                    continue
                lp = int(rows[leaf_seq]["prompt_tokens"])
                if lp < MIN_PARENT_PROMPT_FOR_EVICT_LINK:
                    continue
                lout = int(rows[leaf_seq]["reply_tokens"])
                growth = p - lp
                gap_s = float(r["t_offset_s"]) - float(rows[leaf_seq]["t_offset_s"])
                if 20 <= growth <= lout + MAX_TOOL_RESULT_GROWTH_TOKENS and 0.0 <= gap_s <= MAX_EVICT_LINK_GAP_S:
                    cands.append((gap_s, leaf_seq))
            if len(cands) == 1:
                gap_s, leaf_seq = cands[0]
                parent_of[seq] = leaf_seq
                children_of[leaf_seq].append(seq)
                evicted_link[seq] = True
                link_method[seq] = "fallback_unique_evict_resume"
                link_candidates[seq] = 1
                link_gap_s[seq] = round(gap_s, 3)
                evicted_resume_links += 1
            elif len(cands) > 1:
                link_method[seq] = "root_ambiguous_no_timing"
                link_candidates[seq] = len(cands)
                ambiguous_unlinked_roots += 1

    # Step 3: assign deterministic conv_id (root order), branch_id (forks get new branches), and depth.
    conv_id_of = [None] * n
    branch_id_of = [None] * n
    depth_of = [0] * n
    branch_counter = {}
    conv_count = 0

    for seq in range(n):
        p_seq = parent_of[seq]
        if p_seq is None:
            cid = f"C{conv_count:02d}"
            conv_count += 1
            conv_id_of[seq] = cid
            branch_id_of[seq] = f"{cid}.b0"
            branch_counter[cid] = 1
            depth_of[seq] = 0
        else:
            cid = conv_id_of[p_seq]
            conv_id_of[seq] = cid
            depth_of[seq] = depth_of[p_seq] + 1
            sibs = children_of[p_seq]
            if sibs[0] == seq:
                branch_id_of[seq] = branch_id_of[p_seq]
            else:
                bnum = branch_counter[cid]
                branch_counter[cid] = bnum + 1
                branch_id_of[seq] = f"{cid}.b{bnum}"

    turns = []
    for seq, r in enumerate(rows):
        p_seq = parent_of[seq]
        t_off = round(float(r["start_offset_s"] if has_timing else r["t_offset_s"]), 3)
        if p_seq is not None:
            prev_p = int(rows[p_seq]["prompt_tokens"])
            if has_timing:
                think_gap_s = round(max(0.0, float(r["start_offset_s"]) - float(rows[p_seq]["end_offset_s"])), 3)
            else:
                think_gap_s = round(max(0.0, t_off - float(rows[p_seq]["t_offset_s"])), 3)
        else:
            prev_p = None
            think_gap_s = 0.0
        turn_obj = {
            "seq": seq,
            "t_offset_s": t_off,
            "think_gap_s": think_gap_s,
            "conv_id": conv_id_of[seq],
            "branch_id": branch_id_of[seq],
            "resume_parent_seq": p_seq,
            "turn_idx": depth_of[seq],
            "link_method": link_method[seq],
            "link_candidates": link_candidates[seq],
            "link_gap_s": link_gap_s[seq],
            "shared_prefix_group": r.get("shared_prefix_group"),
            "shared_prefix_tokens": int(r.get("shared_prefix_tokens") or 0),
            "prompt_tokens": int(r["prompt_tokens"]),
            "prev_prompt_tokens": prev_p,
            "reply_tokens": int(r["reply_tokens"]),
            "thinking": bool(r["thinking"]),
            "prod_cached_tokens": int(r["prod_cached_tokens"]),
            "is_evicted_resume": evicted_link[seq],
        }
        if has_timing:
            turn_obj["start_offset_s"] = round(float(r["start_offset_s"]), 3)
            if r.get("first_token_offset_s") is not None:
                turn_obj["first_token_offset_s"] = round(float(r["first_token_offset_s"]), 3)
            turn_obj["end_offset_s"] = round(float(r["end_offset_s"]), 3)
        turns.append(turn_obj)

    method_counts = {}
    for m in link_method:
        method_counts[m] = method_counts.get(m, 0) + 1
    evicted_detail = [
        {
            "seq": t["seq"],
            "parent_seq": t["resume_parent_seq"],
            "method": t["link_method"],
            "candidates": t["link_candidates"],
            "gap_s": t["link_gap_s"],
        }
        for t in turns if t["is_evicted_resume"]
    ]
    unlinked_big_cold = sum(
        1 for t in turns
        if t["resume_parent_seq"] is None
        and t["prompt_tokens"] >= MIN_EVICTED_RESUME_PROMPT
        and t["prod_cached_tokens"] <= MIN_CONV_HIT_TOKENS
    )
    branch_count = len({t["branch_id"] for t in turns})
    convs_with_children = len({conv_id_of[s] for s in range(n) if parent_of[s] is not None})
    fork_nodes = sum(1 for ch in children_of if len(ch) > 1)
    stats = {
        "conversations": conv_count,
        "branches": branch_count,
        "fork_nodes": fork_nodes,
        "multi_turn_conversations": convs_with_children,
        "resumed_turns": sum(1 for t in turns if t["resume_parent_seq"] is not None),
        "evicted_resume_links": evicted_resume_links,
        "ambiguous_unlinked_roots": ambiguous_unlinked_roots,
        "unlinked_big_cold_roots": unlinked_big_cold,
        "link_methods": method_counts,
        "evicted_resume_links_detail": evicted_detail,
        "prewindow_or_shared_hits": prewindow_hits,
    }
    return turns, stats


def _meta_from_turns(turns: list, tree_stats: dict, base_meta: dict) -> dict:
    prompts = [t["prompt_tokens"] for t in turns]
    replies = [t["reply_tokens"] for t in turns]
    gaps = [t["think_gap_s"] for t in turns if t["resume_parent_seq"] is not None]
    meta = dict(base_meta)
    meta.update({
        "requests": len(turns),
        "conversations": tree_stats["conversations"],
        "branches": tree_stats["branches"],
        "fork_nodes": tree_stats["fork_nodes"],
        "multi_turn_conversations": tree_stats["multi_turn_conversations"],
        "resumed_turns": tree_stats["resumed_turns"],
        "evicted_resume_links": tree_stats["evicted_resume_links"],
        "ambiguous_unlinked_roots": tree_stats["ambiguous_unlinked_roots"],
        "unlinked_big_cold_roots": tree_stats["unlinked_big_cold_roots"],
        "link_methods": tree_stats["link_methods"],
        "evicted_resume_links_detail": tree_stats["evicted_resume_links_detail"],
        "prewindow_or_shared_hits": tree_stats["prewindow_or_shared_hits"],
        "prompt_tokens_p50": int(round(percentile(prompts, 0.50) or 0)),
        "prompt_tokens_p95": int(round(percentile(prompts, 0.95) or 0)),
        "prompt_tokens_max": max(prompts),
        "reply_tokens_sum": sum(replies),
        "reply_tokens_p50": int(round(percentile(replies, 0.50) or 0)),
        "reply_tokens_p95": int(round(percentile(replies, 0.95) or 0)),
        "turn_gap_p50_s": round(percentile(gaps, 0.50) or 0.0, 2),
        "turn_gap_p90_s": round(percentile(gaps, 0.90) or 0.0, 2),
        "contains_prompt_text": False,
        "contains_secrets": False,
    })
    return meta


def extract_trace_from_rank0_lines(lines, start_iso: str, end_iso: str, source_label: str,
                                   skip_probes: bool = True, ct105_rows: list = None) -> dict:
    """Extract a shape-faithful, zero-content trace dict from rank0-*.log lines (+ optional CT105 timing).

    Only numeric/structural metadata is parsed: timestamps (converted to relative offsets),
    prompt_tokens, cached_tokens, completion_tokens, thinking flag, and cache budget/eviction stats.
    No prompt text, chatcmpl IDs, or secrets are kept.
    """
    raw = []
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
                raw.append({
                    "t": _parse_iso_ts(ts),
                    "prompt_tokens": p_tok,
                    "prod_cached_tokens": c_tok,
                    "thinking": th_s == "True",
                    "reply_tokens": out_tok,
                })

    if not raw:
        raise ValueError(f"no matching completed requests in [{start_iso}, {end_iso}]")

    join_stats = {}
    if ct105_rows is not None:
        join_stats = join_ct105_timing(raw, ct105_rows)
        if join_stats["ct105_timing_joined"] == len(raw):
            t0 = min(r["start_t"] for r in raw)
            for r in raw:
                r["start_offset_s"] = round(r["start_t"] - t0, 3)
                r["first_token_offset_s"] = round(r["first_t"] - t0, 3)
                r["end_offset_s"] = round(r["end_t"] - t0, 3)
                r["t_offset_s"] = r["start_offset_s"]
        else:
            t0 = raw[0]["t"]
            for r in raw:
                r["t_offset_s"] = round(r["t"] - t0, 3)
    else:
        t0 = raw[0]["t"]
        for r in raw:
            r["t_offset_s"] = round(r["t"] - t0, 3)

    turns, tree_stats = build_trace_tree(raw)
    base_meta = {
        "source": source_label,
        "window_start": start_iso,
        "window_end": end_iso,
        "prod_budget_mib": sorted(budgets),
        "prod_evictions_delta": (ev_last - ev_first) if (ev_first is not None and ev_last is not None) else None,
        **join_stats,
    }
    return {"schema_version": SCHEMA_VERSION, "meta": _meta_from_turns(turns, tree_stats, base_meta), "turns": turns}


def rebuild_trace_doc(old_doc: dict) -> dict:
    """Rebuild tree links on an existing zero-content trace JSON (host-only, no log re-read needed)."""
    old_turns = sorted(old_doc["turns"], key=lambda t: int(t["seq"]))
    raw = []
    for t in old_turns:
        row = {
            "t_offset_s": float(t["t_offset_s"]),
            "prompt_tokens": int(t["prompt_tokens"]),
            "prod_cached_tokens": int(t["prod_cached_tokens"]),
            "reply_tokens": int(t["reply_tokens"]),
            "thinking": bool(t["thinking"]),
            "shared_prefix_group": t.get("shared_prefix_group"),
            "shared_prefix_tokens": int(t.get("shared_prefix_tokens") or 0),
        }
        if t.get("start_offset_s") is not None and t.get("end_offset_s") is not None:
            row["start_offset_s"] = float(t["start_offset_s"])
            row["end_offset_s"] = float(t["end_offset_s"])
            if t.get("first_token_offset_s") is not None:
                row["first_token_offset_s"] = float(t["first_token_offset_s"])
        raw.append(row)
    turns, tree_stats = build_trace_tree(raw)
    old_meta = old_doc.get("meta") or {}
    base_meta = {
        k: old_meta.get(k) for k in (
            "source", "window_start", "window_end", "prod_budget_mib", "prod_evictions_delta",
            "ct105_timing_joined", "ct105_timing_total", "ct105_join_tolerance_s", "ct105_end_diff_max_s",
        ) if k in old_meta
    }
    return {"schema_version": SCHEMA_VERSION, "meta": _meta_from_turns(turns, tree_stats, base_meta), "turns": turns}


class PromptSynthesizer:
    """Deterministic, tree-aware, prefix-preserving synthetic prompt builder for shape-faithful replays.

    - Root turns (resume_parent_seq is None) start from an optional shared prefix group stream plus a
      unique seeded root stream for their conv_id.
    - Child turns (resume_parent_seq is not None) build directly on their exact parent turn's lines
      plus a delta stream keyed by (branch_id, seq). Two branches forked from the same parent share
      byte-identical text up to the parent and diverge immediately on the very first appended line,
      so an evicted turn on Branch A can never spuriously hit a state from Branch B.
    - Prompts depend ONLY on (seed, trace tree), never on arrival order or concurrency, so cold-ref
      replays byte-identical prompts.
    """

    def __init__(self, seed: int, turns: list = None):
        self.seed = seed
        self._lock = threading.Lock()
        self._streams = {}  # key -> {"rnd": Random, "lines": [str, ...]}
        self._turn_lines = {}  # seq -> [str, ...]
        self._turns_by_seq = {int(t["seq"]): t for t in (turns or [])}

    def _lines_for(self, key: str, header: str, count: int) -> list:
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

    def _target_line_count(self, tokens: int) -> int:
        return max(1, int(round(tokens / TOKENS_PER_SYNTH_LINE)))

    def _build_turn_lines(self, turn: dict, turns_by_seq: dict) -> list:
        seq = int(turn["seq"])
        cached = self._turn_lines.get(seq)
        if cached is not None:
            return cached

        target_lines = self._target_line_count(int(turn["prompt_tokens"]))
        parent_seq = turn.get("resume_parent_seq")
        if parent_seq is not None and int(parent_seq) in turns_by_seq:
            parent_turn = turns_by_seq[int(parent_seq)]
            parent_lines = self._build_turn_lines(parent_turn, turns_by_seq)
            branch_id = turn.get("branch_id") or f"{turn['conv_id']}.b0"
            if target_lines <= len(parent_lines):
                # Shrinking rewind/compaction on a branch: keep prefix up to target_lines - 1 and
                # stamp a branch-unique tail line if forked so sibling branches never collapse.
                parent_branch = parent_turn.get("branch_id") or f"{parent_turn['conv_id']}.b0"
                if branch_id != parent_branch and target_lines >= 2:
                    mark = self._lines_for(f"step:{branch_id}:{seq}", f"Branch {branch_id} s{seq}", 1)
                    out = list(parent_lines[:target_lines - 1]) + mark
                else:
                    out = list(parent_lines[:target_lines])
            else:
                delta = target_lines - len(parent_lines)
                suffix = self._lines_for(
                    f"step:{branch_id}:{seq}",
                    f"Branch {branch_id} s{seq}",
                    delta,
                )
                out = list(parent_lines) + suffix
        else:
            # Root turn (or legacy trace without resume_parent_seq).
            shared_tokens = int(turn.get("shared_prefix_tokens") or 0)
            shared_group = turn.get("shared_prefix_group")
            out = []
            if shared_group and shared_tokens > 0:
                s_lines = self._target_line_count(shared_tokens)
                out.extend(self._lines_for(f"shared:{shared_group}", f"Shared {shared_group}", s_lines))
                rem_lines = max(0, target_lines - s_lines)
            else:
                rem_lines = target_lines
            if rem_lines > 0 or not out:
                conv_id = turn["conv_id"]
                out.extend(self._lines_for(f"conv:{conv_id}", f"Record {conv_id}", max(1, rem_lines)))

        self._turn_lines[seq] = out
        return out

    def prompt_for_turn(self, turn: dict, turns_by_seq: dict = None) -> str:
        lookup = turns_by_seq if turns_by_seq is not None else self._turns_by_seq
        with self._lock:
            lines = self._build_turn_lines(turn, lookup)
        return "\n".join(lines)


def select_exact_sample(turns: list, sample_size: int) -> list:
    """Deterministically select up to sample_size resumed turns stratified across prompt sizes.

    Prefers resumed turns (resume_parent_seq is not None, or turn_idx >= 1), prioritizing
    reconstructed evicted resumes first within each stratum so the exactness check covers the
    turns where eviction policies disagree.
    """
    if sample_size <= 0:
        return []
    resumed = [t for t in turns if (t.get("resume_parent_seq") is not None or t["turn_idx"] >= 1)]
    if not resumed:
        resumed = list(turns)
    by_stratum = {name: [] for name, _, _ in PROMPT_STRATA}
    for t in resumed:
        by_stratum[stratum_for(t["prompt_tokens"])].append(t)
    for name in by_stratum:
        by_stratum[name].sort(key=lambda t: (0 if t.get("is_evicted_resume") else 1, -t["turn_idx"], t["seq"]))

    picked = []
    seen = set()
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


def parse_prod_env_section1(prod_env_path: str) -> dict:
    """Read the carried exports of prod.env: every `export` row (the r2 record has no defaults section; the
    marker below stops the read at the zmerge8 record's section 2 if that older shape is ever passed)."""
    out = {}
    with open(prod_env_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if s.startswith("# --- explicit defaults"):
                break
            if s.startswith("export ") and "=" in s:
                kv = s[len("export "):]
                k, _, v = kv.partition("=")
                out[k.strip()] = v.strip()
    return out


def parse_env_file(env_file_path: str) -> dict:
    out = {}
    with open(env_file_path, encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or "=" not in s:
                continue
            if s.startswith("export "):
                s = s[len("export "):]
            k, _, v = s.partition("=")
            out[k.strip()] = v.strip()
    return out


def check_arm_env_against_prod(container_env: dict, prod_section1: dict, arm: str) -> list:
    """Verify a boot's container env carries production's prompt-cache and flashnext knobs (OTS-905 D2).

    Returns a list of problem strings (empty when clean). Fails on any missing or drifted
    TENSORFOLD_PROMPT_CACHE_*, TENSORFOLD_WARM_TURNS, TENSORFOLD_MEMORY_RESERVE_GIB, or
    TF_FLASHNEXT_* setting other than TF_CACHE_EVICT and the documented main-only differences.
    """
    problems = []

    if container_env.get("TF_CACHE_EVICT") != arm:
        problems.append(
            f"TF_CACHE_EVICT mismatch: expected '{arm}', container has '{container_env.get('TF_CACHE_EVICT')}'"
        )

    for k, want in sorted(MAIN_ENV_REQUIRED.items()):
        got = container_env.get(k)
        if got != want:
            problems.append(f"main-required {k}: expected '{want}', container has '{got}'")

    def _in_scope(name: str) -> bool:
        return name in PROD_ENV_AUDIT_EXACT or name.startswith(PROD_ENV_AUDIT_PREFIXES)

    prod_scoped = {k: v for k, v in prod_section1.items() if _in_scope(k)}
    for k, prod_val in sorted(prod_scoped.items()):
        if k in MAIN_ENV_PROD_EXCEPTIONS:
            allowed = MAIN_ENV_PROD_EXCEPTIONS[k]
            got = container_env.get(k)
            if allowed is None:
                if got is not None:
                    problems.append(f"{k}: expected absent on main (replaced by TF_FLASHNEXT_MTP_WEIGHTS), got '{got}'")
            elif got not in allowed:
                problems.append(f"{k}: expected one of {allowed}, container has '{got}'")
            continue
        got = container_env.get(k)
        if got != prod_val:
            problems.append(f"{k}: prod.env has '{prod_val}', container has '{got}'")

    allowed_extra = set(MAIN_ENV_REQUIRED.keys()) | {"TF_CACHE_EVICT"}
    for k in sorted(container_env.keys()):
        if _in_scope(k) and k not in prod_scoped and k not in allowed_extra:
            problems.append(f"{k}: unexpected extra knob '{container_env[k]}' not in prod.env or main-only list")

    return problems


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
    def _is_resumed(r: dict) -> bool:
        return r.get("resume_parent_seq") is not None or r.get("turn_idx", 0) >= 1

    def _metrics(subset: list) -> dict:
        ttfts = [r["ttft_s"] for r in subset if r.get("ttft_s") is not None]
        ptoks = sum(r["prompt_tokens"] for r in subset if r.get("prompt_tokens"))
        ctoks = sum(r["cached_tokens"] for r in subset if r.get("cached_tokens") is not None)
        resumed_sub = [r for r in subset if _is_resumed(r)]
        resumed_hits = 0
        for r in resumed_sub:
            # Base RESUMED_HIT_FRACTION strictly on the exact resume parent's prompt tokens (D1).
            parent_p = r.get("prev_prompt_tokens")
            if parent_p is None:
                parent_p = r.get("prompt_tokens") or 0
            c = r.get("cached_tokens") or 0
            if parent_p > 0 and c >= parent_p * RESUMED_HIT_FRACTION:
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

    resumed_all = [r for r in rows if _is_resumed(r)]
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
    if doc.get("schema_version") not in (1, SCHEMA_VERSION) or not isinstance(doc.get("turns"), list):
        raise SystemExit(f"invalid trace schema in {path}: expected schema_version in (1, {SCHEMA_VERSION}) and turns list")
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
    if budget_bytes <= 0:
        raise SystemExit(f"live prompt cache budget is {budget_bytes} B (refusing to run on a zero-budget pool)")
    if min_pool_gib > 0.0 and budget_gib < min_pool_gib:
        raise SystemExit(
            f"live prompt cache budget {budget_gib:.2f} GiB is below --min-pool-gib {min_pool_gib:.2f} "
            "(refusing to measure a mis-sized test pool)"
        )

    turns_by_seq = {int(t["seq"]): t for t in turns}
    synth = PromptSynthesizer(seed, turns)
    sample_seqs = set(select_exact_sample(turns, exact_sample))

    # Per-branch dependency events: each turn waits for its exact resume_parent_seq (D1),
    # falling back to prior turn of same conv_id only for legacy v1 traces without resume_parent_seq.
    turn_done = {int(t["seq"]): threading.Event() for t in turns}
    dep_seq_for = {}
    last_seq_by_conv = {}
    for t in turns:
        seq = int(t["seq"])
        if "resume_parent_seq" in t:
            if t["resume_parent_seq"] is not None:
                dep_seq_for[seq] = int(t["resume_parent_seq"])
        else:
            cid = t["conv_id"]
            if cid in last_seq_by_conv:
                dep_seq_for[seq] = last_seq_by_conv[cid]
            last_seq_by_conv[cid] = seq

    start_mono = time.perf_counter()
    results_by_seq = {}
    res_lock = threading.Lock()
    print_lock = threading.Lock()

    def _run_one(turn: dict) -> dict:
        seq = int(turn["seq"])
        dep_seq = dep_seq_for.get(seq)
        if dep_seq is not None and dep_seq in turn_done:
            turn_done[dep_seq].wait()
        if time_scale > 0.0:
            target_t = start_mono + float(turn["t_offset_s"]) * time_scale
            wait_s = target_t - time.perf_counter()
            if wait_s > 0:
                time.sleep(wait_s)
        prompt = synth.prompt_for_turn(turn, turns_by_seq)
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
            "branch_id": turn.get("branch_id"),
            "resume_parent_seq": turn.get("resume_parent_seq"),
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
            b_lbl = row["branch_id"] or row["conv_id"]
            print(
                f"seq={seq:03d} {b_lbl}#t{row['turn_idx']} "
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
    rows = [results_by_seq[int(t["seq"])] for t in turns]
    pc_after = eo.prompt_cache_stats(base)

    # Optional post-replay serial exactness probe for sampled turns when concurrency > 1:
    # Separates cache corruption from FP8 concurrent-batch near-tie flips (docs/FP8-KV-QUALITY-EVAL.md).
    serial_probes = {}
    if serial_reverify and sample_seqs:
        for seq in sorted(sample_seqs):
            t = turns_by_seq[seq]
            prompt = synth.prompt_for_turn(t, turns_by_seq)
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
        cold_checks = []
        for seq in sorted(sample_seqs):
            t = turns_by_seq[seq]
            prompt = synth.prompt_for_turn(t, turns_by_seq)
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
                "branch_id": t.get("branch_id"),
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
    turns_by_seq = {int(t["seq"]): t for t in turns}
    sample_seqs = select_exact_sample(turns, exact_sample)
    synth = PromptSynthesizer(seed, turns)
    items = []
    for seq in sample_seqs:
        t = turns_by_seq[seq]
        prompt = synth.prompt_for_turn(t, turns_by_seq)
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
            "branch_id": t.get("branch_id"),
            "turn_idx": t["turn_idx"],
            "max_tokens_sent": max_toks,
            "thinking_sent": enable_thinking,
            **r,
        }
        items.append(item)
        print(
            f"COLD seq={seq:03d} {t.get('branch_id') or t['conv_id']}#t{t['turn_idx']} "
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
                  allow_no_cold: bool = False, min_pool_gib: float = 0.0) -> tuple:
    """Evaluate ABBA replay results against the pre-registered OTS-905 pass rule.

    Returns (exit_code, verdict_dict) where exit_code is:
      0  = PASS
      10 = FAIL (regression, exactness mismatch, or hit-rate loss)
      2  = INVALID (incomplete runs, trace/config/pool mismatch, zero/undersized pool,
                    missing cold-ref, or engagement failure)
    """
    invalid_reasons = []
    fail_reasons = []
    warnings = []

    if len(arm_a_docs) < 2 or len(arm_b_docs) < 2:
        invalid_reasons.append(f"ABBA requires >=2 boots per arm (got A={len(arm_a_docs)}, B={len(arm_b_docs)})")

    all_docs = [("A", i, d) for i, d in enumerate(arm_a_docs)] + [("B", i, d) for i, d in enumerate(arm_b_docs)]
    trace_shas = {d.get("trace_sha256") for _, _, d in all_docs}
    if len(trace_shas) != 1:
        invalid_reasons.append(f"arms ran different traces: {sorted(str(s) for s in trace_shas)}")

    # Config consistency guard across all ABBA boots (D3: never silently compare mismatched runs).
    for key in CONSISTENT_CONFIG_KEYS:
        vals = [((d.get("config") or {}).get(key)) for _, _, d in all_docs]
        # Convert lists (e.g. exact_sample) to tuples for set comparison.
        norm = {tuple(v) if isinstance(v, list) else v for v in vals}
        if len(norm) != 1:
            invalid_reasons.append(f"config mismatch across boots for '{key}': {vals}")

    # Pool-size guard: never skip on zero/missing budget, enforce min_pool_gib, enforce <=5% drift (D3).
    budgets = []
    min_budget_bytes = int(min_pool_gib * (1 << 30)) if min_pool_gib > 0.0 else 0
    for arm, idx, d in all_docs:
        label = f"{arm}{idx + 1}"
        b = d.get("pool_budget_bytes")
        if b is None or int(b) <= 0:
            invalid_reasons.append(f"{label}: missing or zero pool_budget_bytes ({b})")
        else:
            bi = int(b)
            budgets.append(bi)
            if min_budget_bytes > 0 and bi < min_budget_bytes:
                invalid_reasons.append(
                    f"{label}: pool_budget_bytes {bi / (1 << 30):.3f} GiB < --min-pool-gib {min_pool_gib:.2f}"
                )
    if len(budgets) == len(all_docs) and budgets:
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

    # 2. Exactness check against cold-ref (required unless explicitly waived) + direct C=8 mismatch tracking.
    exact_summary = None
    if cold_doc is None:
        if not allow_no_cold:
            invalid_reasons.append("cold-ref missing: exactness check cannot be skipped (pass --cold)")
    else:
        if not cold_doc.get("complete_all"):
            invalid_reasons.append("cold-ref is incomplete")
        if cold_doc.get("trace_sha256") and len(trace_shas) == 1 and cold_doc.get("trace_sha256") not in trace_shas:
            invalid_reasons.append(f"cold-ref trace_sha256 {cold_doc.get('trace_sha256')} != arm trace")
        cold_by_seq = {int(i["seq"]): i["token_sha256"] for i in cold_doc.get("items") or []}
        if not cold_by_seq:
            invalid_reasons.append("cold-ref contains zero sampled items")
        exact_summary = {}
        direct_counts = {"A": 0, "B": 0}
        for arm, idx, d in all_docs:
            label = f"{arm}{idx + 1}"
            rows_by_seq = {int(r["seq"]): r for r in d.get("rows") or []}
            serial_probes = d.get("serial_exact_probes") or {}
            conc = int((d.get("config") or {}).get("concurrency") or 1)
            direct_mismatches = []
            mismatches = []
            for seq, cold_sha in sorted(cold_by_seq.items()):
                r = rows_by_seq.get(seq)
                arm_sha = r.get("token_sha256") if r else None
                direct_ok = (cold_sha is not None and arm_sha == cold_sha)
                ser = serial_probes.get(str(seq))
                ser_ok = (ser is not None and cold_sha is not None and ser.get("token_sha256") == cold_sha)
                if not direct_ok:
                    direct_mismatches.append({"seq": seq, "cold_sha": cold_sha, "arm_sha": arm_sha,
                                              "serial_sha": ser.get("token_sha256") if ser else None,
                                              "serial_matched": ser_ok})
                if not (direct_ok or (conc > 1 and ser_ok)):
                    mismatches.append({"seq": seq, "cold_sha": cold_sha, "arm_sha": arm_sha,
                                       "serial_sha": ser.get("token_sha256") if ser else None})
            direct_counts[arm] += len(direct_mismatches)
            exact_summary[label] = {
                "checked": len(cold_by_seq),
                "direct_mismatch_count": len(direct_mismatches),
                "direct_mismatches": direct_mismatches,
                "mismatches": mismatches,
            }
            if mismatches:
                fail_reasons.append(f"{label}: {len(mismatches)}/{len(cold_by_seq)} exactness mismatches vs cold")
        if direct_counts["B"] > direct_counts["A"]:
            warnings.append(
                f"direct C=8 exactness mismatches higher on B than A (B={direct_counts['B']}, "
                f"A={direct_counts['A']}): inspect before relying on serial fallback"
            )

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
        "warnings": warnings,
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
    pe.add_argument("--ct105-timing", help="optional numeric-only CT105 SpendLogs TSV for start-time disambiguation")
    pe.add_argument("--keep-probes", action="store_true", help="include tiny health/canary probe lines")
    pe.add_argument("--output", required=True, help="output trace JSON path")

    prb = sub.add_parser("rebuild", help="rebuild tree links on an existing zero-content trace JSON (host-only)")
    prb.add_argument("trace", help="input trace JSON path")
    prb.add_argument("--output", required=True, help="output trace JSON path")

    pce = sub.add_parser("check-env", help="preflight-diff container env.txt against prod.env cache/flashnext knobs")
    pce.add_argument("--env-file", required=True, help="boot container env.txt from docker inspect")
    pce.add_argument("--prod-env", required=True, help="path to scripts/qwen38/zig/target/env/prod.env")
    pce.add_argument("--arm", choices=("main", "decayed_resume"), required=True, help="expected TF_CACHE_EVICT value")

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
    pcomp.add_argument("--min-pool-gib", type=float, default=0.0,
                       help="minimum prompt-cache pool budget in GiB required on every boot (cited in leg spec)")
    pcomp.add_argument("--allow-no-cold", action="store_true",
                       help="explicitly waive cold-ref exactness check (diagnostic only; never for a promotion verdict)")
    pcomp.add_argument("--output", help="optional verdict report JSON path")

    args = p.parse_args(argv)
    if args.cmd == "extract":
        ct105_rows = None
        if args.ct105_timing:
            with open(args.ct105_timing, encoding="utf-8") as cf:
                ct105_rows = parse_ct105_timing_tsv(cf)
        with open(args.log, encoding="utf-8", errors="replace") as f:
            doc = extract_trace_from_rank0_lines(
                f, args.start, args.end, args.source_label,
                skip_probes=not args.keep_probes, ct105_rows=ct105_rows,
            )
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=2)
            f.write("\n")
        m = doc["meta"]
        print(
            f"EXTRACTED {args.output}: reqs={m['requests']} convs={m['conversations']} "
            f"branches={m['branches']} forks={m['fork_nodes']} resumed={m['resumed_turns']} "
            f"ev_links={m['evicted_resume_links']} p50={m['prompt_tokens_p50']} "
            f"p95={m['prompt_tokens_p95']} prod_evict_delta={m['prod_evictions_delta']}",
            flush=True,
        )
        return 0

    if args.cmd == "rebuild":
        old_doc, _ = load_trace(args.trace)
        new_doc = rebuild_trace_doc(old_doc)
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(new_doc, f, indent=2)
            f.write("\n")
        m = new_doc["meta"]
        print(
            f"REBUILT {args.output}: reqs={m['requests']} convs={m['conversations']} "
            f"branches={m['branches']} forks={m['fork_nodes']} resumed={m['resumed_turns']} "
            f"ev_links={m['evicted_resume_links']}",
            flush=True,
        )
        return 0

    if args.cmd == "check-env":
        c_env = parse_env_file(args.env_file)
        p_env = parse_prod_env_section1(args.prod_env)
        problems = check_arm_env_against_prod(c_env, p_env, args.arm)
        if problems:
            print(f"check-env FAIL ({len(problems)} problem(s)):", flush=True)
            for item in problems:
                print(f"  - {item}", flush=True)
            return 1
        print(f"check-env PASS: arm={args.arm}, prod cache/flashnext knobs aligned", flush=True)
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
        rc, report = evaluate_abba(
            a_docs, b_docs, cold_doc=cold_doc,
            allow_no_cold=args.allow_no_cold,
            min_pool_gib=args.min_pool_gib,
        )
        print(json.dumps(report, indent=2), flush=True)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
                f.write("\n")
        return rc

    return 2


if __name__ == "__main__":
    sys.exit(main())

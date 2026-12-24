"""sumrf.py OUT - the TF_FLASHNEXT_READOUT_FUSED receipt's tables from bench/receiptrf: cold prompts, decode, memory,
the noise rule, and token hashes compared across arms (long prompts, chunk arms, the speed arms' own replies)."""
import json
import os
import re
import sys
from statistics import mean

OUT = sys.argv[1]
ARMS = [a for a in ("M1", "U1", "F1", "M2", "F2", "U2", "M3", "U3", "F3", "M4", "F4", "U4") if os.path.isdir(os.path.join(OUT, a))]


def walk(x, key):
    if isinstance(x, dict):
        if key in x:
            yield x
        for v in x.values():
            yield from walk(v, key)
    elif isinstance(x, list):
        for v in x:
            yield from walk(v, key)


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def ttft(arm):
    out = {}
    try:
        text = open(os.path.join(OUT, arm, "ttft.out"), encoding="utf-8", errors="replace").read()
    except OSError:
        return out
    for m in re.finditer(r"^summary cold(\d+k)-off idle.*?ttft med ([0-9.]+)", text, re.M):
        out[m.group(1)] = float(m.group(2))
    return out


def cache_ttft(arm):
    d = load(os.path.join(OUT, arm, "cache.json"))
    for rec in walk(d, "ttft_s"):
        return rec.get("ttft_s"), rec.get("cached_tokens", rec.get("cached"))
    return None, None


def decode(arm):
    d = load(os.path.join(OUT, arm, "conc_t0.json"))
    cells = {}
    for rec in walk(d, "end_to_end_tps"):
        key = (rec.get("prompt"), rec.get("streams", rec.get("level")))
        cells[key] = (rec.get("end_to_end_tps"), rec.get("tokens_per_round", rec.get("tokens_per_chunk")))
    return cells


def hashes(path):
    d = load(path)
    out = {}
    for rec in walk(d, "token_sha256"):
        out.setdefault(str(rec.get("name", rec.get("prompt", rec.get("label", "")))), set()).add(rec["token_sha256"])
    return out


def verdict(m, b):
    if len(m) < 2 or len(b) < 2 or None in m + b:
        return "-"
    gap = (mean(b) - mean(m)) / mean(m) * 100
    lower = max(b) < min(m)
    higher = min(b) > max(m)
    return f"{gap:+.1f}% " + ("SLOWER" if lower and gap < -1 else "faster" if higher and gap > 1 else "level")


def time_verdict(m, b):
    # a prompt time: lower is better, so the branch is slower when both its runs are above both main runs
    if len(m) < 2 or len(b) < 2 or None in m + b:
        return "-"
    gap = (mean(b) - mean(m)) / mean(m) * 100
    if min(b) > max(m) and gap > 1:
        return f"{gap:+.1f}% SLOWER"
    if max(b) < min(m) and gap < -1:
        return f"{gap:+.1f}% faster"
    return f"{gap:+.1f}% level"


tt = {a: ttft(a) for a in ARMS}
print("| cold prompt (s, median of 3) | " + " | ".join(ARMS) + " | U vs main | F vs main |")
print("|---" * (len(ARMS) + 3) + "|")
for size in ("2k", "8k", "32k", "64k"):
    row = [tt[a].get(size) for a in ARMS]
    m = [tt[a].get(size) for a in ARMS if a.startswith("M")]
    u = [tt[a].get(size) for a in ARMS if a.startswith("U")]
    f = [tt[a].get(size) for a in ARMS if a.startswith("F")]
    print(f"| {size} | " + " | ".join("-" if v is None else f"{v:.2f}" for v in row) + f" | {time_verdict(m, u)} | {time_verdict(m, f)} |")
ct = {a: cache_ttft(a) for a in ARMS}
print("| bench_cache --require-cold ttft_s (cached) | " + " | ".join(f"{ct[a][0]} ({ct[a][1]})" for a in ARMS) + " | | |")
dec = {a: decode(a) for a in ARMS}
keys = sorted({k for a in ARMS for k in dec[a]}, key=lambda k: (str(k[0]), k[1] or 0))
print()
print("| decode tok/s (tokens a round) | " + " | ".join(ARMS) + " | U vs main | F vs main |")
print("|---" * (len(ARMS) + 3) + "|")
for k in keys:
    vals = [dec[a].get(k, (None, None)) for a in ARMS]
    m = [dec[a].get(k, (None,))[0] for a in ARMS if a.startswith("M")]
    u = [dec[a].get(k, (None,))[0] for a in ARMS if a.startswith("U")]
    f = [dec[a].get(k, (None,))[0] for a in ARMS if a.startswith("F")]
    cells = " | ".join("-" if v[0] is None else f"{v[0]:.1f} ({v[1]})" for v in vals)
    print(f"| {k[0]} x{k[1]} | {cells} | {verdict(m, u)} | {verdict(m, f)} |")
print()
for a in ARMS:
    try:
        print(f"MEM {a}: {open(os.path.join(OUT, a, 'mem.txt')).read().strip()}")
    except OSError:
        pass
# replies: every speed arm's hashes against M1's
ref = hashes(os.path.join(OUT, "M1", "conc_t0.json"))
for a in ARMS:
    h = hashes(os.path.join(OUT, a, "conc_t0.json"))
    same = sum(1 for k in ref if h.get(k) == ref[k])
    print(f"REPLIES {a} conc_t0 vs M1: {same}/{len(ref)} prompts with identical hash sets")
ex = os.path.join(OUT, "exact")
lref = hashes(os.path.join(ex, "main", "on", "long.json"))
for arm in ("main/on", "main/off", "pr-default/on", "pr-default/off", "pr-fused/on", "pr-fused/off"):
    h = hashes(os.path.join(ex, arm, "long.json"))
    same = sum(1 for k in lref if h.get(k) == lref[k])
    print(f"LONG {arm} vs main/on: {same}/{len(lref)} prompts identical; distinct hashes a prompt {sorted(len(v) for v in h.values())}")
for rows in ("768", "3072"):
    m = hashes(os.path.join(ex, f"main-chunk{rows}", "long.json"))
    f = hashes(os.path.join(ex, f"fused-chunk{rows}", "long.json"))
    same = sum(1 for k in m if f.get(k) == m[k])
    print(f"CHUNK {rows}: fused vs main at the same chunk: {same}/{len(m)} prompts identical")
for arm in ("main", "pr-default", "pr-fused"):
    for part in ("on/concurrent.json", "on/golden.json", "on/long.json", "off/long.json"):
        d = load(os.path.join(ex, arm, part))
        eq = {k: sum(r.get(k, 0) for r in walk(d, k)) for k in ("alone_equal", "alone_unequal", "serial_equal", "serial_unequal", "failed")}
        print(f"EQUAL {arm} {part}: {eq}")

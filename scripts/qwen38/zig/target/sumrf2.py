"""sumrf2.py OUT - receiptrf2.sh's tables: cold prompts and decode cells, tokens a round, the noise rule, memory, and
token hashes compared across arms (speed invocations, long prompts, prompt passes of several sizes).

Writes OUT/cells.csv, OUT/rule.md (every cell with its verdicts, then the rerun's), OUT/rerun.txt (invocations with a
slower cell in the first pair) and OUT/replies.md. A cell is slower when both branch runs are past both main runs (lower
tok/s, or a longer time) and the mean gap is over 1%; it gets one rerun (M3 U3 F3 M4 F4 U4), and a repeat is a loss.
"""
import collections
import csv
import json
import os
import re
import statistics
import sys

OUT = sys.argv[1]
ARMS = ["M1", "U1", "F1", "M2", "F2", "U2", "M3", "U3", "F3", "M4", "F4", "U4"]
TIMES = ["ttft", "cache"]
RATES = ["openai_t0", "conc_t0", "conc_t1_s1234"]
INVOCATIONS = TIMES + RATES


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def metric_deltas(path):
    seen = {}
    if not os.path.exists(path):
        return {}
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.match(r"(\S+) (before|after) (.*)", line.strip())
        if not m:
            continue
        vals = {}
        for k, v in re.findall(r"(\S*mtp_(?:drafted|accepted)_total)\S* (\d+)", m.group(3)):
            vals["accepted" if "accepted" in k else "drafted"] = int(v)
        seen.setdefault(m.group(1), {})[m.group(2)] = vals
    out = {}
    for name, pair in seen.items():
        b, a = pair.get("before"), pair.get("after")
        if b and a and "accepted" in a and "accepted" in b:
            out[name] = (a["accepted"] - b["accepted"], a.get("drafted", 0) - b.get("drafted", 0))
    return out


def rows_of(arm, inv, d):
    rows = []
    if inv == "ttft":
        try:
            text = open(os.path.join(d, "ttft.out"), encoding="utf-8", errors="replace").read()
        except OSError:
            return rows
        for m in re.finditer(r"^summary cold(\d+k)-off idle n (\d+) ttft med ([0-9.]+)", text, re.M):
            rows.append({"arm": arm, "invocation": inv, "prompt": m.group(1), "streams": 1, "value": float(m.group(3))})
        return rows
    data = load(os.path.join(d, inv + ".json"))
    if data is None:
        return rows
    if inv == "cache":
        first = [r for r in data.get("rows", []) if r.get("phase") == "first"]
        if first:
            rows.append({"arm": arm, "invocation": inv, "prompt": f"{first[0].get('prompt_tokens')} tokens", "streams": 1,
                         "value": first[0].get("ttft_s"), "cached": first[0].get("cached_tokens")})
        return rows
    if inv.startswith("openai"):
        for e in data if isinstance(data, list) else []:
            rows.append({"arm": arm, "invocation": inv, "prompt": e.get("prompt"), "streams": 1,
                         "value": e.get("decode_tps_median"), "tokens_per_chunk": e.get("tokens_per_chunk_median")})
        return rows
    for c in data.get("cells", []):
        rows.append({"arm": arm, "invocation": inv, "prompt": c.get("prompt"), "streams": c.get("streams"),
                     "value": c.get("aggregate_tps"), "tokens_per_chunk": (c.get("pooled") or {}).get("tokens_per_chunk"),
                     "failed": c.get("failed"), "unmeasured": c.get("unmeasured")})
    return rows


rows, deltas, present = [], {}, []
for arm in ARMS:
    d = os.path.join(OUT, arm)
    if not os.path.isdir(d):
        continue
    present.append(arm)
    deltas[arm] = metric_deltas(os.path.join(d, "metrics.txt"))
    for inv in INVOCATIONS:
        rows += rows_of(arm, inv, d)
for r in rows:
    t = r.get("tokens_per_chunk")
    r["tokens_per_round"] = round(t, 3) if isinstance(t, (int, float)) else None
    a, dr = deltas.get(r["arm"], {}).get(r["invocation"], (None, None))
    r["server_accepted"], r["server_drafted"] = a, dr
    r["server_acceptance"] = round(a / dr, 4) if a is not None and dr else None
cols = ["arm", "invocation", "prompt", "streams", "value", "tokens_per_round", "server_accepted", "server_drafted",
        "server_acceptance", "cached", "failed", "unmeasured"]
with open(os.path.join(OUT, "cells.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)

table, tpr = {}, {}
for r in rows:
    k = (r["invocation"], str(r["prompt"]), r["streams"])
    if isinstance(r["value"], (int, float)):
        table.setdefault(k, {})[r["arm"]] = r["value"]
    if r["tokens_per_round"] is not None:
        tpr.setdefault(k, {})[r["arm"]] = r["tokens_per_round"]


def verdict(cell, mains, branch, lower_is_better):
    m = [cell[a] for a in mains if a in cell]
    b = [cell[a] for a in branch if a in cell]
    if len(m) < 2 or len(b) < 2:
        return None
    gap = (statistics.fmean(b) - statistics.fmean(m)) / statistics.fmean(m) * 100
    if lower_is_better:
        slower = min(b) > max(m) and gap > 1.0
        faster = max(b) < min(m) and gap < -1.0
    else:
        slower = max(b) < min(m) and gap < -1.0
        faster = min(b) > max(m) and gap > 1.0
    return gap, ("SLOWER" if slower else "faster" if faster else "level")


def mean_of(cell, arms):
    v = [cell[a] for a in arms if a in cell]
    return f"{statistics.fmean(v):.3f}" if v else "-"


def order(k):
    size = int(k[1][:-1]) if k[0] == "ttft" and k[1].endswith("k") else 0
    return (INVOCATIONS.index(k[0]), size, k[1], k[2] or 0)


fmt = lambda v: "-" if v is None else f"{v[0]:+.1f}% {v[1]}"
first = ["M1", "M2", "U1", "U2", "F1", "F2"]
lines = ["| invocation | prompt | streams | " + " | ".join(first) + " | U vs main | F vs main | tokens a round M / U / F |",
         "|---" * (len(first) + 6) + "|"]
rerun, again = set(), []
for k in sorted(table, key=order):
    cell = table[k]
    low = k[0] in TIMES
    vu = verdict(cell, ["M1", "M2"], ["U1", "U2"], low)
    vf = verdict(cell, ["M1", "M2"], ["F1", "F2"], low)
    t = tpr.get(k, {})
    rounds = " / ".join(mean_of(t, a) for a in (["M1", "M2"], ["U1", "U2"], ["F1", "F2"])) if t else "-"
    digits = 3 if k[0] == "cache" else 2 if low else 1
    vals = [f"{cell[a]:.{digits}f}" if a in cell else "-" for a in first]
    lines.append("| " + " | ".join([k[0], k[1], str(k[2])] + vals + [fmt(vu), fmt(vf), rounds]) + " |")
    for arms, v in ((["U3", "U4"], vu), (["F3", "F4"], vf)):
        if v and v[1] == "SLOWER":
            rerun.add(k[0])
            r2 = verdict(cell, ["M3", "M4"], arms, low)
            if r2 is not None:
                again.append((k, arms[0][0], r2))
if any(a in present for a in ("M3", "M4")):
    lines += ["", "Rerun (M3 U3 F3 M4 F4 U4) of the cells slower in the first pair:", ""]
    lines += [f"- {k} {arm}: {g:+.1f}% {v}{' (LOSS: slower again)' if v == 'SLOWER' else ''}" for k, arm, (g, v) in again]
    if not again:
        lines.append("- none of the rerun's cells was slower in the first pair")
lines += ["", "Server acceptance (mtp_accepted_total over mtp_drafted_total, per invocation):", ""]
for inv in RATES:
    accs = []
    for arm in present:
        a, dr = deltas.get(arm, {}).get(inv, (None, None))
        if a is not None and dr:
            accs.append(f"{arm} {a}/{dr} = {a / dr:.4f}")
    if accs:
        lines.append(f"- {inv}: " + ", ".join(accs))
lines += ["", "Memory after each arm (docker stats) and the pool line:", ""]
for arm in present:
    mem = open(os.path.join(OUT, arm, "mem.txt")).read().strip() if os.path.exists(os.path.join(OUT, arm, "mem.txt")) else "-"
    pool = "-"
    log = os.path.join(OUT, arm, "server.log")
    if os.path.exists(log):
        for line in open(log, encoding="utf-8", errors="replace"):
            if "streams at once" in line:
                m = re.search(r"(\d+ streams at once[^;]*)", line)
                pool = m.group(1) if m else line.strip()[:160]
                break
    lines.append(f"- {arm}: {mem}; {pool}")
with open(os.path.join(OUT, "rule.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "rerun.txt"), "w") as f:
    f.write("".join(f"{x}\n" for x in sorted(rerun)))


def hashes(path):
    found = []

    def walk(x):
        if isinstance(x, dict):
            v = x.get("token_sha256")
            if isinstance(v, str):
                found.append(v)
            for y in x.values():
                walk(y)
        elif isinstance(x, list):
            for y in x:
                walk(y)

    walk(load(path))
    return collections.Counter(found)


def failed(path):
    d = load(path)
    return sum(c.get("failed") or 0 for c in (d or {}).get("cells", [])) if isinstance(d, dict) else 0


rep = ["| invocation | arm | hashes | equal to M1 |", "|---|---|---|---|"]
for inv in ["cache", "openai_t0", "conc_t0", "conc_t1_s1234"]:
    ref = hashes(os.path.join(OUT, "M1", inv + ".json"))
    for arm in present:
        h = hashes(os.path.join(OUT, arm, inv + ".json"))
        same = sum((h & ref).values())
        rep.append(f"| {inv} | {arm} | {sum(h.values())} | {same} of {sum(ref.values())} |")
ex = os.path.join(OUT, "exact")
rep += ["", "| long prompts | hashes | distinct | failed | equal to main/on |", "|---|---|---|---|---|"]
lref = hashes(os.path.join(ex, "main", "on", "long.json"))
for arm in ["main/on", "main/off", "pr-default/on", "pr-default/off", "pr-fused/on", "pr-fused/off"]:
    p = os.path.join(ex, *arm.split("/"), "long.json")
    h = hashes(p)
    rep.append(f"| {arm} | {sum(h.values())} | {len(h)} | {failed(p)} | {sum((h & lref).values())} of {sum(lref.values())} |")
rep += ["", "| prompt passes | main hashes (failed) | fused hashes (failed) | equal |", "|---|---|---|---|"]
for rows_ in ["1000", "2048", "3072"]:
    pm, pf = os.path.join(ex, f"main-chunk{rows_}", "long.json"), os.path.join(ex, f"fused-chunk{rows_}", "long.json")
    hm, hf = hashes(pm), hashes(pf)
    rep.append(f"| {rows_} rows | {sum(hm.values())} ({failed(pm)}) | {sum(hf.values())} ({failed(pf)}) | "
               f"{sum((hm & hf).values())} of {sum(hm.values())}{' (identical)' if hm == hf and hm else ''} |")
with open(os.path.join(OUT, "replies.md"), "w") as f:
    f.write("\n".join(rep) + "\n")
print(f"sumrf2: {len(rows)} rows, {len(table)} cells, arms {present}, rerun {sorted(rerun)}, "
      f"losses {len([x for x in again if x[2][1] == 'SLOWER'])}")

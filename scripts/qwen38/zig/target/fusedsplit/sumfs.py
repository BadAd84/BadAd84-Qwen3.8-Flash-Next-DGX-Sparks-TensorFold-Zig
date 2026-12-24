"""sumfs.py OUT - cells, tokens a round and the noise rule over receiptfs.sh's arms (M main, F the branch with
TF_FLASHNEXT_FUSED_SPLIT=1, U the branch with it unset).

Writes OUT/cells.csv (every cell of every arm), OUT/rule5.md (per cell: each branch arm against main, the noise rule)
and OUT/rerun.txt (the invocations holding a cell slower in the first pair). The rule: a cell is slower when both
branch runs are under both main runs and the mean gap is over 1%; it gets one rerun (arms 3 and 4), and a repeat is a
loss. A cell is faster when both branch runs are over both main runs and the mean gap is over 1%.
"""
import csv
import json
import os
import re
import statistics
import sys

OUT = sys.argv[1]
BRANCHES = {"F": "TF_FLASHNEXT_FUSED_SPLIT=1", "U": "TF_FLASHNEXT_FUSED_SPLIT unset"}
ARMS = [f"{b}{i}" for i in (1, 2, 3, 4) for b in ("M", *BRANCHES)]
INVOCATIONS = ["openai_t0", "conc_t0", "conc_t1_s1234"]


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


def openai_rows(arm, inv, data):
    return [{"arm": arm, "invocation": inv, "prompt": e.get("prompt"), "temperature": e.get("temperature"), "seed": "",
             "streams": 1, "aggregate_tps": e.get("decode_tps_median"), "per_stream_tps": e.get("decode_tps_median"),
             "tokens_per_chunk": e.get("tokens_per_chunk_median"), "failed": 0, "unmeasured": 0}
            for e in (data if isinstance(data, list) else [])]


def concurrent_rows(arm, inv, data):
    seed = inv.split("_s")[1] if "_s" in inv else ""
    return [{"arm": arm, "invocation": inv, "prompt": c.get("prompt"), "temperature": c.get("temperature"),
             "seed": seed, "streams": c.get("streams"), "aggregate_tps": c.get("aggregate_tps"),
             "per_stream_tps": c.get("per_stream_tps"), "tokens_per_chunk": (c.get("pooled") or {}).get("tokens_per_chunk"),
             "failed": c.get("failed"), "unmeasured": c.get("unmeasured")} for c in data.get("cells", [])]


rows, deltas = [], {}
for arm in ARMS:
    d = os.path.join(OUT, arm)
    if not os.path.isdir(d):
        continue
    deltas[arm] = metric_deltas(os.path.join(d, "metrics.txt"))
    for inv in INVOCATIONS:
        p = os.path.join(d, inv + ".json")
        if os.path.exists(p):
            data = json.load(open(p))
            rows += openai_rows(arm, inv, data) if inv.startswith("openai") else concurrent_rows(arm, inv, data)
BRANCHES = {b: v for b, v in BRANCHES.items() if os.path.isdir(os.path.join(OUT, f"{b}1"))}
for r in rows:
    t = r["tokens_per_chunk"]
    r["tokens_per_round"] = round(t, 3) if isinstance(t, (int, float)) else None
    r["accepted_per_round"] = round(t - 1, 3) if isinstance(t, (int, float)) else None
    a, dr = deltas.get(r["arm"], {}).get(r["invocation"], (None, None))
    r["server_accepted"], r["server_drafted"] = a, dr
    r["server_acceptance"] = round(a / dr, 4) if a is not None and dr else None
cols = ["arm", "invocation", "prompt", "temperature", "seed", "streams", "aggregate_tps", "per_stream_tps",
        "tokens_per_round", "accepted_per_round", "server_accepted", "server_drafted", "server_acceptance", "failed",
        "unmeasured"]
with open(os.path.join(OUT, "cells.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow({k: (round(v, 2) if isinstance(v, float) and k in ("aggregate_tps", "per_stream_tps") else v)
                    for k, v in r.items()})


def key(r):
    return (r["invocation"], r["prompt"], r["temperature"], r["seed"], r["streams"])


table, tpr = {}, {}
for r in rows:
    if isinstance(r["aggregate_tps"], (int, float)):
        table.setdefault(key(r), {})[r["arm"]] = r["aggregate_tps"]
    if r["tokens_per_round"] is not None:
        tpr.setdefault(key(r), {})[r["arm"]] = r["tokens_per_round"]


def verdict(cell, mains, branch):
    m = [cell[a] for a in mains if a in cell]
    b = [cell[a] for a in branch if a in cell]
    if len(m) < 2 or len(b) < 2:
        return None
    gap = (statistics.fmean(b) - statistics.fmean(m)) / statistics.fmean(m) * 100
    slower = max(b) < min(m) and gap < -1.0
    faster = min(b) > max(m) and gap > 1.0
    return gap, ("SLOWER" if slower else "faster" if faster else "level")


def mean_of(cell, arms):
    v = [cell[a] for a in arms if a in cell]
    return f"{statistics.fmean(v):.2f}" if v else "-"


heads = ["M1", "M2"] + [f"{b}{i}" for b in BRANCHES for i in (1, 2)]
lines = ["| invocation | prompt | temp | seed | streams | " + " | ".join(heads) + " | "
         + " | ".join(f"{b} vs main" for b in BRANCHES) + " | tokens a round M / " + " / ".join(BRANCHES) + " |",
         "|" + "---|" * (5 + len(heads) + len(BRANCHES) + 1)]
rerun, losses, tally = set(), [], {b: {"faster": 0, "level": 0, "SLOWER": 0} for b in BRANCHES}
fmt = lambda v: "-" if v is None else f"{v[0]:+.1f}% {v[1]}"
for k in sorted(table, key=lambda k: (INVOCATIONS.index(k[0]), str(k[1]), str(k[2]), k[4] or 0)):
    cell, t = table[k], tpr.get(k, {})
    vs = {b: verdict(cell, ["M1", "M2"], [f"{b}1", f"{b}2"]) for b in BRANCHES}
    rounds = " / ".join(mean_of(t, [f"{x}1", f"{x}2"]) for x in ("M", *BRANCHES))
    lines.append("| " + " | ".join([str(x) for x in k] + [f"{cell[a]:.1f}" if a in cell else "-" for a in heads]
                                   + [fmt(vs[b]) for b in BRANCHES] + [rounds]) + " |")
    for b, v in vs.items():
        if v is None:
            continue
        tally[b][v[1]] += 1
        if v[1] == "SLOWER":
            rerun.add(k[0])
            again = verdict(cell, ["M3", "M4"], [f"{b}3", f"{b}4"])
            if again is not None:
                losses.append((k, b, again))
lines += ["", "Verdicts in the first pair: " + "; ".join(f"{BRANCHES[b]}: {n['faster']} faster, {n['level']} level, "
                                                         f"{n['SLOWER']} slower" for b, n in tally.items())]
if losses or any(any(a in c for a in ("M3", "M4")) for c in table.values()):
    lines += ["", "Rerun (M3 F3 U3 M4 U4 F4) of the cells slower in the first pair:", ""]
    lines += [f"- {k} {BRANCHES[b]}: {g:+.1f}% {v}{' (LOSS: slower again)' if v == 'SLOWER' else ''}"
              for k, b, (g, v) in losses]
with open(os.path.join(OUT, "rule5.md"), "w") as f:
    f.write("\n".join(lines) + "\n")
with open(os.path.join(OUT, "rerun.txt"), "w") as f:
    f.write("".join(f"{x}\n" for x in sorted(rerun)))
print(f"sumfs: {len(rows)} rows, {len(table)} cells, rerun {sorted(rerun)}, "
      f"losses {len([x for x in losses if x[2][1] == 'SLOWER'])}, tally {tally}")

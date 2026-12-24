"""psum.py OUT - receiptfs.sh's prompt, memory and draft figures per arm (M main, F the branch with
TF_FLASHNEXT_FUSED_SPLIT=1, U the branch with it unset).

Writes OUT/prompt.md and OUT/prompt.csv: tools/bench_cache.py's cold first request (ttft_s, prompt and cached tokens,
qualified) at each length from the prompt-cache-off boot ARMp, ttft.py's cold medians from the decode boot, the
server's model and memory line of both boots, and draftfs.py's drafted and plain decode at one stream. A lower time is
better: a branch is slower when both its runs are over both main runs and the mean gap is over 1%.
"""
import csv
import json
import os
import re
import statistics
import sys

OUT = sys.argv[1]
ARMS = ["M1", "M2", "F1", "F2", "U1", "U2"]
SIZES = (2048, 8192, 32768, 65536)


def load(path):
    try:
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def model_line(path):
    try:
        text = open(path, encoding="utf-8", errors="replace").read()
    except OSError:
        return None
    m = re.search(r"model (\d+\.\d+) GiB;([^\n]*)", text)
    return (float(m.group(1)), m.group(2).strip()[:160]) if m else None


def verdict(vals, branch):
    m = [vals[a] for a in ("M1", "M2") if vals.get(a) is not None]
    b = [vals[a] for a in (f"{branch}1", f"{branch}2") if vals.get(a) is not None]
    if len(m) < 2 or len(b) < 2:
        return "-"
    gap = (statistics.fmean(b) - statistics.fmean(m)) / statistics.fmean(m) * 100
    slower = min(b) > max(m) and gap > 1.0
    faster = max(b) < min(m) and gap < -1.0
    return f"{gap:+.1f}% {'SLOWER' if slower else 'faster' if faster else 'level'}"


rows, lines = [], ["# Prompt speed, memory and drafts", ""]
cold = {n: {} for n in SIZES}
for arm in ARMS:
    for n in SIZES:
        r = load(os.path.join(OUT, f"{arm}p", f"cold{n}.json"))
        if r is None:
            continue
        first = r["rows"][0]
        cold[n][arm] = first.get("ttft_s")
        rows.append({"arm": arm, "measure": f"bench_cache cold{n}", "value": first.get("ttft_s"),
                     "prompt_tokens": first.get("prompt_tokens"), "cached_tokens": first.get("cached_tokens"),
                     "cache_state": first.get("cache_state"), "qualified": r.get("qualified"),
                     "fixture_sha256": r.get("fixture_sha256"),
                     "equal_first_tokens": sum(1 for x in r["rows"][1:] if x.get("equal_first_tokens") is True),
                     "rows": len(r["rows"])})
lines += ["## bench_cache.py --require-cold, first request ttft_s (prompt cache off, --parallel 1, 131,072 window)", "",
          "| prompt tokens | " + " | ".join(ARMS) + " | F vs main | U vs main |", "|" + "---|" * (len(ARMS) + 3)]
for n in SIZES:
    v = cold[n]
    lines.append(f"| {n} | " + " | ".join(f"{v[a]:.3f}" if v.get(a) is not None else "-" for a in ARMS)
                 + f" | {verdict(v, 'F')} | {verdict(v, 'U')} |")
lines += ["", "Every request: " + "; ".join(sorted({f"{x['arm']} {x['measure']}: {x['prompt_tokens']} tokens, cached "
                                                    f"{x['cached_tokens']}, {x['cache_state']}, qualified {x['qualified']}, "
                                                    f"{x['equal_first_tokens']}/{x['rows'] - 1} later replies equal"
                                                    for x in rows})), ""]
ttft = {}
for arm in ARMS:
    try:
        text = open(os.path.join(OUT, arm, "ttft.out"), encoding="utf-8", errors="replace").read()
    except OSError:
        continue
    for case, med in re.findall(r"^summary (cold\d+k-off) idle n \d+ ttft med ([\d.]+)", text, re.M):
        ttft.setdefault(case, {})[arm] = float(med)
        rows.append({"arm": arm, "measure": f"ttft.py {case} median", "value": float(med)})
lines += ["## ttft.py cold prompts, median of 3 (prompt cache on, each prompt new to the server)", "",
          "| case | " + " | ".join(ARMS) + " | F vs main | U vs main |", "|" + "---|" * (len(ARMS) + 3)]
for case in sorted(ttft):
    v = ttft[case]
    lines.append(f"| {case} | " + " | ".join(f"{v[a]:.3f}" if a in v else "-" for a in ARMS)
                 + f" | {verdict(v, 'F')} | {verdict(v, 'U')} |")
lines += ["", "## The server's memory line", "", "| arm | decode boot | prompt boot |", "|---|---|---|"]
for arm in ARMS:
    a, b = model_line(os.path.join(OUT, arm, "server.log")), model_line(os.path.join(OUT, f"{arm}p", "server.log"))
    lines.append(f"| {arm} | {'-' if a is None else f'model {a[0]} GiB;' + a[1]} | "
                 f"{'-' if b is None else f'model {b[0]} GiB;' + b[1]} |")
    for kind, x in (("decode", a), ("prompt", b)):
        if x is not None:
            rows.append({"arm": arm, "measure": f"model GiB, {kind} boot", "value": x[0]})
lines += ["", "## Drafted against \"draft\": false at one stream (draftfs.py, median of 2, tok/s)", "",
          "| arm | cell | drafted | plain | replies equal |", "|---|---|---|---|---|"]
for arm in ARMS:
    d = load(os.path.join(OUT, arm, "draft.json"))
    for c in (d or {}).get("cells", []):
        lines.append(f"| {arm} | {c['prompt']} t{c['temperature']} | {c['drafted_tps']:.1f} | {c['plain_tps']:.1f} | "
                     f"{c['equal']} |" if c["drafted_tps"] and c["plain_tps"] else f"| {arm} | {c} | - | - | - |")
        rows.append({"arm": arm, "measure": f"draftfs {c['prompt']} t{c['temperature']} drafted", "value": c["drafted_tps"]})
        rows.append({"arm": arm, "measure": f"draftfs {c['prompt']} t{c['temperature']} plain", "value": c["plain_tps"]})
with open(os.path.join(OUT, "prompt.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
cols = ["arm", "measure", "value", "prompt_tokens", "cached_tokens", "cache_state", "qualified", "equal_first_tokens",
        "rows", "fixture_sha256"]
with open(os.path.join(OUT, "prompt.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
    w.writeheader()
    for r in rows:
        w.writerow(r)
print("\n".join(lines))

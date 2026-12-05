#!/usr/bin/env python3
"""OTS-738 scoring. usage: score738.py gate MIXFILE | short SHORTFILE | table OUTDIR"""
import json, statistics, sys, os, glob

def memtotal_gib():
    for row in open("/proc/meminfo"):
        if row.startswith("MemTotal"):
            return int(row.split()[1]) / 2**20

def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else None

def mix(path):
    d = json.load(open(path)); s = d["summary"]; r = d["results"]
    ok = [x for x in r if not x["error"] and x["first"] is not None]
    per = [(x["tokens"] - 1) / (x["last"] - x["first"]) for x in ok if x["tokens"] > 1 and x["last"] > x["first"]]
    ttft = [x["first"] - x["sent"] for x in ok]
    errs = [x["error"] for x in r if x["error"]]
    drops = sum(1 for e in errs if "memory" in e.lower())
    peak = s.get("peak_used_gib")
    return {"agg": s["output_tps"], "ok": s["ok"], "req": s["requests"], "failed": s["failed"], "drops": drops,
            "per_med": round(statistics.median(per), 1) if per else None, "per_min": round(min(per), 1) if per else None,
            "ttft50": round(pct(ttft, .5), 2) if ttft else None, "ttft95": round(pct(ttft, .95), 2) if ttft else None,
            "memavail_min": round(memtotal_gib() - peak, 1) if peak is not None else None,
            "shas": {x["id"]: x["token_sha"] for x in r}}

def short(path):
    d = json.load(open(path)); c = d["cells"]
    return {x["prompt"]: (x["aggregate_tps"], x["per_stream_tps"], x["ttft_s_max"], x["failed"]) for x in c}

def counters(path):
    try:
        t = open(path).read().split("\n"); b, a = t[0], t[1]
        def g(line, k):
            for p in line.split():
                if p.startswith("tensorfold:" + k + "="): return float(p.split("=")[1])
        dr = g(a, "mtp_drafted_total") - g(b, "mtp_drafted_total"); ac = g(a, "mtp_accepted_total") - g(b, "mtp_accepted_total")
        return round(ac / dr, 3) if dr else None
    except Exception:
        return None

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gate":
        try:
            m = mix(sys.argv[2])
        except Exception as e:
            print("gate: no readable N=32 mix-cold:", e); sys.exit(1)
        ok = m["drops"] == 0 and m["failed"] == 0 and (m["memavail_min"] or 0) >= 2.0
        print("gate", "PASS" if ok else "FAIL", {k: v for k, v in m.items() if k != "shas"}); sys.exit(0 if ok else 1)
    elif cmd == "short":
        print(short(sys.argv[2]))
    elif cmd == "table":
        base = None; rows = []
        for d in sorted(glob.glob(os.path.join(sys.argv[2], "[0-9]*-*"))):
            tag = os.path.basename(d); N = int(tag.split("-")[0])
            row = {"leg": tag, "N": N}
            for cell in ("mix-cold", "mix-resume"):
                try: row[cell] = mix(os.path.join(d, cell + ".json"))
                except Exception: row[cell] = None
            try: row["short"] = short(os.path.join(d, "short.json"))
            except Exception: row["short"] = None
            row["acc_cold"] = counters(os.path.join(d, "mix-cold.counters"))
            row["acc_resume"] = counters(os.path.join(d, "mix-resume.counters"))
            rows.append(row)
        ref = next((r["mix-cold"]["shas"] for r in rows if r["N"] == 8 and r["mix-cold"]), None)
        for r in rows:
            m = r["mix-cold"]
            r["exact_vs_n8"] = None if not (m and ref) else all(m["shas"].get(k) == v for k, v in ref.items())
            for c in ("mix-cold", "mix-resume"):
                if r[c]: r[c].pop("shas")
        print(json.dumps(rows, indent=1))

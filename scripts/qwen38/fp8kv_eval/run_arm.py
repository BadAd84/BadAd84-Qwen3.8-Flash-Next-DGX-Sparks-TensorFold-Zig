#!/usr/bin/env python3
"""run_arm.py - send the frozen manifest to one served arm (docs/FP8-KV-QUALITY-EVAL.md, OTS-562 Stage 2).
Runs on spark6, stdlib only, no scoring (scoring is score_arm.py, off spark6).

  run_arm.py --manifest M --out RAW.jsonl [--url URL] [--concurrency 6] [--first N] [--probe30k]

Request: POST /v1/chat/completions, temperature 0, top_p 1, seed 561, thinking off (chat_template_kwargs),
no system prompt, max_tokens from the manifest row. Order: every non-long row in manifest order, then the long
rows in manifest order (spec: the long items run last). Long rows are regenerated from `gen` and must match
`messages_sha256` or the run stops before sending anything.
Raw row: id, stratum, http, finish, ntok, prompt_tokens, content, reply_sha, error (null, or why; never scored wrong).
--probe30k: before the first item send the first long item whose target is 30000 and write PROBE30K.json next to
RAW (http, prompt_tokens as the server counts them, finish). A non-200 probe drops every 30k long item from this
run and from the file (spec: Context fit).
--first N: only the first N rows of manifest order (the determinism re-run, N=100); order is manifest order.
Resumable: ids already in RAW are skipped. Exit 0 when every row was sent, 3 on a refused probe-less abort.
"""
import argparse, hashlib, json, os, sys, threading, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fp8kv_common as C  # noqa: E402


def model_id(url):
    try:
        with urllib.request.urlopen(url + "/v1/models", timeout=30) as r:
            return json.load(r)["data"][0]["id"]
    except Exception:
        return "Qwen3.8-Flash-Next"


def post(url, model, messages, max_tokens, timeout):
    body = {"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0, "top_p": 1,
            "seed": C.SEED, "stream": False, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, json.load(r), None
    except urllib.error.HTTPError as e:
        return e.code, None, f"HTTP {e.code}: {e.read()[:300]!r}"
    except Exception as e:  # timeout, reset, bad JSON: transport failure, never a wrong answer
        return 0, None, f"{type(e).__name__}: {e}"


def messages_for(row):
    if row["stratum"] != "long":
        return row["messages"]
    g = row["gen"]
    msgs, val = C.long_messages(g["item_seed"], g["n_lines"], g["needle_pos"])
    if C.messages_sha(msgs) != row["messages_sha256"] or val != row["gold"]:
        sys.exit(f"long row {row['id']}: regenerated messages do not match the manifest")
    return msgs


def one(url, model, row, timeout):
    t0 = time.time()
    http, js, err = post(url, model, messages_for(row), row["max_tokens"], timeout)
    out = {"id": row["id"], "stratum": row["stratum"], "http": http, "finish": None, "ntok": 0,
           "prompt_tokens": None, "content": None, "reply_sha": None, "error": err, "seconds": round(time.time() - t0, 2)}
    if js is not None:
        try:
            ch = js["choices"][0]
            out["content"] = ch["message"].get("content") or ""
            out["finish"] = ch.get("finish_reason")
            u = js.get("usage") or {}
            out["ntok"] = u.get("completion_tokens", 0)
            out["prompt_tokens"] = u.get("prompt_tokens")
            out["reply_sha"] = hashlib.sha256(out["content"].encode()).hexdigest()[:16]
        except (KeyError, IndexError, TypeError, AttributeError):
            out["error"] = f"malformed reply: {json.dumps(js)[:200]}"
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--url", default=os.environ.get("API_URL", "http://127.0.0.1:8888"))
    ap.add_argument("--concurrency", type=int, default=6)
    ap.add_argument("--first", type=int)
    ap.add_argument("--probe30k", action="store_true")
    ap.add_argument("--timeout", type=int, default=1800)
    o = ap.parse_args()
    rows = [json.loads(l) for l in open(o.manifest) if l.strip()]
    if o.first:
        rows = rows[:o.first]
    order = [r for r in rows if r["stratum"] != "long"] + [r for r in rows if r["stratum"] == "long"]
    for r in order:  # fail before any request if a long row does not regenerate
        if r["stratum"] == "long":
            messages_for(r)
    model = model_id(o.url)
    done = set()
    if os.path.exists(o.out):
        done = {json.loads(l)["id"] for l in open(o.out) if l.strip()}
    if o.probe30k:
        pr = next((r for r in order if r["stratum"] == "long" and r["target_tokens"] == 30000), None)
        if pr is not None:
            res = one(o.url, model, pr, o.timeout)
            probe = {k: res[k] for k in ("id", "http", "finish", "prompt_tokens", "error", "seconds")}
            json.dump(probe, open(os.path.join(os.path.dirname(os.path.abspath(o.out)), "PROBE30K.json"), "w"))
            print("PROBE30K", json.dumps(probe), flush=True)
            if res["http"] != 200:
                order = [r for r in order if not (r["stratum"] == "long" and r["target_tokens"] == 30000)]
                print("PROBE30K rejected: the 30k long items are not sent", flush=True)
    todo = [r for r in order if r["id"] not in done]
    lock = threading.Lock()
    n = [0]
    with open(o.out, "a") as f, ThreadPoolExecutor(o.concurrency) as ex:
        def work(r):
            res = one(o.url, model, r, o.timeout)
            with lock:
                f.write(json.dumps(res) + "\n"); f.flush(); n[0] += 1
                if n[0] % 25 == 0 or res["error"]:
                    print(f"RUN {n[0]}/{len(todo)} last {res['id']} http {res['http']} err {res['error']}", flush=True)
        list(ex.map(work, todo))
    print(f"RUN-DONE sent {n[0]} of {len(todo)}", flush=True)


main()

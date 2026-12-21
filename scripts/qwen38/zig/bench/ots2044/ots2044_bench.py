#!/usr/bin/env python3
"""ots2044_bench.py - one bench harness for any OpenAI-compatible chat endpoint (OTS-2044 / OTS-2046).

Same cells, same seeds, same prompt TEXT for every model; the model's own tokenizer decides the token counts, and
every cell records the server-reported prompt_tokens / completion_tokens so a rate is always tokens it measured.
Standard library only. Reuses bench/evict_replay.py (PromptSynthesizer, trace loader) and the real-traffic trace
bench/traces/qwen38-real-20261204T1800Z.json (OTS-905 / OTS-1054 agent shape: 130 turns, 14 conversations,
prompt p50 41k / p95 85k / max 90k tokens, reply p50 407 / p95 4285). Image cell follows OTS-781 / check772.py
(four 2048x2048 PNGs in one request). No /stats or TensorFold-only endpoint is used, so it runs against Muse too.

Cells (--cells, default all):
  decode   tok/s at C1,C2,C4,C8: per stream and aggregate; fixed prompt, fixed max_tokens, N reps per C.
  prefill  cold prompt of ~4K, 32K, 128K (Qwen-token-calibrated text), max_tokens 1: TTFT and prompt_tokens/TTFT.
  agent    trace replay (closed loop, --agent-concurrency workers, dependency-ordered, trace reply lengths capped
           by --agent-reply-cap), repeated with fresh seeds until --agent-seconds elapse: TTFT p50/p95, latency.
  image    TTFT of one request with four 2048x2048 images (skips cleanly if the endpoint refuses images).
  startup  --launch-cmd + --health-url: seconds from launch to the first 200 on health. Else "not measured".
Memory (always, if sampling works): MemAvailable min, engine RSS max, sampled every --mem-interval s, per cell.
  --mem-ssh HOST samples the box the engine runs on (default: local /proc).

  ots2044_bench.py --endpoint http://HOST:PORT/v1 --api-key K --model NAME --out DIR [--quick] [--estimate]
Output: DIR/results.json and DIR/results.md.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import http.client
import json
import os
import platform
import random
import re
import statistics
import struct
import subprocess
import sys
import threading
import time
import urllib.parse
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
sys.path.insert(0, BENCH)
import evict_replay as er  # noqa: E402  (PromptSynthesizer, load_trace)
import evict_oversubscribe as eo  # noqa: E402  (WORDS)

DEFAULT_TRACE = os.path.join(BENCH, "traces", "qwen38-real-20261204T1800Z.json")
TOK_PER_LINE = 21.8  # Qwen3.8 tokens per synthetic line (evict_oversubscribe.filler); same TEXT for both models
SEED = 2044


# ---------------------------------------------------------------- http streaming client
class Endpoint:
    def __init__(self, url: str, api_key: str, model: str, temperature: float, thinking: str, timeout: float):
        u = urllib.parse.urlparse(url.rstrip("/"))
        if u.scheme not in ("http", "https"):
            raise SystemExit(f"--endpoint must be http(s)://host:port[/v1], got {url}")
        self.scheme, self.host, self.port = u.scheme, u.hostname, u.port or (443 if u.scheme == "https" else 80)
        path = u.path.rstrip("/")
        self.root = path[:-3] if path.endswith("/v1") else path  # base without /v1
        self.api_key, self.model, self.temperature, self.thinking, self.timeout = api_key, model, temperature, thinking, timeout

    def conn(self, timeout=None):
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=timeout or self.timeout)

    def headers(self):
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = "Bearer " + self.api_key
        return h

    def get(self, path: str, timeout=10):
        c = self.conn(timeout)
        try:
            c.request("GET", self.root + path, headers=self.headers())
            r = c.getresponse()
            return r.status, r.read()
        finally:
            c.close()

    def chat(self, messages, max_tokens: int) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "stream": True,
                "temperature": self.temperature, "stream_options": {"include_usage": True}}
        if self.thinking in ("on", "off"):
            body["chat_template_kwargs"] = {"enable_thinking": self.thinking == "on"}
        t0 = time.perf_counter()
        first = None
        usage, chunks, status, err = {}, 0, None, None
        c = self.conn()
        try:
            c.request("POST", self.root + "/v1/chat/completions", body=json.dumps(body), headers=self.headers())
            r = c.getresponse()
            status = r.status
            if status != 200:
                err = r.read(2000).decode("utf-8", "replace")
            else:
                for raw in r:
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
                    for ch in obj.get("choices") or []:
                        d = ch.get("delta") or {}
                        txt = d.get("content") or d.get("reasoning_content") or d.get("reasoning") or ""
                        if d.get("tool_calls"):
                            txt = txt or "\x00"
                        if txt:
                            chunks += 1
                            if first is None:
                                first = time.perf_counter()
        except Exception as exc:  # noqa: BLE001 - recorded, never raised: a cell reports its errors
            err = f"{type(exc).__name__}: {exc}"
        finally:
            c.close()
        end = time.perf_counter()
        ctoks = usage.get("completion_tokens")
        dec = None
        if first is not None and ctoks and ctoks > 1 and end > first:
            dec = (ctoks - 1) / (end - first)
        return {"status": status, "error": err, "ttft_s": (first - t0) if first else None, "elapsed_s": end - t0,
                "prompt_tokens": usage.get("prompt_tokens"), "completion_tokens": ctoks,
                "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens"),
                "decode_tps": dec, "chunks": chunks, "t_first": first, "t_end": end, "t_start": t0}


# ---------------------------------------------------------------- stats helpers
def pct(vals, q):
    v = sorted(x for x in vals if x is not None)
    if not v:
        return None
    k = (len(v) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)


def med(vals):
    v = [x for x in vals if x is not None]
    return statistics.median(v) if v else None


def r(x, n=2):
    return None if x is None else round(x, n)


def text_for(tokens: int, label: str) -> str:
    """Cold prompt of ~tokens Qwen tokens; the salt line is unique per (seed,label) so nothing is cached."""
    return eo.prompt_for(SEED, 0, label, tokens)


# ---------------------------------------------------------------- memory sampler
class MemSampler(threading.Thread):
    """MemAvailable (kB) and engine RSS (kB) every interval, local or over ssh; one marker per cell."""

    def __init__(self, ssh: str | None, match: str, interval: float):
        super().__init__(daemon=True)
        self.ssh, self.match, self.interval = ssh, match, interval
        self.rows, self.stop_ev, self.ok, self.note = [], threading.Event(), False, ""

    def sample(self):
        script = ("grep -E '^(MemAvailable|MemTotal):' /proc/meminfo; "
                  f"echo RSS $(ps -eo rss=,args= | grep -E '{self.match}' | grep -v -E 'grep|ots2044_bench' "
                  "| awk '{s+=$1} END {print s+0}')")
        cmd = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", self.ssh, script] if self.ssh else ["bash", "-c", script]
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=20).stdout
        m = {}
        for ln in out.splitlines():
            p = ln.replace(":", "").split()
            if len(p) >= 2 and p[1].isdigit():
                m[p[0]] = int(p[1])
        return m

    def run(self):
        while not self.stop_ev.is_set():
            try:
                m = self.sample()
                if "MemAvailable" in m:
                    self.ok = True
                    self.rows.append((time.time(), m["MemAvailable"], m.get("RSS", 0), m.get("MemTotal", 0)))
            except Exception as exc:  # noqa: BLE001
                self.note = f"{type(exc).__name__}: {exc}"
            self.stop_ev.wait(self.interval)

    def window(self, t0, t1):
        rows = [x for x in self.rows if t0 <= x[0] <= t1]
        if not rows:  # a cell shorter than the interval: use the last sample before it ended
            rows = [x for x in self.rows if x[0] <= t1][-1:]
        if not rows:
            return {"samples": 0}
        return {"samples": len(rows), "mem_available_min_gib": r(min(x[1] for x in rows) / 2**20, 2),
                "mem_available_max_gib": r(max(x[1] for x in rows) / 2**20, 2),
                "engine_rss_max_gib": r(max(x[2] for x in rows) / 2**20, 2),
                "mem_total_gib": r(rows[0][3] / 2**20, 1)}


# ---------------------------------------------------------------- cells
def cell_decode(ep: Endpoint, a) -> dict:
    prompt = ("Count upward from 1, one number per line, each followed by a short different fact about that number. "
              "Do not stop, do not summarise, do not add any preface.")
    out = {"prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()[:16], "max_tokens": a.decode_tokens,
           "reps": a.decode_reps, "levels": {}}
    for conc in a.concurrency:
        reps = []
        for rep in range(a.decode_reps):
            res = [None] * conc

            def one(i):
                p = f"{prompt}\n(stream {i} rep {rep} salt {SEED:x}-{conc}-{i}-{rep})"
                res[i] = ep.chat([{"role": "user", "content": p}], a.decode_tokens)

            ths = [threading.Thread(target=one, args=(i,)) for i in range(conc)]
            t0 = time.perf_counter()
            for t in ths:
                t.start()
            for t in ths:
                t.join()
            wall = time.perf_counter() - t0
            ok = [x for x in res if x and x["status"] == 200 and x["decode_tps"]]
            # aggregate = all completion tokens / the span first-token-of-any .. last-token-of-all
            span = None
            if ok:
                span = max(x["t_end"] for x in ok) - min(x["t_first"] for x in ok)
            reps.append({"streams_ok": len(ok), "wall_s": r(wall),
                         "per_stream_tps": [r(x["decode_tps"], 1) for x in ok],
                         "per_stream_mean_tps": r(statistics.mean(x["decode_tps"] for x in ok), 2) if ok else None,
                         "aggregate_tps": r(sum(x["completion_tokens"] for x in ok) / span, 2) if span else None,
                         "completion_tokens": [x["completion_tokens"] for x in ok],
                         "ttft_s": [r(x["ttft_s"], 3) for x in ok],
                         "errors": [x["error"] for x in res if x and x["error"]][:3]})
        out["levels"][f"C{conc}"] = {
            "reps": reps,
            "per_stream_tps_median": r(med([x["per_stream_mean_tps"] for x in reps]), 2),
            "aggregate_tps_median": r(med([x["aggregate_tps"] for x in reps]), 2)}
    return out


def cell_prefill(ep: Endpoint, a) -> dict:
    out = {"sizes": {}}
    for label in a.prefill_sizes:
        tok = int(label.rstrip("kK")) * 1024 if label[-1] in "kK" else int(label)
        rows = []
        for rep in range(a.prefill_reps):
            res = ep.chat([{"role": "user", "content": text_for(tok, f"prefill-{label}-{rep}") +
                            "\n\nReply with the single word: ok"}], 1)
            pt, tt = res["prompt_tokens"], res["ttft_s"]
            rows.append({"prompt_tokens": pt, "ttft_s": r(tt, 3), "prefill_tps": r(pt / tt, 1) if pt and tt else None,
                         "cached_tokens": res["cached_tokens"], "status": res["status"], "error": res["error"]})
        out["sizes"][label] = {"reps": rows, "prefill_tps_median": r(med([x["prefill_tps"] for x in rows]), 1),
                               "ttft_s_median": r(med([x["ttft_s"] for x in rows]), 3)}
    return out


def cell_agent(ep: Endpoint, a) -> dict:
    doc, sha = er.load_trace(a.trace)
    turns = doc["turns"]
    by_seq = {int(t["seq"]): t for t in turns}
    deadline = time.perf_counter() + a.agent_seconds
    rows, lock = [], threading.Lock()
    passno = 0
    while time.perf_counter() < deadline:
        synth = er.PromptSynthesizer(SEED + passno, turns)
        done = {int(t["seq"]): threading.Event() for t in turns}
        queue = list(turns)
        qlock = threading.Lock()

        def worker():
            while time.perf_counter() < deadline:
                with qlock:
                    if not queue:
                        return
                    t = queue.pop(0)
                seq = int(t["seq"])
                par = t.get("resume_parent_seq")
                if par is not None and int(par) in done:
                    while not done[int(par)].wait(1.0):
                        if time.perf_counter() > deadline + 600:
                            break
                prompt = synth.prompt_for_turn(t, by_seq)
                mt = max(1, min(int(t["reply_tokens"]), a.agent_reply_cap))
                res = ep.chat([{"role": "user", "content": prompt}], mt)
                with lock:
                    rows.append({"pass": passno, "seq": seq, "want_prompt_tokens": t["prompt_tokens"],
                                 "max_tokens": mt, **{k: res[k] for k in
                                 ("status", "error", "ttft_s", "elapsed_s", "prompt_tokens", "completion_tokens",
                                  "cached_tokens", "decode_tps")}})
                done[seq].set()

        ths = [threading.Thread(target=worker) for _ in range(a.agent_concurrency)]
        for t in ths:
            t.start()
        for t in ths:
            t.join()
        passno += 1
    ok = [x for x in rows if x["status"] == 200 and x["ttft_s"] is not None]
    band = {}
    for lo, hi, nm in ((0, 16000, "<16k"), (16000, 48000, "16-48k"), (48000, 80000, "48-80k"), (80000, 10**9, ">=80k")):
        b = [x for x in ok if lo <= (x["prompt_tokens"] or 0) < hi]
        band[nm] = {"n": len(b), "ttft_p50": r(pct([x["ttft_s"] for x in b], .5), 2),
                    "ttft_p95": r(pct([x["ttft_s"] for x in b], .95), 2),
                    "elapsed_p50": r(pct([x["elapsed_s"] for x in b], .5), 2),
                    "elapsed_p95": r(pct([x["elapsed_s"] for x in b], .95), 2)}
    return {"trace": os.path.basename(a.trace), "trace_sha256": sha, "concurrency": a.agent_concurrency,
            "reply_cap": a.agent_reply_cap, "seconds_asked": a.agent_seconds, "passes_started": passno,
            "requests": len(rows), "ok": len(ok), "errors": [x["error"] for x in rows if x["error"]][:5],
            "ttft_p50": r(pct([x["ttft_s"] for x in ok], .5), 2), "ttft_p95": r(pct([x["ttft_s"] for x in ok], .95), 2),
            "elapsed_p50": r(pct([x["elapsed_s"] for x in ok], .5), 2),
            "elapsed_p95": r(pct([x["elapsed_s"] for x in ok], .95), 2),
            "decode_tps_p50": r(pct([x["decode_tps"] for x in ok], .5), 1),
            "completion_tokens_total": sum(x["completion_tokens"] or 0 for x in ok), "by_prompt_band": band,
            "rows": rows}


def png(side: int, seed: int) -> bytes:
    rnd = random.Random(seed)
    row = bytes(rnd.getrandbits(8) for _ in range(side * 3 // 64 + 3)) * 64  # repeating rows compress to a few KB
    row = (row * 2)[: side * 3]
    raw = b"".join(b"\x00" + row for _ in range(side))

    def chunk(tag, data):
        c = struct.pack(">I", len(data)) + tag + data
        return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 8, 2, 0, 0, 0)) +
            chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def cell_image(ep: Endpoint, a) -> dict:
    rows = []
    for rep in range(a.image_reps):
        # Every rep is cold: its own salt line first (no shared text prefix) and its own four images (no image or
        # encoder cache hit on a repeated picture), so the median never mixes a cold TTFT with a warm one.
        parts = [{"type": "text", "text": f"(image rep {rep} salt {SEED:x}-img-{rep}) Four images follow. "
                  "Answer with one word: are any two of them identical?"}]
        for i in range(4):
            b64 = base64.b64encode(png(2048, 100 + 10 * rep + i)).decode()
            parts.append({"type": "image_url", "image_url": {"url": "data:image/png;base64," + b64}})
        res = ep.chat([{"role": "user", "content": parts}], 8)
        if res["status"] and 400 <= res["status"] < 500:
            return {"skipped": True, "note": f"endpoint refused the image request (HTTP {res['status']}): "
                    f"{(res['error'] or '')[:200]}", "reps_before_refusal": rows}
        rows.append({k: res[k] for k in ("status", "error", "ttft_s", "elapsed_s", "prompt_tokens", "cached_tokens")})
    ttfts = [x["ttft_s"] for x in rows if x["ttft_s"]]
    return {"skipped": False, "images": "4x 2048x2048 PNG", "reps": rows, "ttft_s_median": r(med(ttfts), 2),
            "note": "OTS-781 shape; the Qwen engine needs --vision-image-tokens 16384 to read all four at full size, "
                    "Muse tokenises images its own way: compare prompt_tokens, not just seconds."}


def cell_startup(a) -> dict:
    if not (a.launch_cmd and a.health_url):
        return {"measured": False, "note": "no --launch-cmd/--health-url: engine already up; the window driver "
                "must pass both to measure launch -> first 200"}
    t0 = time.perf_counter()
    subprocess.Popen(["bash", "-c", a.launch_cmd], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                     start_new_session=True)
    deadline = t0 + a.startup_timeout
    while time.perf_counter() < deadline:
        try:
            u = urllib.parse.urlparse(a.health_url)
            c = http.client.HTTPConnection(u.hostname, u.port or 80, timeout=3)
            c.request("GET", u.path or "/")
            code = c.getresponse().status
            c.close()
            if code == 200:
                return {"measured": True, "seconds": r(time.perf_counter() - t0, 1), "health_url": a.health_url}
        except Exception:  # noqa: BLE001
            pass
        time.sleep(0.5)
    return {"measured": True, "seconds": None, "error": f"no 200 within {a.startup_timeout}s"}


def estimate(a) -> dict:
    """Wall-clock budget per cell, upper-bound-ish. decode assumes >=10 tok/s per stream floor; prefill assumes
    >=1000 tok/s; agent and startup are fixed budgets. Refined by the first real run (cell durations are recorded)."""
    est = {}
    if "decode" in a.cells:
        est["decode"] = sum(a.decode_reps * (a.decode_tokens / 10.0 + 5) for _ in a.concurrency)
    if "prefill" in a.cells:
        est["prefill"] = sum(a.prefill_reps * (int(s.rstrip("kK")) * 1024 / 1000.0 + 5) for s in a.prefill_sizes)
    if "agent" in a.cells:
        est["agent"] = a.agent_seconds + 180  # in-flight turns finish after the deadline
    if "image" in a.cells:
        est["image"] = a.image_reps * 90 + 20
    if "startup" in a.cells:
        est["startup"] = a.startup_timeout if a.launch_cmd else 0
    est["total_s"] = round(sum(est.values()))
    return est


def partial_failures(cells: dict) -> list:
    """Requests that failed inside a cell that otherwise completed. Any of these makes rc 1, so a window driver
    never reads a median built from fewer requests than it asked for as a clean result."""
    out = []
    for k, v in (cells.get("decode") or {}).get("levels", {}).items():
        for i, rep in enumerate(v["reps"]):
            want = int(k[1:])
            if rep["streams_ok"] < want:
                out.append(f"decode {k} rep {i}: {rep['streams_ok']}/{want} streams ok {rep['errors'][:1]}")
    for k, v in (cells.get("prefill") or {}).get("sizes", {}).items():
        for i, row in enumerate(v["reps"]):
            if row["status"] != 200 or row["ttft_s"] is None:
                out.append(f"prefill {k} rep {i}: HTTP {row['status']} {(row['error'] or '')[:120]}")
    g = cells.get("agent") or {}
    if g.get("requests") and g["ok"] < g["requests"]:
        out.append(f"agent: {g['requests'] - g['ok']}/{g['requests']} requests failed {g['errors'][:1]}")
    g = cells.get("image") or {}
    for i, row in enumerate(g.get("reps") or []):
        if row["status"] != 200 or row["ttft_s"] is None:
            out.append(f"image rep {i}: HTTP {row['status']} {(row['error'] or '')[:120]}")
    return out


# ---------------------------------------------------------------- report
def markdown(res: dict) -> str:
    L = [f"# ots2044 bench: {res['meta']['model']} @ {res['meta']['endpoint']}", "",
         f"- started {res['meta']['started']}, harness sha256 `{res['meta']['harness_sha256'][:12]}`, "
         f"temperature {res['meta']['temperature']}, thinking `{res['meta']['thinking']}`, seed {SEED}",
         f"- total wall {res['meta'].get('wall_s')} s", ""]
    c = res["cells"]
    if "decode" in c:
        L += ["## Decode (tok/s; fixed prompt, max_tokens %s)" % c["decode"]["max_tokens"], "",
              "| C | per-stream tok/s (median of reps) | aggregate tok/s (median) | streams ok |", "|---|---|---|---|"]
        for k, v in c["decode"]["levels"].items():
            L.append(f"| {k} | {v['per_stream_tps_median']} | {v['aggregate_tps_median']} | "
                     f"{[x['streams_ok'] for x in v['reps']]} |")
        L.append("")
    if "prefill" in c:
        L += ["## Prefill (cold prompt, max_tokens 1)", "", "| size | prompt tokens | TTFT s (median) | prefill tok/s (median) |",
              "|---|---|---|---|"]
        for k, v in c["prefill"]["sizes"].items():
            L.append(f"| {k} | {v['reps'][0]['prompt_tokens']} | {v['ttft_s_median']} | {v['prefill_tps_median']} |")
        L.append("")
    if "agent" in c:
        g = c["agent"]
        L += [f"## Agent-shaped trace ({g['trace']}, concurrency {g['concurrency']}, {g['requests']} requests, "
              f"{g['passes_started']} pass(es), {g['seconds_asked']} s)", "",
              f"TTFT p50 {g['ttft_p50']} s, p95 {g['ttft_p95']} s; request latency p50 {g['elapsed_p50']} s, "
              f"p95 {g['elapsed_p95']} s; decode p50 {g['decode_tps_p50']} tok/s; errors {len(g['errors'])}", "",
              "| prompt band | n | TTFT p50 | TTFT p95 | latency p50 | latency p95 |", "|---|---|---|---|---|---|"]
        for k, v in g["by_prompt_band"].items():
            L.append(f"| {k} | {v['n']} | {v['ttft_p50']} | {v['ttft_p95']} | {v['elapsed_p50']} | {v['elapsed_p95']} |")
        L.append("")
    if "image" in c:
        g = c["image"]
        L += ["## Image TTFT (OTS-781: four 2048x2048)", "",
              g["note"] if g.get("skipped") else f"TTFT median {g['ttft_s_median']} s, prompt_tokens "
              f"{[x['prompt_tokens'] for x in g['reps']]}, cached_tokens {[x['cached_tokens'] for x in g['reps']]}. "
              f"{g['note']}", ""]
    if "startup" in c:
        g = c["startup"]
        L += ["## Startup", "", f"{g['seconds']} s launch -> first 200" if g.get("measured") and g.get("seconds")
              else g.get("note") or g.get("error"), ""]
    pf = res["meta"].get("partial_failures") or []
    L += ["## Partial failures", "", "none" if not pf else "\n".join(f"- {x}" for x in pf), ""]
    L += ["## Memory (per cell)", "", "| cell | samples | MemAvailable min GiB | engine RSS max GiB | cell s |", "|---|---|---|---|---|"]
    for k, v in res["memory"].items():
        L.append(f"| {k} | {v.get('samples')} | {v.get('mem_available_min_gib')} | {v.get('engine_rss_max_gib')} | {v.get('cell_s')} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--endpoint", required=True, help="http://host:port[/v1]")
    ap.add_argument("--api-key", default=os.environ.get("BENCH_API_KEY", ""))
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--cells", default="startup,decode,prefill,agent,image")
    ap.add_argument("--quick", action="store_true", help="dry-run: C1 decode + 4K prefill only (< 2 min)")
    ap.add_argument("--estimate", action="store_true", help="print the per-cell wall-clock estimate and exit")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--thinking", choices=("off", "on", "default"), default="off",
                    help="chat_template_kwargs.enable_thinking; 'default' sends nothing (record what the server does)")
    ap.add_argument("--concurrency", default="1,2,4,8")
    ap.add_argument("--decode-tokens", type=int, default=512)
    ap.add_argument("--decode-reps", type=int, default=3)
    ap.add_argument("--prefill-sizes", default="4k,32k,128k")
    ap.add_argument("--prefill-reps", type=int, default=2)
    ap.add_argument("--trace", default=DEFAULT_TRACE)
    ap.add_argument("--agent-seconds", type=float, default=900, help="at least 15 min for the real run")
    ap.add_argument("--agent-concurrency", type=int, default=6)
    ap.add_argument("--agent-reply-cap", type=int, default=4096, help="max_tokens cap for trace reply lengths")
    ap.add_argument("--image-reps", type=int, default=2)
    ap.add_argument("--launch-cmd", help="command that starts the engine (startup cell)")
    ap.add_argument("--health-url", help="e.g. http://127.0.0.1:8080/health")
    ap.add_argument("--startup-timeout", type=float, default=600)
    ap.add_argument("--mem-ssh", help="ssh host running the engine (default: local /proc)")
    ap.add_argument("--engine-match", default="tensorfold|muse|llama|vllm", help="ps args regex for engine RSS")
    ap.add_argument("--mem-interval", type=float, default=5.0)
    ap.add_argument("--timeout", type=float, default=3600)
    a = ap.parse_args(argv)

    a.cells = [c for c in a.cells.split(",") if c]
    a.concurrency = [int(x) for x in a.concurrency.split(",")]
    a.prefill_sizes = a.prefill_sizes.split(",")
    if a.quick:
        a.cells = [c for c in a.cells if c in ("decode", "prefill")]
        a.concurrency, a.prefill_sizes, a.decode_reps, a.prefill_reps, a.decode_tokens = [1], ["4k"], 1, 1, 256
    bad = [c for c in a.cells if c not in ("startup", "decode", "prefill", "agent", "image")]
    if bad:
        raise SystemExit(f"unknown cells {bad}")
    est = estimate(a)
    if a.estimate:
        print(json.dumps(est, indent=2))
        return 0
    os.makedirs(a.out, exist_ok=True)
    ep = Endpoint(a.endpoint, a.api_key, a.model, a.temperature, a.thinking if a.thinking != "default" else "", a.timeout)

    t_start = time.time()
    res = {"meta": {"endpoint": a.endpoint, "model": a.model, "temperature": a.temperature, "thinking": a.thinking,
                    "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
                    "seed": SEED, "estimate_s": est, "quick": a.quick,
                    "harness_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest(),
                    "args": {k: v for k, v in vars(a).items() if k != "api_key"}},
           "cells": {}, "memory": {}}
    sampler = MemSampler(a.mem_ssh, a.engine_match, a.mem_interval)
    sampler.start()
    runners = {"decode": cell_decode, "prefill": cell_prefill, "agent": cell_agent, "image": cell_image}
    fail = 0
    for cell in a.cells:
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] cell {cell} ...", flush=True)
        try:
            if cell == "startup":
                res["cells"][cell] = cell_startup(a)
            else:
                # health/model check before the first non-startup cell
                st, _ = ep.get("/v1/models")
                if st not in (200, 404):  # some servers do not list models
                    raise RuntimeError(f"GET /v1/models -> HTTP {st}")
                res["cells"][cell] = runners[cell](ep, a)
        except Exception as exc:  # noqa: BLE001
            res["cells"][cell] = {"error": f"{type(exc).__name__}: {exc}"}
            fail += 1
        t1 = time.time()
        mem = sampler.window(t0, t1)
        mem["cell_s"] = r(t1 - t0, 1)
        res["memory"][cell] = mem
        print(f"[{time.strftime('%H:%M:%S')}] cell {cell} done in {t1 - t0:.1f}s", flush=True)
    sampler.stop_ev.set()
    res["meta"]["partial_failures"] = partial_failures(res["cells"])
    res["meta"]["wall_s"] = r(time.time() - t_start, 1)
    res["meta"]["memory_sampling"] = "ok" if sampler.ok else f"no samples ({sampler.note or 'ssh/local failed'})"
    # agent rows are bulky: keep them in results.json only
    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump(res, f, indent=1)
    with open(os.path.join(a.out, "results.md"), "w") as f:
        f.write(markdown(res))
    print(markdown(res))
    errs = [k for k, v in res["cells"].items() if "error" in v and v.get("error")]
    partial = partial_failures(res["cells"])
    if partial:
        print("PARTIAL FAILURES (rc 1): " + "; ".join(partial), flush=True)
    return 1 if (fail or errs or partial) else 0


if __name__ == "__main__":
    sys.exit(main())

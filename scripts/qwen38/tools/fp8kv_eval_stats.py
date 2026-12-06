#!/usr/bin/env python3
"""Pre-registered decision for docs/FP8-KV-QUALITY-EVAL.md (OTS-561).

Rows per arm (JSONL): {"id","stratum","correct":0|1,"finish":"stop|length|...","ntok":int,
                       optional "reply_sha":str, optional "error":str}
Usage:
  fp8kv_eval_stats.py --manifest manifest.jsonl --p8 P8.jsonl --m8 M8.jsonl --mb Mb.jsonl [--pb Pb.jsonl]
                      [--m8-rerun M8_rerun.jsonl] [--margin 3.0] [--alpha 0.025]
  fp8kv_eval_stats.py --selftest
Prints the criteria and one verdict word: PASS | FAIL | INCONCLUSIVE | INVALID.
Exit codes: PASS 0, FAIL 10, INCONCLUSIVE 20, INVALID 2.
Rows with an "error" (transport/HTTP failure, never a wrong answer) are dropped from every arm
(pair-intersection); more than 2% of items dropped => INVALID.
"""
import argparse, json, math, random, sys
from math import comb
from statistics import NormalDist

EXIT = {"PASS": 0, "FAIL": 10, "INCONCLUSIVE": 20, "INVALID": 2}
STRATUM_ALPHA = 0.0125  # Bonferroni over 4 strata at 0.05


def load(p):
    out = {}
    for line in open(p):
        line = line.strip()
        if line:
            r = json.loads(line)
            out[r["id"]] = r
    return out


def stats(d, alpha):
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    z = NormalDist().inv_cdf(1 - alpha)
    return n, 100 * mean, 100 * se, 100 * (mean - z * se)


def mcnemar_loss_p(d):
    """Exact one-sided p that A loses: P(X >= c), X~Bin(b+c,.5); b = A right/B wrong, c = A wrong/B right."""
    b = sum(1 for x in d if x == 1)
    c = sum(1 for x in d if x == -1)
    m = b + c
    return b, c, (1.0 if m == 0 else sum(comb(m, k) for k in range(c, m + 1)) / 2 ** m)


def diffs(a, b, ids):
    return [a[i]["correct"] - b[i]["correct"] for i in ids]


MIN_PREFIX = 600


def load_manifest(p):
    return [r["id"] for r in map(json.loads, (l for l in open(p) if l.strip()))]


def common_prefix(arms, order):
    """Walk manifest order. An id absent from EVERY gated arm was never sent (e.g. the long-30k items
    dropped after a probe rejection) and is skipped. The first id present in some gated arm but absent
    from another is where a timeboxed arm stopped: evaluation ends there. Returns (ids, stopped_at)."""
    ids = []
    for k, i in enumerate(order):
        have = [i in arms[a] for a in ("P8", "M8", "Mb")]
        if not any(have):
            continue
        if not all(have):
            return ids, k
        ids.append(i)
    return ids, None


def decide(arms, margin=3.0, alpha=0.025, rerun=None, verbose=False, order=None):
    """arms: dict P8, M8, Mb (+Pb optional) of id->row; order: manifest id order.
    Returns (verdict, reasons)."""
    log = print if verbose else (lambda *_: None)
    if order is None:
        order = sorted(set(arms["P8"]) | set(arms["M8"]) | set(arms["Mb"]))
    pre, stopped = common_prefix(arms, order)
    log(f"common completed prefix: {len(pre)} items" + (f" (an arm stopped at manifest index {stopped})" if stopped is not None else ""))
    bad = {i for i in pre if any(arms[a][i].get("error") for a in ("P8", "M8", "Mb"))}
    ids = [i for i in pre if i not in bad]
    if not ids or len(bad) > 0.02 * len(pre):
        return "INVALID", [f"{len(bad)} of {len(pre)} items errored inside the common prefix"]
    if len(pre) < MIN_PREFIX:
        return "INCONCLUSIVE", [f"common prefix {len(pre)} < {MIN_PREFIX}"]
    P8, M8, Mb = arms["P8"], arms["M8"], arms["Mb"]
    fails, incs = [], []
    if bad:
        log(f"dropped {len(bad)} errored items from every arm")

    # H1 and H2 (overall)
    for name, base in (("H1 M8-P8", P8), ("H2 M8-Mb", Mb)):
        n, diff, se, lo = stats(diffs(M8, base, ids), alpha)
        log(f"{name}: n={n} diff={diff:+.2f}pp se={se:.2f} lower={lo:+.2f}pp")
        if diff <= -margin:
            fails.append(f"{name} point {diff:+.2f}pp <= -{margin}")
        elif lo <= -margin:
            incs.append(f"{name} lower {lo:+.2f}pp <= -{margin}")

    # strata: M8 vs P8 only, Bonferroni, FAIL needs the stratum point estimate <= -margin as well
    for s in sorted({M8[i]["stratum"] for i in ids}):
        ds = [M8[i]["correct"] - P8[i]["correct"] for i in ids if M8[i]["stratum"] == s]
        _, diff, _, lo = stats(ds, alpha)
        b, c, p = mcnemar_loss_p(ds)
        log(f"  stratum {s:5s} n={len(ds)} diff={diff:+.2f}pp wins={b} losses={c} p={p:.4f}")
        if p < STRATUM_ALPHA:
            (fails if diff <= -margin else incs).append(f"stratum {s} p={p:.4f} diff={diff:+.2f}pp")

    # degenerate-output guard, M8 vs P8
    n = len(ids)
    la = 100 * sum(M8[i]["finish"] == "length" for i in ids) / n
    lb = 100 * sum(P8[i]["finish"] == "length" for i in ids) / n
    ta, tb = sum(M8[i]["ntok"] for i in ids), sum(P8[i]["ntok"] for i in ids)
    ratio = ta / tb if tb else float("inf")
    log(f"length guard: hit-length M8={la:.1f}% P8={lb:.1f}% token ratio M8/P8={ratio:.3f}")
    if (la - lb) > 2.0 or not (0.90 <= ratio <= 1.10):
        fails.append(f"FAIL-LENGTH hit-length {la:.1f}/{lb:.1f}% ratio {ratio:.3f}")

    # determinism control: correctness flips, gated vs cross-arm discordance on the same items
    if rerun is not None:
        rid = [i for i in rerun if i in M8 and i in P8 and not rerun[i].get("error")]
        flips = sum(rerun[i]["correct"] != M8[i]["correct"] for i in rid)
        byte = sum(rerun[i].get("reply_sha") != M8[i].get("reply_sha") for i in rid)
        cross = sum(M8[i]["correct"] != P8[i]["correct"] for i in rid)
        log(f"determinism: n={len(rid)} byte-diff={byte} correctness-flips={flips} M8-vs-P8 discordant={cross}")
        if flips > cross:
            incs.append(f"determinism correctness flips {flips} > M8-P8 discordance {cross}")
    if "Pb" in arms:
        pid = [i for i in ids if i in arms["Pb"] and not arms["Pb"][i].get("error")]
        if pid:
            _, diff, _, lo = stats(diffs(P8, arms["Pb"], pid), alpha)
            log(f"info Pb: n={len(pid)} P8-Pb diff={diff:+.2f}pp lower={lo:+.2f}pp (not gated)")
        else:
            log("info Pb: no shared items, skipped")

    if fails:
        return "FAIL", fails + incs
    if incs:
        return "INCONCLUSIVE", incs
    return "PASS", []


def selftest():
    S = [("math", 300, .90), ("code", 300, .80), ("chat", 200, .75), ("long", 100, .60)]

    def sim(rng, flip, scale=1.0, loss=None, both=True, ntok=200, hit_extra=0.0):
        """Per item a shared latent correctness; each arm redraws with prob `flip` (near-tie noise).
        loss={stratum: pp} removes that share of M8's correct items (a real quality loss)."""
        arms = {k: {} for k in ("P8", "M8", "Mb")}
        k = 0
        for s, n, p in S:
            n = max(1, int(n * scale))
            for _ in range(n):
                i = f"i{k}"; k += 1
                base = rng.random() < p
                for a in arms:
                    x = (rng.random() < p) if ((a != "P8" or both) and rng.random() < flip) else base
                    if a == "M8" and loss and s in loss and x and rng.random() < loss[s]:
                        x = False
                    fin = "length" if (a == "M8" and rng.random() < hit_extra) else "stop"
                    arms[a][i] = {"id": i, "stratum": s, "correct": int(x), "finish": fin, "ntok": ntok}
        return arms

    def rate(n_trials, **kw):
        rng = random.Random(561)
        c = {"PASS": 0, "FAIL": 0, "INCONCLUSIVE": 0, "INVALID": 0}
        for _ in range(n_trials):
            c[decide(sim(rng, **kw))[0]] += 1
        return {k: v / n_trials for k, v in c.items()}

    t = 300
    r1 = rate(t, flip=0.16, both=False); print("null, only M8 perturbed  ", r1)
    r2 = rate(t, flip=0.16, both=True);  print("null, both arms perturbed", r2)
    r3 = rate(t, flip=0.16, scale=0.2);   print("null, N=180 (small)      ", r3)
    r4 = rate(t, flip=0.16, loss={"long": 0.25}); print("25% loss in long only   ", r4)
    r5 = rate(t, flip=0.16, loss={s: 0.114 for s, _, _ in S}); print("8pp loss everywhere     ", r5)
    r6 = rate(t, flip=0.16, hit_extra=0.05); print("M8 hits length +5pp     ", r6)
    assert r2["PASS"] >= 0.6 and r1["PASS"] >= r2["PASS"] - 0.05
    assert r1["FAIL"] + r2["FAIL"] <= 0.06, "false FAIL under null too high"
    assert r3["INCONCLUSIVE"] > r3["PASS"], "small N must mostly be INCONCLUSIVE"
    assert r4["FAIL"] >= 0.7 and r4["PASS"] <= 0.10 and r5["FAIL"] >= 0.99 and r6["FAIL"] >= 0.99
    # single-case checks of the stated reasons
    rng = random.Random(7)
    v, why = decide(sim(rng, 0.16, loss={"long": 0.5}, both=False))
    assert v == "FAIL" and any("stratum long" in w for w in why), (v, why)
    v, why = decide(sim(rng, 0.16, hit_extra=0.08))
    assert v == "FAIL" and any("FAIL-LENGTH" in w for w in why), (v, why)
    arms = sim(rng, 0.16)
    arms["M8"]["i0"]["error"] = "HTTP 400"
    arms["M8"].update({f"i{k}": dict(arms["M8"][f"i{k}"], error="x") for k in range(1, 40)})
    assert decide(arms)[0] == "INVALID"
    # timebox: P8 stopped after 700 of 900 -> evaluated on the 700, not INVALID
    arms = sim(random.Random(11), 0.16, both=False)
    order = list(arms["P8"])
    cut = lambda k: {**arms, "P8": {i: arms["P8"][i] for i in order[:k]}}
    v, why = decide(cut(700), order=order)
    assert v != "INVALID" and len(common_prefix(cut(700), order)[0]) == 700, (v, why)
    v, why = decide(cut(500), order=order)
    assert v == "INCONCLUSIVE" and "prefix 500" in why[0], (v, why)
    # items never sent (absent from every arm) are skipped, not errors and not a stop
    drop = {a: {i: r for i, r in arms[a].items() if i not in set(order[300:350])} for a in arms}
    assert len(common_prefix(drop, order)[0]) == 850 and decide(drop, order=order)[0] != "INVALID"
    # Pb empty / disjoint is skipped, Pb error rows ignored
    for pb in ({}, {"zzz": {"id": "zzz", "correct": 1}}, {i: dict(r, error="x") for i, r in arms["P8"].items()}):
        assert decide({**arms, "Pb": pb}, order=order)[0] != "INVALID"
    # determinism gate, both ways
    rr_ok = {i: dict(arms["M8"][i], reply_sha="x") for i in order[:100]}
    for i in order[:100]:
        arms["M8"][i]["reply_sha"] = "y"  # bytes differ everywhere: must NOT gate
    assert decide(arms, rerun=rr_ok, order=order)[0] in ("PASS", "INCONCLUSIVE")
    assert "determinism" not in " ".join(decide(arms, rerun=rr_ok, order=order)[1])
    rr_bad = {i: dict(arms["M8"][i], correct=1 - arms["M8"][i]["correct"]) for i in order[:100]}
    v, why = decide(arms, rerun=rr_bad, order=order)
    assert v == "INCONCLUSIVE" and any("determinism" in w for w in why), (v, why)
    # a missing --manifest or arm is a usage error: exit 2, never 0
    import subprocess
    for argv in ([], ["--p8", "a", "--m8", "b", "--mb", "c"]):
        rc = subprocess.run([sys.executable, "-I", __file__, *argv], capture_output=True).returncode
        assert rc == 2, (argv, rc)
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for a in ("p8", "m8", "mb", "pb", "m8-rerun"):
        ap.add_argument("--" + a)
    ap.add_argument("--manifest", help="manifest.jsonl: the item order (required for a real run)")
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.025)
    ap.add_argument("--selftest", action="store_true")
    o = ap.parse_args()
    if o.selftest:
        selftest()
    elif o.p8 and o.m8 and o.mb and o.manifest:
        arms = {"P8": load(o.p8), "M8": load(o.m8), "Mb": load(o.mb)}
        if o.pb:
            arms["Pb"] = load(o.pb)
        v, why = decide(arms, o.margin, o.alpha, load(o.m8_rerun) if o.m8_rerun else None, verbose=True,
                         order=load_manifest(o.manifest))
        for w in why:
            print("  reason:", w)
        print("VERDICT", v)
        sys.exit(EXIT[v])
    else:
        ap.print_help(sys.stderr)
        sys.exit(2)

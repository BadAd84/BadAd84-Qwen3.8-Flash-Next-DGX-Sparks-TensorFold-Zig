#!/usr/bin/env python3
"""Pre-registered paired analysis for docs/FP8-KV-QUALITY-EVAL.md (OTS-561).

Input: one JSONL per arm, rows {"id","stratum","correct":0|1,"finish":"stop|length|...","ntok":int}.
Usage: fp8kv_eval_stats.py --test A.jsonl B.jsonl [--margin 3.0] [--alpha 0.025]
       fp8kv_eval_stats.py --selftest
Reports acc(A)-acc(B) in percentage points with a one-sided lower confidence bound
(paired Wald on the per-item difference, z = Phi^-1(1-alpha)) and the exact one-sided
McNemar p for a loss, overall and per stratum. VERDICT PASS iff lower bound > -margin.
"""
import argparse, json, math, random, sys
from statistics import NormalDist
from math import comb


def load(p):
    return {r["id"]: r for r in map(json.loads, open(p)) if r}


def paired(a, b):
    ids = sorted(set(a) & set(b))
    if set(a) != set(b):
        sys.exit(f"id sets differ: only-A {len(set(a)-set(b))} only-B {len(set(b)-set(a))}")
    d = [a[i]["correct"] - b[i]["correct"] for i in ids]
    return ids, d


def stats(d, alpha):
    n = len(d)
    mean = sum(d) / n
    var = sum((x - mean) ** 2 for x in d) / (n - 1) if n > 1 else 0.0
    se = math.sqrt(var / n)
    z = NormalDist().inv_cdf(1 - alpha)
    return n, 100 * mean, 100 * se, 100 * (mean - z * se)


def mcnemar_loss_p(d):
    """Exact one-sided p that A loses more than chance: P(X >= c), X~Bin(b+c, .5); c = A wrong/B right."""
    b = sum(1 for x in d if x == 1)
    c = sum(1 for x in d if x == -1)
    m = b + c
    if m == 0:
        return b, c, 1.0
    return b, c, sum(comb(m, k) for k in range(c, m + 1)) / 2 ** m


def run(a, b, margin, alpha):
    ids, d = paired(a, b)
    n, diff, se, lo = stats(d, alpha)
    bb, cc, p = mcnemar_loss_p(d)
    print(f"ALL n={n} diff={diff:+.2f}pp se={se:.2f} lower={lo:+.2f}pp wins={bb} losses={cc} mcnemar_loss_p={p:.4f}")
    ok = lo > -margin
    for s in sorted({a[i]["stratum"] for i in ids}):
        ds = [x for i, x in zip(ids, d) if a[i]["stratum"] == s]
        n_, diff_, se_, lo_ = stats(ds, alpha)
        b_, c_, p_ = mcnemar_loss_p(ds)
        flag = "FAIL-STRATUM" if p_ < 0.05 else ""
        ok = ok and not flag
        print(f"  {s:10s} n={n_} diff={diff_:+.2f}pp lower={lo_:+.2f}pp wins={b_} losses={c_} p={p_:.4f} {flag}")
    la = sum(a[i]["finish"] == "length" for i in ids) / n * 100
    lb = sum(b[i]["finish"] == "length" for i in ids) / n * 100
    ta = sum(a[i]["ntok"] for i in ids); tb = sum(b[i]["ntok"] for i in ids)
    lenfail = (la - lb) > 2.0 or not (0.9 <= ta / tb <= 1.1)
    print(f"  hit-length A={la:.1f}% B={lb:.1f}%  token-ratio A/B={ta/tb:.3f} {'FAIL-LENGTH' if lenfail else ''}")
    ok = ok and not lenfail
    print("VERDICT", "PASS" if ok else "FAIL-OR-INCONCLUSIVE", f"(margin {margin}pp, alpha {alpha})")
    return ok


def selftest():
    rng = random.Random(1)

    def mk(n, p, flip, shift=0.0):
        base = [rng.random() < p for _ in range(n)]
        # near-tie noise: `flip` of items re-drawn independently; `shift` = true quality loss
        other = [(rng.random() < p) if rng.random() < flip else x for x in base]
        other = [x and rng.random() >= shift for x in other]
        mk_r = lambda arr: {f"i{k}": {"id": f"i{k}", "stratum": ["math", "code", "chat", "long"][k % 4],
                                      "correct": int(x), "finish": "stop", "ntok": 200} for k, x in enumerate(arr)}
        return mk_r(base), mk_r(other)
    # 1) noise only (16% items redrawn -> byte flips, no quality loss): must PASS at N=900 most of the time
    passes = 0
    for _ in range(200):
        a, b = mk(900, 0.7, 0.16)
        ids, d = paired(b, a)
        passes += stats(d, 0.025)[3] > -3.0
    print(f"selftest noise-only pass rate {passes/200:.2f} (power; want >= 0.85)")
    assert passes / 200 >= 0.85
    # 2) real 8pp loss: must FAIL essentially always
    fails = 0
    for _ in range(200):
        a, b = mk(900, 0.7, 0.16, shift=0.114)  # ~8pp absolute at p=.7
        ids, d = paired(b, a)
        fails += stats(d, 0.025)[3] <= -3.0
    print(f"selftest 8pp-loss fail rate {fails/200:.2f} (want >= 0.99)")
    assert fails / 200 >= 0.99
    print("SELFTEST OK")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", nargs=2, metavar=("A_main_arm", "B_baseline_arm"))
    ap.add_argument("--margin", type=float, default=3.0)
    ap.add_argument("--alpha", type=float, default=0.025)
    ap.add_argument("--selftest", action="store_true")
    o = ap.parse_args()
    if o.selftest:
        selftest()
    elif o.test:
        sys.exit(0 if run(load(o.test[0]), load(o.test[1]), o.margin, o.alpha) else 1)
    else:
        ap.print_help()

#!/usr/bin/env python3
"""OTS-738 memory model — ports the production tree's own allocation formulas
(zig/src/families/flashnext/cuda_state.zig Buffers.layout/State, cuda_engine.zig seqBytes/ringBytes,
cuda_forward.zig Round.init) for the served checkpoint geometry (INT4-AutoRound, world=1, fp8 KV).
Values: hidden 2560, hc_streams 4, low 320, heads 24, kv_heads 2, head_dim 256, index_heads 4,
index_dim 128, index_budget 2048, index_ratio 4, nk 16, nv 48, conv 4, experts 512, top_k 5,
moe_width 640, ple_dim 2560, vocab 248320, 36 linear + 12 attention layers, MTP head, fp8 KV.
"""
import math

G = dict(hidden=2560, streams=4, low=320, heads=24, kv_heads=2, head_dim=256, index_heads=4,
         index_dim=128, index_budget=2048, index_ratio=4, nk=16, nv=48, conv_kernel=4, experts=512,
         top_k=5, moe_width=640, ple_dim=2560, heads_per_ngram=8, ngram_size=3, ple_kernel=4,
         head_n=248320, linear_layers=36, attention_layers=12, mtp=True, world=1, kv='fp8')

MAX_ROWS = 64
PREFILL_ROWS = 4096      # TF_FLASHNEXT_PREFILL_ROWS=4096
PREFILL_TAIL = 512
ATT_ROWS = 256
ENDS = 16
CAND = 32
GROW_STEP = 8192
RING_MIN_ROWS = 4096
DEPTH = 15               # TF_FLASHNEXT_DEPTH=15
CONTEXT = 262144
GRAN = 2 << 20           # VMM allocation granularity (2 MiB; confirm boot line on the box)

def up(x, g=GRAN): return -(-x // g) * g
def a256(x): return -(-x // 256) * 256
def alignf(x, s): return -(-x // s) * s
def cpow2(x): return 1 << (x - 1).bit_length()

def W(g): return g['streams'] * g['hidden']
def attn_width(g): return g['heads']*2*g['head_dim'] + 2*g['kv_heads']*g['head_dim'] + (g['index_heads']+1)*g['index_dim']
def gdn_conv(g): return 2*g['nk']*128 + g['nv']*128
def gdn_width(g): return gdn_conv(g) + g['nv']*128 + 2*g['nv']
def ple_heads(g): return (g['ngram_size']-1)*g['heads_per_ngram']
def ple_head_dim(g): return g['ple_dim'] // ple_heads(g)
def blocks(g, rows): return -(-rows // g['index_ratio'])
def nch(g, cap): return -(-min(cap, g['index_budget']+g['index_ratio']-1) // 512)
def qsa(g, cap): return cap > g['index_budget']
def slots(g): return max(g['top_k'], 0) + 1
def layers(g): return g['linear_layers'] + g['attention_layers']
def cache_layers(g): return g['attention_layers'] + int(g['mtp'])

def krow(g):
    return g['kv_heads']*(g['head_dim']+16) if g['kv'] == 'fp8' else g['kv_heads']*g['head_dim']*2
def vrow(g):
    return g['kv_heads']*g['head_dim'] if g['kv'] == 'fp8' else g['kv_heads']*g['head_dim']*2

def plan_bytes(pairs, experts):
    wide = pairs > 1024
    items = min(pairs, experts) + pairs // 16
    return [pairs*4, items*3*4, 2*4, (pairs if wide else 1)*4,
            ((pairs + 1023)//1024*experts if wide else 1)*4]

def buffers_bytes(g, rows, prefill=False, moe_prefill=None, capacity=CONTEXT+MAX_ROWS):
    R = rows
    D, hs = g['hidden'], g['streams']
    Wd = W(g)
    head_rows = ENDS if prefill else R
    att_r = min(R, ATT_ROWS) if prefill else R
    n = nch(g, capacity)
    ns = slots(g)
    pairs = R*ns
    plan = plan_bytes(pairs, g['experts']+1)
    mp = (moe_prefill if moe_prefill is not None else prefill)
    lin = 1 if prefill else g['linear_layers']
    two = g['world'] > 1
    nrow = R*ple_heads(g)
    idw = g['index_budget'] + g['index_ratio']
    sizes = [
        R*4, R*4, R*Wd*2, R*(D//256)*hs*4,
        R*Wd*2, R*(Wd//32)*4, R*(g['low']+hs)*2, R*g['low']*2,
        R*g['low']*2, R*(g['low']//32)*4, R*hs*2, R*hs*2,
        R*Wd*2, R*D*2, R*(D//32)*4, R*D*2,
        R*attn_width(g)*2, R*g['heads']*g['head_dim']*2, R*g['index_heads']*g['index_dim']*2,
        att_r*n*g['heads']*g['head_dim']*4, att_r*n*g['heads']*4, att_r*n*g['heads']*4,
        att_r*g['heads']*g['head_dim']*2, att_r*idw*4,
        att_r*4, att_r*4, (att_r*blocks(g, capacity)*4 if qsa(g, capacity) else 0),
        R*g['heads']*g['head_dim']*2,
        R*(g['heads']*g['head_dim']//32)*4, R*(g['experts']+1)*4, R*ns*4, R*ns*4,
        plan[0], plan[1], plan[2], plan[3],
        plan[4], R*ns*g['moe_width']*2, R*ns*D*(2 if mp else 4), lin*R*gdn_width(g)*2,
        (R*g['conv_kernel']*4 if prefill else 0), (R*4 if prefill else 0), (8 if prefill else 0), (4 if prefill else 0),
        R*g['nv']*128*2, R*(g['nv']*128//32)*4, R*g['heads']*g['head_dim']*2, R*Wd*2,
        head_rows*g['head_n']*2, (R*D*4 if two else 0), (R*D*4 if two else 0), (g['world']*R*D*4 if two else 0),
        (g['world']*R*D*4 if two else 0), (head_rows*(2*CAND+1)*4 if two else 0), (g['world']*head_rows*(2*CAND+1)*4 if two else 0),
        nrow*ple_head_dim(g)*2,
        R*g['ple_dim']*2, R*(g['ple_dim']//32)*4, R*Wd*2, R*D*2,
        R*Wd*2, R*hs*4, R*Wd*2, (4 if prefill else 32*max(rows, 4)*2560*4),
        R*D*2, R*(D//32)*4, R*D*2, R*Wd*2,
        R*(Wd//32)*4, R*hs*D*2, R*Wd*2,
    ]
    assert len(sizes) == 71, len(sizes)
    return sum(a256(s) for s in sizes)

def state_fixed(g):
    n = g['linear_layers']
    sizes = [n*(g['conv_kernel']-1)*gdn_conv(g)*2, n*g['nv']*128*128*4, 0, 0, 0, 0,
             (g['ple_kernel']-1)*g['ngram_size']*W(g)*2, 4, 4, 4]
    return sum(a256(s) for s in sizes)

def layer_bytes(g, rows):
    return rows*(krow(g)+vrow(g)+g['index_dim']*2) + blocks(g, rows)*g['index_dim']*2

def cache_bytes(g, rows):
    return cache_layers(g)*layer_bytes(g, rows)

def ring_bytes(g):
    rows = cpow2(max(RING_MIN_ROWS, PREFILL_ROWS + g['index_ratio']))
    return up(max(rows*g['index_dim']*2, GRAN))

def seq_bytes(g, rows):
    """cuda_engine.seqBytes, VMM path: fixed + per-layer [ring + up(k) + up(v) + up(pooled)], cap-grown."""
    cap = min(CONTEXT+MAX_ROWS, alignf(max(rows, 1), GROW_STEP))
    fixed = state_fixed(g) + W(g)*2
    layer = ring_bytes(g) + up(cap*krow(g)) + up(cap*vrow(g)) + up(blocks(g, cap)*g['index_dim']*2)
    return fixed + cache_layers(g)*layer

def round_bytes(g, rows, streams):
    lin = g['linear_layers']
    sz = [rows*g['nk']*128*4, rows*g['nv']*128*2, rows*g['nv']*4, rows*g['nv']*4]
    tables = [rows*4, rows*16, (streams+1)*4, streams*MAX_ROWS*4, streams*4,
              lin*streams*8, lin*streams*8, 5*lin*8, MAX_ROWS*4, 4]
    total = a256(rows*g['nk']*128*4)
    for _ in range(2):
        for b in sz: total += a256(lin*b)
    total += sum(a256(b) for b in tables)
    for b in [rows*4, streams*4, streams*4, g['attention_layers']*6*streams*8]:
        total += a256(b)
    return total

def gib(x): return x / (1 << 30)

def engine_scratch(g, N):
    rows = max(8, max(max(1, N)*(DEPTH+1), 64))
    buf = buffers_bytes(g, rows, prefill=False, moe_prefill=False)
    mbuf = buffers_bytes(g, rows, prefill=False, moe_prefill=None)
    pbuf = buffers_bytes(g, PREFILL_ROWS+PREFILL_TAIL, prefill=True, moe_prefill=True)
    rnd = round_bytes(g, rows, N)
    return dict(rows=rows, buf=buf, mbuf=mbuf, pbuf=pbuf, round=rnd,
                total=buf+mbuf+pbuf+rnd)

if __name__ == '__main__':
    g = G
    print(f"per-position per-layer: kRow={krow(g)} vRow={vrow(g)} ikc=256 pooled~64 -> {krow(g)+vrow(g)+256+64} B x {cache_layers(g)} layers = {(krow(g)+vrow(g)+320)*cache_layers(g)} B/position")
    print(f"state fixed per seq: {state_fixed(g):,} B = {gib(state_fixed(g)):.3f} GiB; ring/layer {ring_bytes(g):,}")
    print(f"cacheBytes full 262144: {cache_bytes(g, 262144):,} = {gib(cache_bytes(g,262144)):.3f} GiB (test: 13*(1056+256)*4096+13*1024*256)")
    # sanity vs the in-tree test vector
    assert cache_bytes(g, 4096) == 13*(1056+256)*4096 + 13*1024*256, cache_bytes(g, 4096)
    print()
    shapes = [
        ("full 262k worst case (262,208)", 262208),
        ("100k prompt + 32k reply", 100000+32768+64),
        ("30k prompt + 32k reply", 30000+32768+64),
        ("8k prompt + 32k reply", 8000+32768+64),
        ("1k prompt + 4k reply (short cell)", 1024+4096+64),
    ]
    for name, rows in shapes:
        b = seq_bytes(g, rows)
        print(f"seqBytes {name:34s} cap={min(CONTEXT+MAX_ROWS, alignf(rows, GROW_STEP)):>7,} -> {b:>13,} B = {gib(b):.3f} GiB")
    print()
    print(f"{'N':>3} {'buf rows':>8} {'buf+mbuf GiB':>12} {'pbuf GiB':>9} {'Round GiB':>10} {'scratch GiB':>11}")
    for N in [8, 12, 16, 24, 32, 48, 64]:
        s = engine_scratch(g, N)
        print(f"{N:>3} {s['rows']:>8} {gib(s['buf']+s['mbuf']):>12.2f} {gib(s['pbuf']):>9.2f} {gib(s['round']):>10.2f} {gib(s['total']):>11.2f}")
    print()
    # N_max vs pool: P = MemAvailable(at seq-memory print) - 10 (reserve) - 2 (vision reserve)
    full = seq_bytes(g, 262208)
    agent = seq_bytes(g, 30000+32768+64)
    mixed = seq_bytes(g, 100000+32768+64)
    s8 = engine_scratch(g, 8)['total']
    print(f"predicted pool at N (P8 minus extra engine scratch), P8=17.8 GiB:")
    for N in [8, 12, 16, 24, 32, 48, 64]:
        p = 17.8 - gib(engine_scratch(g, N)['total'] - s8)
        print(f"   N={N:>2}: P(N) ~ {p:.2f} GiB")
    print()
    for pool_label, P in [("P=17.8 GiB (Adam's figure)", 17.8), ("P=25.8 (reserve 10->2)", 25.8),
                          ("P=24.1 GiB (SPEED-TARGET C=8 boot line, 2026-11-10)", 24.14)]:
        Pb = P*(1 << 30)
        print(f"{pool_label}:")
        for name, R in [("all full 262k", full), ("all 100k+32k", mixed), ("all 30k+32k", agent), ("all short 1k+4k", seq_bytes(g, 1024+4096+64))]:
            print(f"   max N if every stream is {name:20s}: {int(Pb // R):>3}")
        # mixed: N-1 agent turns + 1 full 262k
        print(f"   max N with (N-1)x 30k+32k + 1x full 262k: {int((Pb - full) // agent) + 1:>3}")
        # pool shrinking with boot scratch, conservative measured 0.33 GiB/stream (SPEED-TARGET 1->8) and
        # bottom-up 0.09 GiB/stream
        for per_stream, tag in [(0.33, "conservative"), (0.09, "bottom-up")]:
            row = []
            for N in [12, 16, 24, 32, 48, 64]:
                p = P - per_stream*(N-8)
                if p <= 0: row.append(f"N{N}:0"); continue
                row.append(f"N{N}:{int((p*(1<<30) - full)//agent) + 1}")
            print(f"   mixed (N-1)x 30k+32k + 1x 262k with pool shrinking {tag} {per_stream} GiB/stream: {' '.join(row)}")
    print()
    print("NOTE: prompt cache (kept states) budget = min(P/4, 16 GiB) shares the same pool; the n-gram table's")
    print("reclaimable pages count in MemAvailable; growth steps refuse below the 10 GiB floor (Budget.leaves).")

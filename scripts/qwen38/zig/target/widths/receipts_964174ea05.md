# Widths receipts retaken on main 964174ea05 (spark6, 2026-11-15 13:14 to 14:25 UTC)

Images: wm = fc2e78eda43f (main 964174ea05), wb = cbd214bd9f97 (main plus the branch patch ff43e528f0879180,
whose Zig files are the head's 23). Chain: receiptW, receiptP, exactW, smoke, each rc 0 (~/work/widths/gated2/log).
Raw outputs: ~/work/widths/receipt, receiptP, receipt/exact, smoke/run; every summary below is copied from
work/widthsread/out.txt in the campaign repo.

## Summary scripts' output (sumW.py, sumP.py, exactW_sum.py)

### 3
## bench_concurrent --alone --serial, greedy, 256 tokens, 3 reps: per-stream decode tok/s
| prompt | streams | M1 | B1 | B2 | M2 | branch/main | verdict | alone equal (M1 B1 B2 M2) |
|---|---|---|---|---|---|---|---|---|
| code | 1 | 73.7 | 73.9 | 73.7 | 73.9 | +0.00% | no slower | 3/3 3/3 3/3 3/3 |
| code | 2 | 70.8 | 70.8 | 70.5 | 70.7 | -0.14% | no slower | 6/6 6/6 6/6 6/6 |
| code | 4 | 63.4 | 63.5 | 63.2 | 63.2 | +0.08% | no slower | 12/12 12/12 12/12 12/12 |
| chat | 1 | 47.0 | 47.4 | 47.4 | 47.4 | +0.42% | no slower | 3/3 3/3 3/3 3/3 |
| chat | 2 | 44.4 | 44.3 | 44.1 | 44.2 | -0.23% | no slower | 6/6 6/6 6/6 6/6 |
| chat | 4 | 40.4 | 40.4 | 40.1 | 40.1 | +0.00% | no slower | 12/12 12/12 12/12 12/12 |

## bench_openai, greedy, 256 tokens: median decode tok/s of 3
| prompt | M1 | B1 | B2 | M2 | branch/main | verdict |
|---|---|---|---|---|---|---|
| fibonacci-raw | 73.31 | 73.51 | 73.56 | 73.68 | +0.05% | no slower |
| gpu-chat-no-think | 47.12 | 47.08 | 47.32 | 47.14 | +0.15% | no slower |

## Accepted per round over each bench (mtp_accepted_total / decode_rounds_total)
- M1: conc_t0 2.073 (7934 of 11682 drafted, 3827 rounds); openai_t0 2.696 (1488 of 2384 drafted, 552 rounds)
- B1: conc_t0 2.073 (7934 of 11682 drafted, 3827 rounds); openai_t0 2.696 (1488 of 2384 drafted, 552 rounds)
- B2: conc_t0 2.073 (7934 of 11682 drafted, 3827 rounds); openai_t0 2.696 (1488 of 2384 drafted, 552 rounds)
- M2: conc_t0 2.073 (7934 of 11682 drafted, 3827 rounds); openai_t0 2.696 (1488 of 2384 drafted, 552 rounds)

## Resident memory after boot (docker stats)
M1 4.071GiB B1 4.068GiB B2 4.059GiB M2 4.027GiB

## Token hashes against M1's (bench_concurrent alone and serial, widest cell, first rep)
- M1: 8/8 equal to M1; alone 42/42 equal, serial 2/2 equal, 0 failed, [256] tokens
- B1: 8/8 equal to M1; alone 42/42 equal, serial 2/2 equal, 0 failed, [256] tokens
- B2: 8/8 equal to M1; alone 42/42 equal, serial 2/2 equal, 0 failed, [256] tokens
- M2: 8/8 equal to M1; alone 42/42 equal, serial 2/2 equal, 0 failed, [256] tokens
### 4
| prompt | M1 | B1 | B2 | M2 | branch against main | slower? |
|---|---|---|---|---|---|---|
| cold 2k, ttft.py median of 3 (s) | 1.049 | 1.075 | 1.062 | 1.072 | +0.75% | no slower |
| cold 8k, ttft.py median of 3 (s) | 3.976 | 3.979 | 3.962 | 3.998 | -0.41% | no slower |
| cold 32k, ttft.py median of 3 (s) | 15.832 | 15.993 | 15.952 | 16.025 | +0.28% | no slower |
| cold 64k, ttft.py median of 3 (s) | 32.561 | 33.011 | 32.939 | 32.982 | +0.62% | no slower |
| bench_cache --require-cold, 2571 tokens, first ttft_s | 1.227 | 1.222 | 1.219 | 1.232 | -0.75% | no slower |

cached tokens on each cold first request: M1 0 B1 0 B2 0 M2 0
### 5
| check | measure | main | branch |
|---|---|---|---|
| drafted == draft:false | bench_concurrent --serial, code+chat, greedy | 2/2 equal ([256] tok) | 2/2 equal ([256] tok) |
| drafted == draft:false | bench_concurrent --serial, code+chat, temperature 1.0 | 8/8 equal ([256] tok) | 8/8 equal ([256] tok) |
| drafted == draft:false | bench_concurrent --serial, six golden, greedy | 6/6 equal ([256] tok) | 6/6 equal ([256] tok) |
| drafted == draft:false | served_exactness drafts, cache on | 8/8 equal (token_ids); accepted 13-237 a reply | 8/8 equal (token_ids); accepted 13-237 a reply |
| drafted == draft:false | served_exactness drafts, cache off | 8/8 equal (token_ids); accepted 13-237 a reply | 8/8 equal (token_ids); accepted 13-237 a reply |
| resumed == fresh | served_exactness turns (on) against fresh (off) | 7/7 equal (token_ids) | 7/7 equal (token_ids) |
| concurrent == solo | bench_concurrent --alone, code+chat, 1/2/4, greedy | 42/42 equal, 0 failed | 42/42 equal, 0 failed |
| concurrent == solo | bench_concurrent --alone, code+chat, 1/2/4, temperature 1.0 | 42/42 equal, 0 failed | 42/42 equal, 0 failed |
| concurrent == solo | bench_concurrent --alone, six golden, 1/2/4/6, greedy | 13/13 equal, 0 failed | 13/13 equal, 0 failed |

Branch replies against main's (same request, same boot kind):
- conc: alone+serial token hashes 16/16 equal
- gold: alone+serial token hashes 6/6 equal
- d_on: plain token ids 8/8 equal
- d_off: plain token ids 8/8 equal
- turn first: token ids 7/7 equal
- turn resumed: token ids 7/7 equal

Receipt arms' bench_concurrent alone+serial token hashes (widest cell, first rep) against M1's:
- B1: 8/8 equal; alone {0.0: [42, 0, 0]}, serial {0.0: [2, 0, 0]}, failed 0
- B2: 8/8 equal; alone {0.0: [42, 0, 0]}, serial {0.0: [2, 0, 0]}, failed 0
- M2: 8/8 equal; alone {0.0: [42, 0, 0]}, serial {0.0: [2, 0, 0]}, failed 0

# ots2044 bench: qwen3.8-local @ http://litellm.ots-int.net:4000/v1

- started 2026-12-21T15:21:43Z, harness sha256 `b1aa4ea16cab`, temperature 0.0, thinking `off`, seed 2044
- total wall 22.4 s

## Decode (tok/s; fixed prompt, max_tokens 256)

| C | per-stream tok/s (median of reps) | aggregate tok/s (median) | streams ok |
|---|---|---|---|
| C1 | 14.19 | 14.25 | [1] |

## Prefill (cold prompt, max_tokens 1)

| size | prompt tokens | TTFT s (median) | prefill tok/s (median) |
|---|---|---|---|
| 4k | 3894 | 2.63 | 1480.7 |

## Memory (per cell)

| cell | samples | MemAvailable min GiB | engine RSS max GiB | cell s |
|---|---|---|---|---|
| decode | 7 | 20.41 | 1.78 | 19.8 |
| prefill | 1 | 21.59 | 1.75 | 2.7 |

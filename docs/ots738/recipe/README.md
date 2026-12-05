# recipe start.sh: PARALLEL range 1..16 -> 1..64 (OTS-738)

The Qwen recipe's `start.sh` (MiaAI-Lab recipe 1.0.0 @ 364f21a, deployed as `~/qwen-zig-prod/start.sh` on spark6)
rejects `PARALLEL` above 16 on line 35. The engine's own cap is 64 (`cuda_lanes.zig` `max_streams`).
OTS-738's sweep showed aggregate decode rising to N=24-32 and a `NoRoom` memory wall at N>=48, so production moves to
`PARALLEL=24`. Apply with `patch -p1 start.sh < start-parallel-1-64.patch` (one line). The recipe itself lives on
public GitHub and is not pushed to from here; this patch is the internal record.
Resulting start.sh sha256: fc99538c0aed6ac58899c04238f80934756b944268f0cc17e3ca0f223dea5494 (original 5ec3bab4791e...).

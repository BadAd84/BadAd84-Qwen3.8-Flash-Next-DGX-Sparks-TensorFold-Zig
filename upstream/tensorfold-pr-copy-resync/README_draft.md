# Flash Next copy re-sync and the shared-round copy ramp, receipt

Tested implementation: the binaries built from `71f1afaee`, the single change `lanes: copy re-sync past an edit, and
the lone copy ramp in shared rounds` (8 files, +308/-20), on current main `ab4b2f05`. The change adds an off-by-default
copy re-sync to the lane proposer, a copy ramp policy, and a shared-round rule; it changes which tokens are proposed as
drafts, never the arithmetic, and a draft is accepted only when it equals the plain token.

Both arms are built from the same tip, upstream main `ab4b2f05` (2026-11-07):

- `upab4`: `ab4b2f05` with no change, the control.
- `cwab4`: the same tip with this change (`71f1afaee`), the copy policy selected (`TENSORFOLD_COPY_RESYNC=1`,
  `TENSORFOLD_COPY_RESYNC_PROMPT_ONLY=1`, `TENSORFOLD_COPY_SHARED=1`, `TENSORFOLD_COPY_MISS=keep`,
  `TENSORFOLD_COPY_RAMP=jump`).

Both arms compile the engine kernels from source (`-Dnvcc`, sm_121); the change touches 8 `.zig` files and zero `.cu`,
so the two arms embed byte-identical engine kernels and the only difference is the lane proposer logic. The two serve
binaries differ from each other (the proposer change) and from the previous release build.

Platform: one NVIDIA GB10 (DGX Spark class, sm_121, 128 GB unified memory), driver 580.178.04. Toolchain: Zig 0.17.0,
nvcc for sm_121. Vision off, bf16 KV (Flash Next refuses `--kv-cache fp8`), 131,072-token windows, `--parallel 6`.
Checkpoint: `nvidia/Qwen3.8-Flash-Next-NVFP4` at its pinned revision. The serve binds localhost for every cell.

## Scope

This qualifies the copy re-sync and the shared-round copy ramp on one GB10: exactness (golden replies, drafted equals
plain, concurrent equals solo, every reply hash equal between the two arms), the rewrite and edit workloads the change
targets, plain decode showing no regression, and the host suite and mutants. It does not qualify Metal, HIP or XPU (CUDA
only here), any GPU kernel (none changed), or the 64-row copy window (not in the change; see the last section).

Levels are 1, 2, 4 and 6. The stock arm cannot serve 8 streams at bf16 KV on GB10: eight 131,072-token windows need
32.86 GiB of cache against the 31.41 GiB the budget leaves, so 8 does not admit.

## The switches

Every setting is unset by default and leaves the engine's own widening rule. A value that names no variant refuses the
start rather than falling back in silence (`error.BadCopySetting`).

| setting | values | default | effect |
|---|---|---|---|
| `TENSORFOLD_COPY_RESYNC` | 0, 1 | off | a proposer whose window missed keeps the source past the rejected draft and proposes from there |
| `TENSORFOLD_COPY_RESYNC_PROMPT_ONLY` | 0, 1 | prompt copies only | 0 lets a reply repeating its own lines resync too |
| `TENSORFOLD_COPY_SHARED` | 0, 1 | off | a shared-round stream whose last copy came from the prompt takes the lone ramp |
| `TENSORFOLD_COPY_MISS` | first, keep | first | the copy width after a round that kept only part of the window |
| `TENSORFOLD_COPY_RAMP` | double, jump | double | the copy width after a round that kept it whole |

## Results

### Exactness (same checkpoint and settings)

- Golden [AB4B]/6 identical: every `cwab4` reply equals stock `upab4`'s own reply on every cell.
- `tools/bench_concurrent.py --alone --serial` at levels 1, 2, 4, 6: concurrent equals solo, drafted equals
  `"draft": false`. [AB4B concurrent==alone and drafted==draft:false counts, both arms].
- Every rewrite and edit reply hash is equal between the two arms.

### Speed: the rewrite and edit workloads (the change's target)

`upab4` / `cwab4` tok/s, median of all runs, two boots an arm. One stream repeats and rewrites an ~1,800-token text;
the edit cases run two concurrent file edits, and one edit beside a prose reply (the shared-round case the ramp is for).

| workload | upab4 / cwab4 | change |
|---|---|---|
| one-word rewrite (1 stream) | [AB4B] | [AB4B] |
| two concurrent edits, 1st / 2nd | [AB4B] | [AB4B] |
| edit beside a prose reply, edit / prose | [AB4B] | [AB4B] |
| verbatim copy (1 stream) | [AB4B] | [AB4B] |

Verbatim copy does not move: upstream already ramps a lone copy to `max_copy` 31, so `jump` only shortens the climb and
an 1,800-token copy amortises it. The gain is on the edits, where the source survives the mismatch.

### Plain decode (no regression)

`tools/bench_openai.py`, one request at a time, 256 tokens, 3 reps, temperature 0, greedy code and prose:

| arm | code (`fibonacci-raw`) tok/s | prose (`gpu-chat-no-think`) tok/s |
|---|---|---|
| upab4 | [AB4B] | [AB4B] |
| cwab4 | [AB4B] | [AB4B] |

Plain decode is unchanged within noise: two boots an arm gave opposite signs with the per-arm means within 1%, so the
difference is bounded at about plus or minus 2%, not a regression and not a gain. The change is a decode-time copy
proposer and does not reach prompt processing.

### Concurrent scaling, `tools/bench_concurrent.py` (one request at a time)

[AB4B: aggregate tok/s per level 1,2,4,6 for upab4 and cwab4, confirming no scaling regression.]

### Memory and host checks

- Peak process footprint (`VmHWM`, since `nvidia-smi` reports N/A on GB10): [AB4B upab4 / cwab4].
- Host suite `zig build test --summary all` (no GPU, no network): base `ab4b2f05` and this head both build 589/592
  steps with the same single failing step and the same three environment failures (one listener test needs a network;
  two `drama_voice_tool` cleanup tests expect `AccessDenied` as root); the four added tests pass.
- Lean checker, each tree its own copy: base 116 problems, head 116 problems, 0 new.
- Four faithful mutants, each killed by its named test: the prompt-only arming gate, the miss arming, the shared-round
  ramp, and the shared-round width.

## Not included: the 64-row copy window

`exact_width` is the widest window that reproduces one-token steps bit for bit; upstream set it at 32 (commit
`5bb64597d`, which ramps a lone copy 15 to 31 drafts and keeps the row counts past the kernels' 64-row switch
unchanged). Raising `mtp.max_rows` to 64 is a kernel row-invariance claim plus a device-scratch change and needs its own
receipt. It is not in this change.

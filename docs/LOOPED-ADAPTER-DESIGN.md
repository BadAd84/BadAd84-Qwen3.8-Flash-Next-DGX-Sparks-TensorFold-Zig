# Looped recurrent depth on Flash Next: Stage 1 design

Status: design only. No adapter runtime code is implemented or promoted by this change. Production `41b9f1d6b1f1a968f5eb0db931d55e67f0512c6b` remains untouched. Stage 2 starts on a development branch after the Stage 2 tasks are routed to free L2 pools. Stage 3 requires an Engineering Manager coordinated Spark6 window. No GPU claim or adapter quality claim is made here.

## Decision

Do not install vLLM or the author's Strata engine on a Spark. Keep production serving unchanged. The merged adapter is compatible only with the original Qwen4-Exp geometry: top-10 routing and a 640-wide shared expert. It does not load on the currently served INT4-AutoRound checkpoint, which uses top-5 routing and a 1280-wide shared expert. The implementation target is therefore `nvidia/Qwen3.8-Flash-Next-FP4-Local` at `b9ce18a6887e18c089fdea8509a33e63429a3300`, which has the required geometry and a Spark6 boot receipt on the earlier r5 tree. The exact r5-dev stock arm must be qualified before loop testing. A correct TensorFold port needs three additions together:

1. A recurrent execution schedule with independent per-pass GDN and QSA state.
2. WorkspaceEntry, CrossPassMixer, pass-conditioned core LoRA, and coda LoRA execution.
3. Depth-aware state allocation, rollback, prompt-cache identity, graph identity, and per-request routing.

The design is feasible without replacing TensorFold or using vLLM. It is a substantial runtime feature, not a configuration-only change. The merged adapter is the right implementation target on the compatible FP4 checkpoint. Direct requests remain stock T=1; only thinking requests opt into T=2 by default after an explicit server knob enables the capability. Any Stage 3 win qualifies only that experimental FP4 recipe. It is not a production-replacement receipt for the incompatible INT4 checkpoint.

## Evidence and pins

Local recipe evidence:

- Development base: upstream `b25ea98de72b708746501b2082a0c77d6932c1eb`, recipe `patches/main-b25ea98de-r5-dev`, 39 patches. A clean replay in a scratch worktree produced tree `ec4c9dc338be507521478991dc7f199bbc7d2033` and 39 replayed SHAs.
- Current dev checkpoint: `azampatti/Qwen3.8-Flash-Next-125B-A5B-INT4-AutoRound`, 48 layers, four HC streams, 36 GDN layers, 12 QSA layers, but top-5 routing and a 1280-wide shared expert. The adapter's 640-wide shared-expert LoRAs refuse this geometry.
- Compatible candidate: `nvidia/Qwen3.8-Flash-Next-FP4-Local` at `b9ce18a6887e18c089fdea8509a33e63429a3300`, top-10 routing and a 640-wide shared expert. `docs/receipts/DevEnvBoot/RESULT.md` records a successful Spark6 boot at `8 x 262144`, FP8 KV, with 83.00 GiB model residency and 19.7 GiB left after the 10 GiB reserve, but on the earlier r5 tree, not the 39-patch r5-dev tree. This is evidence of earlier-tree stock fit only, not current-tree stock quality or looped fit.
- Current dev launcher uses `KV_DTYPE=bf16` and `TF_FLASHNEXT_GDN_CHAIN_TPR=0`. Production uses FP8 KV. The loop candidate's Stage 3 arm explicitly uses FP8 KV to match the compatible boot receipt. KV format is selected by `KV_DTYPE`, not a `TF_FLASHNEXT_KV_MODE` variable.
- FP4 target arithmetic: on FP4-Local, every adapted GDN, QSA, and shared-expert base projection is MXFP8; only the router stays unquantized. The adapter's additive low-rank term therefore runs beside the existing MXFP8 `Pass.lane`. Per-pass folding into `B_eff` is allowed, but folding into base weights is impossible.
- Production reference speeds in `production/SPEED-TARGET.md` are 70.9 prose and 113.0 code tok/s at C=1. They belong to the incompatible INT4 production checkpoint and are used below only as illustrative planning proxies, never as the FP4 A/B result. The same earlier-tree FP4 receipt has a first prose reading of 55.1 tok/s at C=1; the scheduling estimate shows both.

External evidence is pinned so later Stage 2 work cannot silently pick up different math:

| Component | Pinned revision | What was inspected |
| --- | --- | --- |
| Merged adapter | `sliderforthewin/Looped-Qwen3.8-Flash-Next` at `e494c4da2b1461e128e3034f1a006148dbd50d9f` | Model card, `ckpt_final.json`, and the complete safetensors header fetched with HTTP byte ranges |
| Original adapter | `alesha-pro/Looped-Qwen3.8-Flash-Next` at `6dd1db3e9e66ae80e29cfc816f604cc0960e0cec` | Model card, v3 config, and safetensors header |
| Pure PyTorch reference | `jasontitus/loopedqwen-next` at `1ffac4bbd09db3490ec4161ab398d88458236e43` | Model forward, checkpoint conversion, loop math, MLX contract, and tests |
| vLLM plugin | `alesha-pro/Strata` `feat/looped-qwen4exp` at `aebf1cfa9b408e11e967a2c99fe2da5440665908` | `layers.py`, `modeling_looped_qwen4_exp.py`, `loop_guards.py`, and plugin README |
| Native Strata reference | Same Strata revision | `loop_adapter.hpp` and `loop_adapter.cu`, read only as behavior references |
| Current upstream | `ashhart/TensorFold` at `9bc8f2991aad347a3ed24b9ab683a24e930931f3` | Qwen3.5 native loop schedule and arithmetic separation |
| Looped Qwen3.8-27B draft | Upstream PR #5876, head `ed1c9bd25a63f862f167b86c7e09d3a7086f0805` | Config and header validation, identity fixture, loop-bound rule |

Only adapter headers were downloaded in Stage 1. The pinned header artifact is the 8-byte little-endian length prefix plus the 98,848-byte JSON header, 98,856 bytes total, with SHA256 `8ec60e728e35699f25a5523b3f4b89e95220a404e0729fb4639c4ee7336c0446`. The JSON bytes alone have SHA256 `642958f2501a948c05dba98f0e7427d04f84969440be9c6e7edfa97cc5135f51`. These are header digests, not the checkpoint digest. The sidecar config, `SHA256SUMS`, and Hugging Face LFS metadata all name full-file SHA256 `43d88b48fac6721978301cb424fdf7fffc5617653df03fd211b2a4fa467aca81`, but that has not yet been recomputed locally. Stage 2 must verify it over the full payload.

## Upstream state to build on

- #5639 is an open issue proposing Looped Qwen3.8-27B as an opt-in recurrent execution feature on Qwen3.5 CUDA. Its host-serial-reference exactness rule is the right acceptance rule for Flash Next too. The reusable schedule and per-execution attention-state implementation on main came from SenseNova-Loop commits `a937e90b71e35e439aadb5d4911ad8a369bc6ea6` and `95935561d6b062daa5c7e27831e89bb729943365`, not from a merged #5639 implementation.
- #5806 was closed as a PR, but its change landed on main at `719f07d77b3ccb7fbaf0f1c5548f7114628d638e`. It removes the false rule that a loop schedule implies SenseNova arithmetic. This separation is required for Flash Next.
- #5876 is still an open draft. It adds real checkpoint header/config validation, loop-bound loading from the checkpoint, a real-adapter fixture, and `math_reward_fn` policy wiring. Its current head is `ed1c9bd25a63f862f167b86c7e09d3a7086f0805`. Reuse the validation behavior proposed there, not draft completion status. A header-mutation test is needed because the latest review asks whether a changed layout actually fails load.
- #4384 is merged and already present in the recipe. It contributes `core/runtime_lora.zig`, `core/runtime_lora_identity.zig`, `core/runtime_lora_overlay.zig`, strict base-adapter identity, target shape checks, and prompt/disk namespace identity. Its overlay evaluator is serial f64 host code for standard PEFT `adapter_model.safetensors`; it cannot execute this checkpoint's native BF16 low-rank terms or WorkspaceEntry/Mixer math. Reuse the identity and safetensors layers, not `Overlay.apply` as the served evaluator.
- Dory already has a native `--loops` runtime override and loop-count-keyed snapshots. Its `cuda_snap.zig` rejects a state saved at another loop count and saves each loop's independent KV state. Reuse those cache invariants. Dory's model and linear-attention state do not fit Flash Next directly.
- Qwen3.5 current main supplies `loop_config.zig`, `loop_schedule.zig`, and `loop_arith.zig`. Reuse the physical/delta/attention slot schedule behavior and identity-schedule tests. Do not reuse SenseNova's mHC Sinkhorn arithmetic or 2-stream residual family for this four-stream HC model.
- Native Strata confirms the required native decomposition: a `LoopStep` carries physical layer, pass, core step, GDN slot, QSA slot, anchor/mixer/workspace flags, and materialization. It uses frozen shared base weights and distinct state for passes `1..T-1`. Its `loop_tap_pass` is `T-1`, so target taps are read from the final core pass, not pass 0.
- #5938 is francip's DeepSeek-V4.1-Flash-1017 TP=2 recurrent-depth proposal, not a Qwen model. It is the DeepSeek sibling track's upstream context. #3717 and #3723 are relevant as provenance examples: third-party native-engine code needs an explicit credit line and upstream coordination, and no-copy is the default. The Strata CUDA kernels stay reference-only.

There are two development branches in `Pentatonic-Ltd/TensorFold`: `looped-adapter-config` at the #5876 head and `loop-arith-identity` at `b6ded528bec16859dd8d98785e3a2a3e26956b98`. The recipe base predates #5806. Stage 2 must either carry the accepted upstream loop-schedule work as a recorded external patch or re-seat onto an upstream pin that contains it; it must not silently substitute SenseNova arithmetic.

## Merged adapter identity and anatomy

The issue body points to `alesha-pro`. The preferred merged file actually lives at:

`https://huggingface.co/sliderforthewin/Looped-Qwen3.8-Flash-Next/blob/e494c4da2b1461e128e3034f1a006148dbd50d9f/ckpt_final.safetensors`

The merged sidecar names `recipe: continual_merged_adapter_v3.1`, `selected_from: ckpt_merge_0024.safetensors`, training step 24, and `base_adapter: alesha-pro/Looped-Qwen3.8-Flash-Next:ckpt_final.safetensors`. It does not carry a base-adapter digest. The base model and Direct-lineage description come from the merged model card, not from that sidecar.

Observed configuration:

| Field | Value |
| --- | --- |
| Schema / version | `alesha-v3` tensor metadata, Qwen4-Exp loop schema, version 3 |
| Base named by the reference/model card | `Qwen/Qwen3.8-Flash-Next-FP8` |
| Physical layers | 48, core `[16, 32)`, prelude `[0, 16)`, suffix/coda `[32, 48)` |
| Default passes | 2, training `T_max=9`, `max_passes=8`, `max_trained_passes=9` |
| State | `gated_workspace`, rank 128, per-pass conditioning enabled |
| Core LoRA | Rank 16, alpha 32, router LoRA enabled; the target set is established by the real tensor names below |
| Coda LoRA | Rank 16, alpha 32, eight layers `[32, 40)` |
| LoopCD | `omega=0.0`, off |
| DFlash | No bridge field in the merged sidecar; the merged header has bridges at layers 25, 35, 45 |

The real merged header contains 863 tensors, all F32, totaling 70,222,976 parameters. The file is 280,990,760 bytes, 267.97 MiB; the tensor payload alone is 267.88 MiB. The `__metadata__` value is `{"format":"alesha-v3"}`. Layout comparison against the original v3 header found identical tensor names, dtypes, and shapes. It did not compare tensor values. Header sizes differ because the merged file has metadata.

| Region | Tensors | Parameters | Content |
| --- | ---: | ---: | --- |
| WorkspaceEntry | 10 | 4,259,840 | Entry A/B, base/pass/remaining gates, and two per-stream norm weights |
| Core CrossPassMixers | 144 | 47,022,080 | 16 mixers, each with norm, A/B, and base/pass/remaining gates |
| Core LoRAs | 560 | 11,977,344 | 140 projection pairs plus pass/remaining gate vectors |
| Coda LoRAs | 140 | 5,972,992 | 70 projection pairs on layers 32 through 39 |
| DFlash bridges | 9 | 990,720 | Layers 25, 35, 45 only: norm and rank-64 A/B |
| Total | 863 | 70,222,976 | 280,891,904 tensor bytes |

Actual LoRA shapes, before per-layer repetition:

| Target | A | B |
| --- | --- | --- |
| GDN QKV | `[16,2560]` | `[10240,16]` |
| GDN Z | `[16,2560]` | `[6144,16]` |
| GDN A and B | `[16,2560]` | `[48,16]` each |
| GDN output | `[16,6144]` | `[2560,16]` |
| QSA Q | `[16,2560]` | `[12288,16]` |
| QSA K and V | `[16,2560]` | `[512,16]` each |
| QSA output | `[16,6144]` | `[2560,16]` |
| MoE router | `[16,2560]` | `[512,16]` |
| Shared expert gate/up | `[16,2560]` | `[640,16]` each |
| Shared expert down | `[16,640]` | `[2560,16]` |

Core pairs additionally have `lora_pass_delta` and `lora_rem_delta`, each `[7,16]`. The 16 core steps have one mixer each, with nine tensors per mixer. Each coda layer has only A/B pairs. No routed-expert LoRA is present.

### Required arithmetic

All equations below come from the pinned reference code, not from tensor names alone.

WorkspaceEntry, evaluated in FP32 with output returned to the base activation dtype. Both norms are per-stream RMSNorm over the `[4,2560]` stream groups, using the checkpoint's `(1 + weight)` parameterization and `eps=1e-6`. The v3 loader defaults to `s_hat_mode="mul_ref_rms"`:

```text
a_n = norm_a(anchor)
s_n = norm_s(previous_core_exit)
s_hat = s_n * sqrt(mean(anchor^2, within each 2560-wide stream) + eps)
delta = entry_b @ (entry_a @ concat(s_n, a_n))
g_state = g_state_base + g_state_pass[p_eff] + g_state_rem[r_eff]
g_mix = g_mix_base + g_mix_pass[p_eff] + g_mix_rem[r_eff]
x = anchor + tanh(g_state) * (s_hat - anchor) + g_mix * delta
```

The RMS multiplier therefore comes from the raw anchor, separately per stream. The low-rank input uses `s_n`, not `s_hat`.

CrossPassMixer for core step `i`, also FP32 with a per-stream `(1 + weight)` RMSNorm:

```text
u = norm(previous_core_exit)
delta_i = mix_b_i @ (mix_a_i @ u)
kappa_i = kappa_base_i + kappa_pass_i[p_eff] + kappa_rem_i[r_eff]
gamma_i = gamma_base_i + gamma_pass_i[p_eff] + gamma_rem_i[r_eff]
x = x + kappa_i * x + gamma_i * delta_i
```

`previous_core_exit` remains fixed for all 16 mixers in one pass. It is not replaced by each layer's intermediate output.

For each LoRA, `scale = alpha / rank = 2`. There are two reference evaluation orders:

- The pure PyTorch default eval path casts A and `B*scale` to the activation dtype, computes `h=x@A`, multiplies `h` by `1 + pass_delta[p_eff] + rem_delta[r_eff]`, then computes `h@(B*scale)`. Its `fp32_eval` mode performs these operations in FP32.
- `folded_ab` and the vLLM plugin instead precompute `B_eff = scale * gate * B`, then cast A and B_eff to the base dtype. This is an export/serving optimization, not proof of bit-identical rounding against the pure eval path.

The Stage 2 host-serial reference uses the pure eval order as its canonical external-parity form and also implements the folded form explicitly. A native folded kernel must pass the declared-rounding contract against the corresponding serial form; any numerical difference from the pure eval form is measured and reported, never assumed away.

Core LoRA is disabled on pass 0 and enabled on later passes. Coda LoRA runs once when `T>1`, with no pass gate. `T=1` in the pure PyTorch `LoopedQwen4Exp.from_checkpoint` path bypasses the loop adapter and coda LoRA entirely, so it is a stock-model identity arm. This is distinct from the pure reference's `control_t1=True`, which activates core/coda LoRA for its control test.

For 1-based extra pass `p`, compute `p_raw=p-1` and `r_raw=T-1-p`, then clamp each independently against the available seven slots and `max_trained_slot=max(0,max_trained_passes-2)`. Do not clamp the two indices together with one `min`. Scope is `T=1..3`; other values are refused in this design rather than silently clamped.

### Exact forward schedule

For one prompt chunk or one draft-verification window:

1. Run token embedding, four-stream HC tile, prelude layers 0 through 15, and the PLE contribution at physical layer 1 exactly as today.
2. Materialize HC after layer 15. Save this as `anchor`.
3. Run pass 0 over physical layers 16 through 31 with the existing GDN/QSA states, no core LoRA, and no mixers. Materialize the layer-31 exit as `m0`.
4. For each later pass `p=1..T-1`, let `p_idx=p-1` and `rem_idx=T-1-p`:
   - Compute `x=WorkspaceEntry(anchor,m_prev)`.
   - For core step `i=0..15`, compute `x=CrossPassMixer_i(x,m_prev)`, then run physical layer `16+i` with its frozen base weights, active core LoRA, and that pass's independent GDN or QSA state.
   - Keep the existing per-layer HC writeback/materialization contract. Set `m_prev` to the final core exit.
5. Run physical layers 32 through 47 once. Coda LoRA is active on layers 32 through 39 only when `T>1`.
6. Run the existing final mixer, LM head, and draft-stream hooks. LoopCD, Riccati updates, adaptive depth selection, and layer-wise four-tap training are out of scope because this checkpoint does not enable them.

The schedule is chunk-local for `anchor` and `m_prev`, but the GDN/QSA states persist across chunks and decode rounds. An extra pass does not rerun the prelude or PLE and does not reuse pass-0 core state.

### DFlash bridge finding

The merged header preserves rank-64 bridge tensors at physical layers 25, 35, and 45. The original v3 sidecar advertised tap layers `[5, 15, 25, 35, 45]`; the merged sidecar has no DFlash bridge/tap field. Only three bridge triples exist in the merged file. Stage 2 must not infer missing bridges at layers 5 and 15.

Neither inspected reference runtime consumes `dflash_bridges` in its served forward path. The original v3 sidecar carries `enable_dflash_bridges`, but the pinned vLLM plugin has no consumer for that field or the bridge tensors. The pure PyTorch loader retains the tensors separately and `forward` returns an auxiliary `dflash_bridges` mapping, but does not apply it. The inspected native Strata code reads target taps from the final loop pass and contains no bridge-weight application. Therefore Stage 2 must validate and preserve these tensors for provenance, but must not invent a bridge kernel. Drafter behavior is the existing draft head over looped target outputs, with byte-exact verification and acceptance measurement.

## Proposed runtime decomposition

Stage 2 should add one owned patch after the existing 39-patch series. Suggested new modules:

| New module | Responsibility |
| --- | --- |
| `zig/src/families/flashnext/looped_config.zig` | Strict v3 config parser, expected target/key/shape constants, base geometry, supported `T=1..3`, sidecar digest identity |
| `zig/src/families/flashnext/looped_adapter.zig` | Safetensors loading, exact tensor-set validation, full-file SHA256, owned weights, per-pass folding, host-side BF16 casting, adapter identity |
| `zig/src/families/flashnext/loop_schedule.zig` | Physical layer to execution/state-slot mapping, identity T1 schedule, pass descriptors |
| `zig/src/families/flashnext/loop_math.zig` | Serial host reference for entry, mixer, and LoRA at declared rounding, used by tests and oracle |
| `zig/src/families/flashnext/cuda_loop.zig` | Chunk-level loop driver, anchor/workspace scratch, per-pass state views |
| `zig/src/families/flashnext/cuda_loop_kernels.zig` | Native CUDA launch contracts for entry/mixer and additive low-rank terms |
| `zig/kernels/cuda/flashnext_loop.cu` | New CUDA kernels, built into a separately named loop module |
| Matching `_test.zig` and `tests/cuda` files | Shape/schema, identity, slot, memory, graph, rollback, and kernel-contract coverage |

Existing seam changes:

- `flashnext/cuda_batch.zig`: wrap the physical 16-to-31 region with the loop driver; add optional additive LoRA terms around `Pass.lane`; add router and shared-expert injection points; keep pass 0 byte-identical. The existing `Pass` retains physical layer indexes and gains a state-slot selector.
- `flashnext/cuda_batch_moe.zig`: apply router LoRA after the base router and before top-k. Apply shared-expert gate/up LoRA before SwiGLU and shared-down LoRA after the base down projection. Do not target routed experts.
- `flashnext/cuda_prompt.zig`: add optional per-sequence loop state and loop scratch ownership. Stock `Seq` layout and allocation stay unchanged when the capability is off.
- `flashnext/cuda_seq_bytes.zig` and `cuda_lanes_load.zig`: report base, adapter, scratch, and per-pass cache bytes separately; include requested depth in admission.
- `flashnext/cuda_lanes.zig`: group shared prefill/verify work only across compatible depth and adapter identity. A T1 lane must not receive loop work. Use the existing prefill, decode, and verify queues with depth-compatible grouping; no new queue is assumed by this design.
- `flashnext/cuda_window_graph.zig` and `cuda_prompt_windows.zig`: include depth, adapter identity, extra state pointers, and pass count in graph keys only for looped requests. Stock graph-key bytes and captured call sequence remain unchanged.
- `flashnext/cuda_mtp_ops.zig`, `cuda_mtp_draft.zig`, and `cuda_mtp_roll.zig`: select all extra GDN/QSA slots for prompt, verify, late-flush, rollback, save, and end-state movement. Existing drafted windows keep their separate head cache.
- `flashnext/cuda_snap.zig` and `cuda_disk.zig`: add an optional loop descriptor and append extra state in a declared order. Reject incompatible in-memory restores and namespace disk entries by adapter digest, depth, rank, and schedule.
- `zig/src/platform/environment.zig`, `environment_safe_rules.zig`, and their registered/safe tests: enumerate, parse, default, redact, and validate the new knobs.
- `core/engine_request.zig`, `core/lanes/stream.zig`, `server/fields.zig`, and `server/chat.zig`: carry one validated request depth from HTTP to lane ownership. Other families ignore the generic field unless their `Info` advertises it.
- `zig/build/cuda_family_host.zig` and the existing kernel-contract registry: include the new CUDA module, host compiler probe, launch shapes, and registered kernels.
- Recipe `scripts/qwen38/zig/qwen6-start.sh`, `scripts/qwen38/zig/target/env/dev.env`, a new `scripts/qwen38/zig/target/env/dev-loop-fp4.env`, `scripts/qwen38/zig/target/env/register.env`, and `scripts/qwen38/README.md`: explicit off defaults and isolated examples only. Production receives no diff.

## Environment and request policy

Proposed process knobs:

```text
TF_FLASHNEXT_LOOP_ADAPTER=/absolute/path/ckpt_final.safetensors
TF_FLASHNEXT_LOOP_PASSES=1
```

- `TF_FLASHNEXT_LOOP_PASSES` defaults to 1. It is the server default for thinking chat requests when the adapter capability is configured. Accepted values are 1, 2, or 3.
- The adapter path is unset by default. Setting only a path does not change request depth. Setting passes greater than 1 without a valid adapter is a startup error. At default off, the adapter file is not opened or read.
- The spark6 dev launcher exports both variables with explicit defaults in `dev.env`, lists them in `register.env`, and passes only those names into an isolated `tfs-zig serve` process. The single-box serving path keeps the same default-off behavior; the launcher needs only the new explicit forwarding and validation.
- The existing INT4 `dev.env` keeps `TF_FLASHNEXT_LOOP_PASSES=1` and never loads this adapter. The FP4 loop arm gets a complete `dev-loop-fp4.env`, not an override on the INT4 file: every engine-read row is explicit, INT4-only levers are absent, and the loop rows carry citations. `check-dev-env.py` gains an optional env-path argument and checks both files.
- The isolated loop launcher selects `dev-loop-fp4.env` with `CHECKPOINT=nvfp4` and `KV_DTYPE=fp8`, then verifies the observed checkpoint revision is `b9ce18a6887e18c089fdea8509a33e63429a3300`. The INT4 route is a named `UnsupportedLoopBase` error, never a fallback. The first fit boot sets `LEARN=0`; any cache-warm arm must declare and price its cache budget instead of inheriting the 60 GiB state and 6 GiB prompt-cache defaults.
- `qwen6-start.sh` must forward the variables in its environment safelist and print their redacted values in `environment.json` and startup diagnostics. A path is not a secret, but it should be printed as a configured path, not replaced with adapter contents.

Optional request field on `/v1/chat/completions` and `/v1/completions`:

```json
"loop_passes": 2
```

Routing rules:

| Request | Effective depth |
| --- | ---: |
| Thinking off through `enable_thinking:false` or the existing thinking switches, with no loop field | 1, regardless of server default |
| Thinking off with `loop_passes` other than 1 | HTTP 400, no stock fallback |
| Raw `/v1/completions` with no explicit field | 1 |
| Thinking chat with no explicit field | `TF_FLASHNEXT_LOOP_PASSES` |
| Explicit `loop_passes` on a thinking chat or raw completion | Requested 1, 2, or 3 |
| Explicit value greater than 1 with no configured adapter | HTTP 400, no stock fallback |
| Non-integer, Boolean, null, zero, negative, or greater than 3 | HTTP 400 |
| Memory admission failure for a looped request | Named server/engine error, no silent downgrade to T1 |

`fields.zig` already has the shared numeric parsing and thinking-field seam. `chat.zig` already computes `thinking` and constructs `engine_request.Request`; add the validated depth there. `open.zig` then copies it to `lanes.stream.Spec`. This keeps routing policy out of the CUDA layer. `Info` must advertise the capability before the server accepts a non-default value.

No DynamicPassController or Looped Wrapper Python process is introduced. Runtime depth selection is deterministic from the request.

## State, memory, and cache identity

### Per-pass state

Pass 0 owns the current physical core state. Every extra pass owns independent state:

- 12 GDN slots: convolution `[3,10240]` BF16 and recurrent state `[48,128,128]` FP32.
- 4 QSA slots at physical layers 19, 23, 27, and 31: K, V, 256 BF16 indexer rows, and pooled indexer rows per token. These are core steps 3, 7, 11, and 15 under the model's every-fourth-layer QSA layout. The single coda pass uses the existing QSA state at physical layers 35 and 39.

For capacity `C`, K and V together occupy 2048 bytes per token in BF16 and 1056 bytes per token in FP8, including the FP8 scale bytes. The extra state per looped sequence is:

```text
extra_passes = T - 1
GDN_bytes = extra_passes * 12 * (3*10240*2 + 48*128*128*4)
QSA_bytes(C) = extra_passes * 4 * (C*(KV_payload + 256) + ceil(C/4)*256)
```

`GDN_bytes` is 36.70 MiB per extra pass. The following table includes GDN plus QSA, per stream:

| Context | BF16 KV, T=2 | FP8 KV, T=2 |
| ---: | ---: | ---: |
| 8192 | 110.70 MiB | 79.70 MiB |
| 65536 | 628.70 MiB | 380.70 MiB |
| 262144 | 2404.70 MiB | 1412.70 MiB |

At the declared `8 x 262144` shape, one extra pass therefore adds about 18.79 GiB with BF16 KV or 11.04 GiB with FP8 KV before workspace and adapter residency. T=3 doubles those per-pass amounts. These are arithmetic lower bounds from the actual state shapes, not fit results. The compatible stock FP4/FP8 boot receipt leaves 19.7 GiB after its reserve; T2 needs about 11.30 GiB for extra state plus the adapter file, and more once scratch is counted, so looped fit remains an open measurement.

The adapter file itself is 267.97 MiB. Pre-open accounting must use the actual uploaded representation and folding buffers, not the smaller BF16 MLX sidecar. Chunk-local `anchor` and `m_prev` each need `rows*10240*2` bytes if retained as BF16. At 4096 rows that is 80 MiB each; at 16384 rows it is 320 MiB each. FP32 normalization and low-rank temporaries are additional and must appear in `stream_bytes`.

Implementation should keep extra-pass caches in a separate optional loop-state allocation initially. This leaves the existing 12-layer paged base-KV layout and stock admission intact. A later optimization can pool extra QSA pages, but it is not required for correctness and must not be hidden in Stage 2.

### Snapshots and disk

Add a loop descriptor containing:

```text
adapter full SHA256
base-adapter binding identity
T
core_start=16, core_end=32
schedule/arithmetic version
rank id
state layout and KV mode
```

The existing `runtime_lora_identity.AdapterIdentity` supplies the full-adapter digest and base binding. The native CUDA view's persistence key must add this descriptor only when `T>1`. Stock T1 keys remain byte-identical. A stock prompt may be shared by direct and explicit T1 requests. A looped prompt must never restore from stock or another depth/adapter.

For in-memory snapshots, follow Dory: reject a mismatched loop descriptor before copying state. `bytesFor` and `orderFor` include the extra GDN/QSA state. Append extra state after the existing base-state order so stock buffer prefixes and stock disk parts remain stable. The disk view includes adapter identity and `T` in its filename and directory namespace. A raw-completions T1 request cannot inherit a thinking T2 state merely because token prefixes match.

`cuda_disk.zig` and `cuda_lanes_load.zig` consume `snap.orderFor` and `seqBytesFor`, so they inherit loop bytes only after both APIs expose them. Add a two-rank restore test as well as single-rank mismatch tests.

### Drafts and exactness

Speculation is supported, not disabled:

- Every target verify window runs the full selected-depth schedule. Fresh verify rows use the selected pass's state.
- GDN late-write and `rollback` copy all extra conv/recurrent slots. QSA `removeStates` and end-state movement address every extra attention slot.
- The saved tail, head cache, and `seq.fed` invariants stay per sequence. The draft head reads final looped streams; it does not reuse an unlooped target state.
- T1 has no additional copies or scratch calls. With the knob off, `Pass.chunk` follows the existing kernel call sequence and produces bit-identical tokens.
- Prompt and disk caches include depth as above. CUDA graph capture includes the selected pass count and extra state addresses. A replay for another depth or adapter is a hard miss.

Planted-fault tests must show that dropping an extra-state rollback, aliasing two passes, or omitting depth from a graph/cache key is caught. An acceptance improvement is not evidence of exactness.

## What carries over and what is new

| Existing work | Reuse | New Flash Next work |
| --- | --- | --- |
| #5639 proposal and Qwen3.5 main | Physical-layer schedule and independent execution slots from `a937e90b71e3`/`95935561d6b0`, plus the proposed host-serial exactness rule | Four-stream HC, Flash Next attention/GDN slots, Qwen4-Exp coda and scaffold |
| #5806 | Loop schedule independent of SenseNova arithmetic | Flash Next loop arithmetic is always the Qwen4-Exp scaffold |
| #5876 draft | Required config keys, exact header keys/dtypes/shapes, loop bound from checkpoint, real fixture | Merged v3 schema, 863 tensors, coda, pass/rem gates, DFlash preservation, header-mutation tests |
| #4384 | Full adapter identity, base binding, safetensors parser, target checks, cache namespace | BF16 native low-rank evaluation, per-pass folding, core and coda target tables |
| Dory | Runtime loop override concept, loop-keyed snapshots, per-loop copy/save behavior | Mixed-depth request routing and Flash Next GDN/QSA state sizing |
| Native Strata | Behavior reference for LoopStep and per-pass state | All TensorFold/Zig/CUDA implementation, with no copied kernel code |
| `loopedqwen-next` | Pure PyTorch tiny-FP32 primitive oracle, hooked forward trace, and conversion tests | TensorFold host-serial primitive references and real-engine contract tests |

## Correctness oracle and Stage 2 host gates

vLLM is not required, but the recipe has no whole-model Flash Next host forward. Do not make one a hidden L2 dependency. Use three explicit oracle levels:

1. **Primitive exactness:** each new entry, mixer, and LoRA kernel gets a serial host reference with a named reduction and rounding order. Test on synthetic tensors, selected real adapter tensors, and captured real engine rows. Every optimized form must match its declared serial form byte for byte. Default off and T1 remain bit-identical to stock at the served-token level. T2/T3 exactness claims cover these primitive and state contracts, not a nonexistent whole-model host forward.
2. **Schedule and state fidelity:** instrument the pure reference forward to record its pass, physical layer, mixer, LoRA, and state-slot trace. Compare that trace with the loop driver's host plan for prefill chunks, cached decode, and draft windows. On GPU, compare logits, per-pass state bytes, rollback, resume, and drafted-versus-serial outputs at each depth. A token-count reduction or better pass rate never substitutes for these checks.
3. **Independent math check:** import `jasontitus/loopedqwen-next` at the pinned revision in an isolated CPU reference environment. The pure module does not import vLLM at module load. On the 12-layer `make_tiny_qwen4_exp` fixture with `fp32_lora_eval=true`, hook out primitive inputs and outputs: anchor, `m_prev`, every mixer input/output, and every LoRA input/output at T1/T2/T3. Compare those tensors with the host-serial primitives using a tight FP32 tolerance no looser than the reference tests' `1e-5`. The tiny model's hidden size 64 is not an engine geometry, so this is primitive-level parity plus the schedule trace, not a full engine forward.

**Reduced scope:** there is no full real-base external-logits run in this Stage 2/3 scope. `LoopedQwen4Exp.from_checkpoint` needs the whole base in memory, the pure module supplies no selective loader, and forge has no existing PyTorch/Transformers environment for it. A future real-base fidelity claim requires a separately reviewed streaming loader and an explicitly approved host/window; it must not appear as "where resource permits". If that oracle becomes mandatory and cannot be resourced without vLLM, stop and ask the Managing Director.

The compatible FP4 checkpoint has the adapter's top-10/640 geometry, but the adapter was evaluated on an FP8 base. FP4 quality transfer remains unproven and is a Stage 3 measurement. The current INT4-AutoRound checkpoint is not an alternative arm because its top-5/1280 geometry fails the adapter shape contract.

Stage 2 mutation tests:

- Real merged 863-tensor header fixture, with the pinned header bytes and full-file digest recorded separately.
- Missing tensor, extra tensor, wrong dtype, wrong shape, truncated header, wrong sidecar schema/version/base, invalid pass bound, wrong base identity, digest mismatch, top-k other than 10, and shared-expert width other than 640 all fail before allocation.
- Swap one WorkspaceEntry tensor, one mixer tensor, one router LoRA, one shared-expert LoRA, and one coda LoRA. The corresponding primitive-reference comparison must catch each.
- T1 schedule identity, pass/rem slot selection, no PLE repeat, coda activation, reference-versus-driver trace equality, and pass-state disjointness.
- Real `stream_bytes` accounting at each declared context/depth. No hardcoded window or concurrency cut is allowed; inability to fit is a reported regime or admission error.
- Prompt/disk restore mismatch, two-pass draft rollback, mixed T1/T2 prefill and decode, and graph replay key separation.
- Existing 6/6 greedy golden suite, plus the 16 public-prompt x 128-token self-consistency matrix before any cross-engine fidelity claim.

Stage 2 host commands on the staged patch-composed tree:

```bash
zig fmt --check build.zig zig
forge-build bash scripts/check-patch-packages.sh
forge-build python3 scripts/check-patch-reverts.py
forge-build python3 tools/zig/lean_check.py
forge-build zig build -Dfixed-cpu test test-golden
forge-build zig build -Dfixed-cpu test-cuda-host check-native-cuda-host
forge-build zig build -Dfixed-cpu compile-cuda-tests
forge-build zig build -Dfixed-cpu test-gradient-serving
forge-build zig build -Dfixed-cpu test-kernel-contract
forge-build zig build -Dfixed-cpu test-environment-host
forge-build python3 tools/zig/test_served_gates.py
python3 scripts/qwen38/zig/target/env/check-dev-env.py
python3 scripts/qwen38/zig/target/env/check-dev-env.py scripts/qwen38/zig/target/env/dev-loop-fp4.env
python3 scripts/qwen38/zig/target/env/check-launcher-sync.py --check-local
python3 scripts/qwen38/zig/target/env/check-launcher-contract.py
bash -n scripts/qwen38/zig/qwen6-start.sh
bash scripts/qwen38/tools/test-qwen6-launcher-holder.sh
```

The staged tree, not the scratch design worktree, supplies the final diff. Stage 2 ends only when the source patch composes, every host gate passes, the reference oracle has caught planted faults, and the new levers have named consumers and environment tests. No adapter-enabled GPU result is claimed at Stage 2.

## Stage 2 task split for L2 execution

These are proposed tasks for the Engineering Manager to route. They are sequenced to keep each review focused. None is a multi-Spark task.

| Task | Deliverable | Size and dependency |
| --- | --- | --- |
| S2.1 Loader and identity | Pin the compatible FP4 base, v3 config/header parser, full digest and binding to the served FP4-Local revision rather than the undigested training base, real fixture, target tables, top-10/640 refusal tests | One focused L2 task; no runtime dependency |
| S2.2 Schedule and state geometry | T1 identity/T2/T3 schedules, extra-state views, memory formulas, snapshot descriptor design tests | One focused L2 task; depends on S2.1 |
| S2.3 Primitive oracle | Serial entry/mixer/LoRA math, hooked tiny-reference primitive tensors, reference-versus-driver trace tests, selected-real-tensor parity, planted-fault proof | One focused L2 task; depends on S2.1 |
| S2.4 Scaffold CUDA | WorkspaceEntry and CrossPassMixer kernels, compiler probe, exact contract tests | One focused L2 task; depends on S2.2 and S2.3 |
| S2.5 Core LoRA CUDA | GDN/QSA/router/shared-expert additive terms beside the MXFP8 `Pass.lane`, per-pass folding into `B_eff` only, never folding into base weights; driver-level input-placement identity tests for every target class | One large but single-purpose L2 task; split router/MoE from attention/GDN if the diff exceeds one reviewable patch |
| S2.6 Forward integration | Pass driver, coda, scratch ownership, mixed-depth prefill/decode, graph identity, stock no-op path, and end-to-end tap-placement checks per target class | One focused L2 integration task; depends on S2.4 and S2.5 |
| S2.7 State lifecycle | Draft verify/late-write/rollback, prompt/disk state, admission and OOM refusal | One focused L2 task; depends on S2.6 |
| S2.8 Request/launcher/gates | Create and check the complete `dev-loop-fp4.env` first, then request field, direct override, isolated launcher, full host and oracle receipt | One focused L2 task; the env piece precedes S2.0, while request integration depends on S2.6 and S2.7 |
| S2.0 Stock FP4 precondition | On the exact r5-dev plus loop-patch tree with the knob off, boot stock FP4/FP8 at the declared shape using S2.8's env, pass golden 6/6, and run the 16-public-prompt x128 instruction-following sanity panel | One isolated GPU qualification task; must pass before any loop-enabled GPU test |

The implementer must check whether #5876 has merged before S2.1 starts. If it has, re-seat to the accepted upstream state rather than continuing from the draft. No third-party CUDA or Python implementation is copied into the upstreamable runtime.

## Stage 3 isolated GPU design

Stage 3 runs on spark6 only in an Engineering Manager coordinated window, with the free-local-GPU precondition. It compares stock `nvidia/Qwen3.8-Flash-Next-FP4-Local` at `b9ce18a6887e18c089fdea8509a33e63429a3300` against the same TensorFold binary and checkpoint with adapter-enabled T2 and T3. It never substitutes a different model, quantization, context, or concurrency cell to make a result pass. The incompatible INT4-AutoRound checkpoint is not an arm.

Before any loop arm, S2.0 qualifies stock FP4 on the exact r5-dev plus loop-patch tree with the knob off: FP8 KV at the declared shape, golden 6/6, and the 16-public-prompt x128 instruction-following sanity panel. The earlier r5 DevEnvBoot receipt does not satisfy this current-tree gate.

### Measurement panels

The sample sizes below are experiment minima for sensitivity, not engine limits. Freeze the actual task list and prompts before the first run and report any shortfall rather than silently subsampling.

1. **Kernel and serving microbench**
   - Concurrency: 1, 2, 4, 6, and 8 streams.
   - Cold prefill prompts: 2k, 8k, 32k, and 64k tokens; warm-turn prefill at a 2k-token cached prefix.
   - Decode: 128 generated tokens per stream for the speed panel.
   - Arms: stock T1, adapter T1 identity, and looped T2 at every admitted cell; looped T3 only where admission passes. At `8 x 262144`, T3's state plus adapter arithmetic is 22.34 GiB against 19.7 GiB earlier-tree stock headroom, so the expected result is a named pre-open admission refusal, not a timed window slot. No smaller context is substituted silently.
   - Three paired repeats after one warmup, randomized ABBA order within each cell. Use an existing named launcher recipe or repeat the whole recipe. If the body changes, collect eight paired repeats as required by the throughput method.
   - Record raw command, env, engine log, actual `tfserve-qwen3`, pinned recipe head, process tree, per-token latency list, cold and warm TTFT, decode tok/s, completion tokens, DFlash2/MTP acceptance, memory before boot and after admission, thermals, and power.

2. **Short-turn coding-agent panel**
   - Freeze 120 real Junior-style short-turn tasks with their full conversation turns and tool observations, replayed through the same agent harness. If the available frozen panel is smaller, run all of it and report the exact n and confidence intervals.
   - Three fixed-seed paired replicates per task at production sampling settings. Same prompt order and maximum-token budget in both arms.
   - Measure stock thinking T1 against looped thinking T2 at one stream for task quality, then at the supported 4-stream and 8-stream concurrency cells for serving impact.
   - Primary outcomes: wall-clock per successfully completed task, task pass rate, output tokens, reasoning tokens, per-task wall time, tool-round count, and unfinished-task count. Secondary outcomes: cold/warm TTFT and decode tok/s.
   - Report per-turn deltas so a multi-turn turn cannot hide an outlier.

3. **Long-chain panel**
   - Freeze 60 long-chain coding/reasoning tasks from the coding-agent task set, each requiring a multi-step chain rather than a single short completion. Run every task with three fixed-seed paired replicates.
   - Include context-length strata below 8k, 8k to 32k, and above 32k where the frozen tasks provide them. Do not truncate long-chain prompts to make the adapter fit.
   - Arms and outcomes match the short-turn panel. Add pass/fail by task, truncation count, tokens to first correct answer, and wall-clock per completed task.
   - Run a concurrency-1 quality gate first. Repeat the full panel at 4-stream and 8-stream serving only if the quality and memory gates pass.

4. **Correctness receipts**
   - Run 16 public prompts x 128 tokens for knob-off/T1 stock identity, T2/T3 drafted-versus-serial equality, resume equality, and reference-versus-driver schedule traces before task evaluation. Primitive kernels separately pass their captured-row serial contracts.
   - The pure PyTorch reference supplies the hooked tiny-FP32 primitive oracle described above. No real-base external-logits or free-running fidelity claim is in scope without the separately reviewed streaming oracle.
   - Before any upstream fidelity claim, obtain the independent real-base oracle and run the #5639 bar of 64 prompts x 256 tokens with top-1 and logprob fidelity. Otherwise the upstream report states that this evidence is absent.

5. **Ablation and regime arms**
   - Stock T1, adapter T1, T2, and T3 are separate arms. Do not infer T3 from T2.
   - Direct requests are measured at T1 and must match stock. Thinking-off override is tested while another lane runs T2.
   - Cache-warm and cache-cold runs are separate. A warm T1 prompt cannot satisfy a T2 cache lookup.
   - The candidate is the compatible FP4 checkpoint with FP8 KV. The current INT4/BF16 dev arm is excluded by geometry and cannot stand in for it.

### Scheduling estimate

This is a planning estimate, not a measurement. Assume 1,500 generated tokens per short task and 8,000 per long task, the 70.9 tok/s production prose C=1 value as one illustrative proxy, and the handover's unverified 1.49x loop per-token planning factor. That proxy comes from `production/SPEED-TARGET.md` on the INT4 checkpoint and is not an FP4 measurement. On those assumptions:

- Short tasks at concurrency 1, 4, and 8, with 120 tasks x 3 seeds x 2 arms per cell, take about 15.8 GPU-hours of decode in total.
- Long tasks at concurrency 1, with 60 tasks x 3 seeds x 2 arms, take about 14.0 GPU-hours. Repeating them at concurrency 4 and 8 adds about 28.1 GPU-hours.
- Allow 8 GPU-hours for the microbench, memory probes, and correctness panels. The initial panel plan is therefore about 37.9 GPU-hours before agent/tool and prefill overhead; reserve a 56-hour queue allocation. The full long-chain concurrency sweep raises the arithmetic total to about 65.9 GPU-hours; reserve 96 hours in separate queue legs rather than one uninterrupted hold.

Using the earlier-tree FP4 first reading of 55.1 tok/s from the same DevEnvBoot receipt instead gives 46.4 GPU-hours initially and 82.6 hours for the full sweep. Neither proxy is a current r5-dev stock measurement; the 56-hour and 96-hour envelopes remain unchanged.

Before booking, the driver must replace the assumed token counts with the frozen panel's actual dry-run counts and publish a revised estimate. T2 performs 64 physical layer visits per token versus 48 at stock, and T3 performs 80. The extra 16-layer core prefill is part of TTFT and can dominate a short turn with a large context, so decode-only arithmetic is not the promotion metric.

### Break-even and verdict

The handover gives an unverified 1.49x wall-clock-per-token factor from a small eval; it is not a result on the pinned merged card. As a decode-only diagnostic, output tokens would need to fall below `1/1.49 = 67.1%` of stock, a reduction greater than 32.9%, to offset that assumed cost before prefill. The reported 34.2% reasoning-token reduction is close to that boundary and is not evidence for the production task panels. Short turns and long chains can decide differently. Promotion is judged on wall-clock per completed task, including prefill and all turns, not wall-clock per generated token.

Production remains untouched. A looped-depth candidate can be proposed for the opt-in FP4 development recipe only if:

- All Stage 2 host, exactness, rollback, cache, and mixed-depth tests pass.
- The target serving stack boots and fits at the declared context/concurrency, or any unsupported regime is explicitly reported and refused by admission.
- On the frozen task panels, looped T2 has lower wall-clock per successfully completed task than stock, with a paired 95% bootstrap interval for the wall-clock ratio below 1, and its task pass rate is not below stock on either panel.
- Direct T1 remains bit-identical and stock performance cells show no adapter-off regression.
- The final receipt includes raw per-task and per-token data, not only means.

If short turns lose but long chains win, report a possible routing policy rather than promoting a global default. If T2 is slower per token but wins per completed task, that is the intended tradeoff. If it loses wall-clock per completed task or reduces pass rate, do not promote it regardless of acceptance or token-count improvements. Even a clean FP4 win is not a production-replacement receipt for the served top-5/1280 INT4 model; that model needs a separately trained compatible adapter and is out of scope.

## Upstream angle

A Flash Next contribution belongs alongside open issue #5639 as a model-execution feature, not as a performance-only patch. It should reuse the Qwen3.5 schedule on main and the issue's proposed host-serial exactness contract, then add the Qwen4-Exp scaffold and per-pass GDN/QSA state. The first upstream scope should remain opt-in, single-rank, and T1/T2/T3, with no copied Strata code and no claim that third-party adapter authorship is ours.

Do not ask for an upstream filing or public PR decision until the primitive exactness, independent real-base fidelity, and task wall-clock receipts exist. If the native implementation cannot meet the upstream bar or the real-base oracle cannot be resourced, the result remains an internal design and measurement report.

Draft public coordination text, not posted:

> Flash Next has a related Qwen4-Exp adapter, but it needs more than the 27B loop schedule: passes 1..T-1 require independent GDN and full-attention state, and the checkpoint adds WorkspaceEntry, one CrossPassMixer per core step, pass-conditioned LoRAs, and coda LoRAs. I have kept the physical-layer/pass-slot separation and the optional additive-LoRA boundary so T1 remains the stock path. The validation uses per-kernel serial host contracts on captured rows, reference-versus-driver schedule traces, and the adapter author's pure PyTorch model as an independent tiny-FP32 primitive oracle. A full real-base fidelity run is a separate prerequisite for an upstream PR. Before proposing a PR I would like to confirm that you want this as a separate Flash Next issue/PR series rather than expanding #5639. The proposed initial scope is opt-in single-rank CUDA with T1 identity, T2/T3 exactness, mixed-depth prompt-cache keys, and speculative-verify rollback tests; no Strata kernel code would be copied.

Any public issue/PR body must be based on the final `adam-style` template and contain no internal hostnames, internal issue keys, or agent attribution.

## Risks and open measurements

- **Checkpoint geometry:** The current INT4-AutoRound serve is incompatible: top-5 routing and shared width 1280 versus the adapter's top-10 and 640. Stage 2 targets only the pinned NVIDIA FP4 checkpoint. If that checkpoint cannot be staged or booted in the isolated Spark6 window, stop and ask the Managing Director rather than launching against INT4.
- **Checkpoint drift:** Stage 1 verified the full header layout only. Stage 2 must download and hash the payload, rerun the 863-tensor checks on full bytes, and bind the loader to that digest.
- **Rounding:** FP32 storage does not imply FP32 served LoRA math. The pure eval and pre-folded reference paths apply the pass gate at different points before BF16 rounding, while entry/mixer arithmetic remains FP32. Stage 2 must declare and test the chosen operation order.
- **Draft acceptance:** The author's 88-91% DFlash2 acceptance is an external measurement on another stack. The current TensorFold draft head must be measured on looped target outputs; the preserved bridge tensors are not an executed reference feature.
- **Quantized-base transfer:** The adapter was evaluated on an FP8 base whose adapted projections remain BF16. The pinned FP4 checkpoint has compatible geometry but presents MXFP8 GDN, QSA, and shared-expert bases beneath the corrections, not merely different routed experts. Quality and draft acceptance on that quantization are unknown until Stage 3.
- **State memory:** On the compatible FP4/FP8-KV candidate, T2 adds 11.04 GiB of extra per-pass state at `8 x 262144`, before adapter and workspace. The BF16 value is 18.79 GiB but is not the candidate arm. Either case requires explicit admission; never silently reduce context or concurrency.
- **Graph and rollback surface:** Every extra state slot must appear in verify, late-write, rollback, snapshots, disk state, and graph keys. Stock no-op identity is required but does not prove loop correctness.
- **Merged Direct repair:** The merged card's small Direct-mode gain is not reproduced. Keeping Direct at T1 avoids the reported repeat-loop collapse, but does not prove the repair on the production workload.
- **Published quality:** The pinned merged card reports +22.5 percentage points on LiveCodeBench v6 over stock T=1 and fewer reasoning tokens. These are author-reported results on another stack. They are motivation for the isolated test, not local evidence.
- **Provenance and licence:** The adapter, pure PyTorch reference, and Strata are MIT; the NVIDIA base pack carries its own licence. No reference kernel is copied. The Stage 2 implementer must be different from this spec author and receive the reviewed behavioral/call-site contract, preserving the clean-room split.
- **Scope bounds:** The config exposes larger training bounds, but the reference has seven pass/rem slots and training warns that quality can degrade at higher T. This design serves 1..3 and refuses other depths.

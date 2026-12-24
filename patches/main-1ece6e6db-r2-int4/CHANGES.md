# `main-1ece6e6db-r2-int4`: what differs from `main-964174ea05-int4`

This package is `patches/main-964174ea05-int4/0016-int4-autoround.patch` (sha256 `2888d1d2c34e...`) re-seated on the
current accepted series. Everything that is not in the list below is the old patch's text, byte for byte.

| item | old package | this package |
|---|---|---|
| base | upstream `964174ea05879e6dde1de1198a3aae3ef8b46a3b` + `patches/main-964174ea05` 0001-0019 | upstream `1ece6e6dbbc073582d50738ce8e73e3c3261a73b` + `patches/main-1ece6e6db-r2` 0001-0020 |
| patches | `0016-int4-autoround.patch` (26 paths, +1,484 / -38) | `0021-int4-autoround.patch` (28 paths, +1,486 / -39) and `0022-int4-serving-pins.patch` (17 fixture rows) |
| numbering | 0016, which a merged directory sorted before the series' 0017-0019 (the ProdVsZig window renamed it 0020 to build) | 0021 and 0022, after r2's 0020, so a merged directory applies in glob order |
| `cuda_shared_split.zig` | the copy's row stride `wt.moe_w` -> `native.shared_width` | the same width change, kept inside upstream's one-row guard (main added `if (n > 1)` and `input = if (n == 1) s.rank_gather else s.rank_input` since `964174ea05`); the guard's comment says `shared_width` |
| GPTQ admission (`cuda_config.zig`) | the port's own: `gptqMismatch` field checks and a `dynamic` rule matcher (`gptqQuantized`, `gptqForced`, `regexMatch`, `reAtom`, `reOne`, `reAt`, production's `regexMatch`) | main's `core.quant.gptq.config` (#3611) admits the config and `Config.quantized` answers the family's probes; the port's 43 dialect and matcher lines are retired, 7 re-expressed on main's reader |
| GPTQ admission test | none (the port's admission was never tested) | `INT4-AutoRound's published GPTQ config is admitted through core.quant.gptq; what the family cannot store is named`: eight cases on the checkpoint's published `quantization_config`, verbatim: admitted as published and with `lm_head: false` (its `+:` rule stores the head), and six altered forms refused by name |
| the port's packer tests (`cuda_int4.zig`) | three tests that no collected test block reached, so no gate ever ran them | collected from `cuda_launch.zig`'s test block |
| a host step for them | none (the task's `test-int4-host` is #4183's step for its own `zig/src/cuda/int4.zig`) | `zig build -Dfixed-cpu test-flashnext-int4-host` (`zig/build/cuda.zig`): the three packer tests and the admission test, by name |
| serving pins | none: the old package was gated only by `compile-config-server`; measured here, its stack (`964174ea05` + 0001-0019 + 0016) reads `pincheck.py` `files 169 failing 35` (that series carried no pins patch either, r2's 0020 added one) | `0022` re-pins the 17 pinned files 0021 changes (16 of the old patch's paths plus `cuda_launch.zig`); `pincheck.py` reads `files 169 failing 0` on the applied tree |
| `apply.sh` | `cd "$TREE"`, then the series' `apply.sh` given the same, possibly relative, `TREE` (the shape that failed here before the fix) | `TREE` made absolute first; the series' script runs under the same shell (`$BASH`) |

## The behaviour that changed, and how it is held

A config the GPTQ reader refuses (bits, group, sym, act order, the head, a rule outside its matcher, a rule's own width
or group) now returns the field `quantization_config` and logs the reader's reason first, for example
`flashnext: quantization_config.bits: 8, expected 4`, where the port returned the field name itself
(`quantization_config.bits`). The load stops with `error.UnsupportedCheckpoint` either way. Main's reader is stricter
than the port's: it refuses `checkpoint_format` other than gptq, a rule its matcher cannot read, and a rule asking for
another width or group, and it decides a module by the last rule that matches where the port took any `-:` rule. On
the published config (one `+:` rule, `.*lm_head$`, and ten `-:` rules, none of which matches the head or a routed
expert) both give the same answer for every module the family probes, which the admission test holds and its two
mutants (`dynamic`, `routed`) must break.

Nothing changes on the device path: the arms the loader takes are still selected by `qweight` presence and the
routing width is still the build-time constant.

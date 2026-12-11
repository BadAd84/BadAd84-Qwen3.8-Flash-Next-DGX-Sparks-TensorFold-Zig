# dev.env names the engine at 5db64b793e never reads (OTS-1227, Senior ruling 2026-12-11)

Nine `dev.env` rows set names that have **no rule row** in `zig/src/platform/environment.zig` and **no literal reader anywhere in
`zig/src`** of the composed tree `f4b79dca` (checked with `grep -rIw` over `*.zig`, `*.cu`, `*.h`). The older tree (`9ed262268`, the
OTS-790 base) has no source reader for any of them either; they appear there only in a receipt README. So none of them is a rename
that the re-seat broke: they are recipe/launcher-carried names that were never engine knobs on this engine.

| name | value | carried by | closest live knob (not a rename) |
|---|---|---|---|
| `TF_FLASHNEXT_DEPTH` | 15 | `qwen6-start.sh` exec env (`:99`) | `TF_FLASHNEXT_DRAFT_DEPTH_SHARED` (different meaning); only the `DEPTH_LOG` diagnostic string exists |
| `TF_FLASHNEXT_WINDOW` | 64 | `qwen6-start.sh` exec env (`:107`) | `TF_FLASHNEXT_WINDOW_ROWS`, `_WINDOW_CHECK`, `_WINDOW_GRAPH` |
| `TF_FLASHNEXT_SAMPLE_CAND` | 1 | recipe `config.sh` on every boot | `TF_FLASHNEXT_SAMPLED_HEADS` (flag, default 1; different name and meaning) |
| `TF_FLASHNEXT_HOST_DRAW_THREADS` | 7 | recipe `config.sh` on every boot | none |
| `TF_FLASHNEXT_PROMPT_HC2` | 1 | recipe `config.sh` on every boot | none |
| `TF_FLASHNEXT_PROMPT_EXPERT_TILE_ROWS` | 256 | recipe `config.sh` on every boot | `TF_FLASHNEXT_PROMPT_EXPERT_TILE` (word 0/1/2, unset = off): a row count is not a mode, so no mapping |
| `TENSORFOLD_MAX_IMAGES` | 50 | `qwen6-start.sh` exec env (`:94`) | serve flag `--vision-max-images` |
| `TENSORFOLD_IMAGE_TOKENS` | 16384 | `qwen6-start.sh` exec env (`:94`) | serve flag `--vision-image-tokens` |
| `TENSORFOLD_VISION_WORKSPACE_MIB` | 2048 | `qwen6-start.sh` exec env (`:96`) | none |

**Why they stay in `dev.env`.** Each is passed on every boot by the launcher or the recipe, so `unset` in `dev.env` would not remove it from
the container and `check-launcher-contract.py` refuses an `unset` where the launcher states a value (5 `ABSENCE-DEFEATED`). They are inert:
the engine ignores them. The `register.env` verdicts already read `launcher`.

**ABBA fairness.** Production's `upstream.env` sets only `TENSORFOLD_MEMORY_RESERVE_GIB` and `TENSORFOLD_VIDEO_TOKENS`; its header drops
every name above for the same reason ("no TF_FLASHNEXT_* reader exists upstream", the `TENSORFOLD_*` ones arrive as serve flags). The
checkpoint arm sets all nine and the engine ignores all nine, so the arms differ only in the rows the engine reads. None resolves to a
live renamed knob, so none changes capacity.

**Gate.** `check-dev-env-values.sh` now also fails on any exported name with no rule row and no literal reader unless it is in
`dev-env-unread-allow.txt` with a reason, so the next derivation cannot add a dead row silently. Negative control: a row
`TF_FLASHNEXT_FAKE_DEAD=1` added to `dev.env` is refused (`UNREAD ... (dead row)`).

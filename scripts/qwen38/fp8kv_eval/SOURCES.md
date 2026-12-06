# fp8-KV quality eval: vendored sources and frozen manifest (OTS-561 prep)

| file | pinned source | sha256 |
|---|---|---|
| `vendor/gsm8k_test.jsonl` | openai/grade-school-math@3101c7d5072418e28b9008a6636bde82a006892c `grade_school_math/data/test.jsonl` | `3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14` |
| `vendor/HumanEval.jsonl.gz` | openai/human-eval@b9453e8f1865df0a0057a1383767caa400acfbcf `data/HumanEval.jsonl.gz` | `b796127e635a67f93fb35c04f4cb03cf06f38c8072ee7cee8833d7bee06979ef` |
| `vendor/sanitized-mbpp.json` | google-research/google-research@64170b92c64837f51cec8bae8ac48bf6da8e6b54 `mbpp/sanitized-mbpp.json` | `ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9` |
| `vendor/instruction_following_eval/input_data.jsonl` | google-research/google-research@64170b92c64837f51cec8bae8ac48bf6da8e6b54 `instruction_following_eval/data/input_data.jsonl` | `67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49` |
| `vendor/instruction_following_eval/instructions.py` | google-research/google-research@64170b92c64837f51cec8bae8ac48bf6da8e6b54 `instruction_following_eval/instructions.py` | `60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf` |
| `vendor/instruction_following_eval/instructions_registry.py` | google-research/google-research@64170b92c64837f51cec8bae8ac48bf6da8e6b54 `instruction_following_eval/instructions_registry.py` | `ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc` |
| `vendor/instruction_following_eval/instructions_util.py` | google-research/google-research@64170b92c64837f51cec8bae8ac48bf6da8e6b54 `instruction_following_eval/instructions_util.py` | `a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b` |
| `vendor/instruction_following_eval/evaluation_lib.py` | google-research/google-research@64170b92c64837f51cec8bae8ac48bf6da8e6b54 `instruction_following_eval/evaluation_lib.py` | `35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c` |

Vendored files are unmodified. `instruction_following_eval/__init__.py` is added empty so the package imports resolve.

## Frozen manifests (row order = run order)
| file | rows | sha256 |
|---|---:|---|
| `manifest.jsonl` | 900 (math 300, code 300, chat 200, long 100) | `f998e3b48b03de24a6b083f9fbcef7ecc81d152494e8e08cb78f4f846cbb081f` |
| `manifest-reserve.jsonl` | 884 (math 300, code 284, chat 200, long 100) | `631310752d920e844d6dd91c549056f29e788da7ed879bb0dfc5a8fb366b7a2a` |

Rebuilt twice from `build_manifest.py`: byte-identical. Long rows hold generator params and `messages_sha256`; `dry_run.py` regenerates all 100 and checks the hash.

## Tokenizer (sizing only)
The checkpoint tokenizer (`nvidia/Qwen3.8-Flash-Next-FP4`) is not reachable from this host (HF 401). Long prompts are sized with a proxy:
`Qwen/Qwen3-8B` @ `b968826d9c46dd6066d109eabc6255188de91218`, `tokenizer.json` sha256 `aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4`, plus a hard-coded Qwen3 non-thinking template.
Proxy counts: 8k items 8156-8216, 30k items 29950-30041 (all within 2%). The real counts are checked in the window with the server's `/tokenize`; the 30k probe is the gate (spec, Context fit).

## Sandbox image (code stratum, forge)
`python:3.12-slim` index digest `python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` (Docker Hub, read 2026-12-01).

## Running the dry runs
Python deps: `tokenizers nltk langdetect immutabledict absl-py`; NLTK data `punkt_tab` (set `NLTK_DATA`). From this directory:
`python -W ignore dry_run.py manifest.jsonl` (host: math, long, chat, code assembly). Forge, code stratum:
`python -W ignore dry_run.py manifest.jsonl --sandbox python@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016`
(needs a Docker daemon; runs every program with `--network none --read-only --memory 2g --pids-limit 256`, 10 s).
IFEval has no reference replies, so its "gold 100%" is replaced by: all 200 checkers build and run, and empty replies score 0%.

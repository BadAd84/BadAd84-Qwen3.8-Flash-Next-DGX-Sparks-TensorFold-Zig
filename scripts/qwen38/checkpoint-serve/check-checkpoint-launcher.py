#!/usr/bin/env python3
"""Static gate for the production checkpoint launcher (scripts/qwen38/checkpoint-serve/start.sh, OTS-1387).

Proves, on the committed bytes:
  1. the launcher names a disk flag: `--spill-gib 0` and `--prompt-cache-gib "$PROMPT_CACHE_GIB"` with default 4;
  2. it states no inline TENSORFOLD_*/TF_* row (OTS-1902 removed the 26 inert Window D EXTRA_ROWS): the env of record is
     the whole environment, and the only name it adds is TENSORFOLD_API_KEY, read from KEY_FILE (never a literal value);
  3. the shape defaults: PARALLEL=6, KV_DTYPE=fp8, VISION=1, CHECKPOINT=int4, the recipe is entered with PREPARE=0;
  4. the first `IMAGE=${IMAGE:-...}` line has the shape the supervisor's prod_image() reads;
  5. the env of record carries the shape rows: RESERVE_GIB=6, HC_Q12=1 (last file wins), MTP_WEIGHTS=mxfp8, CARVEOUT=0,
     IMAGE_TOKENS=16384.
Exit 0 clean, 1 with one line per failure.
"""
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
LAUNCHER = REPO / "scripts/qwen38/checkpoint-serve/start.sh"
DEV = REPO / "scripts/qwen38/zig/qwen6-start.sh"
ENVDIR = REPO / "scripts/qwen38/zig/target/env"
EXPORT = re.compile(r"^export ([A-Z0-9_]+)=(.*)$")


def record():
    rows = {}
    for f in ("dev.env", "checkpoint.env"):
        for line in (ENVDIR / f).read_text().splitlines():
            m = EXPORT.match(line)
            if m:
                rows[m[1]] = m[2].strip('"')
    return rows


def main() -> int:
    errs = []
    text = LAUNCHER.read_text()
    rec = record()
    if "--spill-gib 0" not in text or '--prompt-cache-gib "$PROMPT_CACHE_GIB"' not in text:
        errs.append("launcher does not name both --spill-gib 0 and --prompt-cache-gib")
    if not re.search(r"^PROMPT_CACHE_GIB=\$\{PROMPT_CACHE_GIB:-4\}$", text, re.M):
        errs.append("PROMPT_CACHE_GIB default is not 4")
    for var, val in (("PARALLEL", "6"), ("KV_DTYPE", "fp8"), ("VISION", "1"), ("CHECKPOINT", "int4")):
        if not re.search(rf"^{var}=\$\{{{var}:-{val}\}}$", text, re.M):
            errs.append(f"{var} default is not {val}")
    if "PREPARE=0" not in text:
        errs.append("recipe is not entered with PREPARE=0")
    if not re.search(r"^IMAGE=\$\{IMAGE:-[^}]+\}", text, re.M):
        errs.append("no IMAGE=${IMAGE:-...} line for prod_image()")
    if "EXTRA_ROWS" in text.split("set -euo pipefail", 1)[1]:
        errs.append("EXTRA_ROWS is back: the launcher must not add rows the env of record does not state")
    code = "\n".join(l for l in text.splitlines() if not l.lstrip().startswith("#"))
    for n in sorted(set(re.findall(r"\bexport ((?:TENSORFOLD|TF)_[A-Z0-9_]+)=", code)) | set(re.findall(r"^\s*((?:TENSORFOLD|TF)_[A-Z0-9_]+)=[^$(]", code, re.M))):
        errs.append(f"launcher states an inline row {n}")
    if not re.search(r'^KEY_FILE=\$\{KEY_FILE:-\$HERE/api\.key\}$', text, re.M):
        errs.append("KEY_FILE default is not $HERE/api.key")
    for n, v in (("TENSORFOLD_MEMORY_RESERVE_GIB", "6"), ("TF_FLASHNEXT_HC_Q12", "1"), ("TF_FLASHNEXT_MTP_WEIGHTS", "mxfp8"),
                 ("TF_CUDA_CARVEOUT", "0"), ("TENSORFOLD_IMAGE_TOKENS", "16384")):
        if rec.get(n) != v:
            errs.append(f"env of record has {n}={rec.get(n)!r}, shape needs {v}")
    for e in errs:
        print("FAIL " + e)
    print(f"checkpoint launcher gate: {len(errs)} failure(s); record {len(rec)} rows")
    return 1 if errs else 0


if __name__ == "__main__":
    sys.exit(main())

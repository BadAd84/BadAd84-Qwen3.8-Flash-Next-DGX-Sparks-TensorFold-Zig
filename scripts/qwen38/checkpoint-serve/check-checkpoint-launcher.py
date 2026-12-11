#!/usr/bin/env python3
"""Static gate for the production checkpoint launcher (scripts/qwen38/checkpoint-serve/start.sh, OTS-1387).

Proves, on the committed bytes:
  1. the launcher names a disk flag: `--spill-gib 0` and `--prompt-cache-gib "$PROMPT_CACHE_GIB"` with default 4;
  2. its EXTRA_ROWS never collide with an export row of dev.env or checkpoint.env (no inline row overrides the record),
     and are exactly the names qwen6-start.sh's exec env block (the launcher Window D booted) states that the record does not;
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
    block = re.search(r"EXTRA_ROWS=\((.*?)\n\)", text, re.S)
    extra = dict(re.findall(r"\b([A-Z0-9_]+)=(\S+)", block[1])) if block else {}
    if not extra:
        errs.append("EXTRA_ROWS block not found")
    for n in extra:
        if n in rec:
            errs.append(f"EXTRA_ROWS {n} collides with the env of record")
    inline = dev_inline_rows()
    want = {n: v for n, v in inline.items() if n not in rec}
    if want != extra:
        for n in sorted(set(want) ^ set(extra)):
            errs.append(f"EXTRA_ROWS vs qwen6-start.sh block differ on {n}: launcher={extra.get(n)!r} dev={want.get(n)!r}")
        for n in sorted(set(want) & set(extra)):
            if want[n] != extra[n]:
                errs.append(f"EXTRA_ROWS {n}={extra[n]} but qwen6-start.sh states {want[n]}")
    for n, v in (("TENSORFOLD_MEMORY_RESERVE_GIB", "6"), ("TF_FLASHNEXT_HC_Q12", "1"), ("TF_FLASHNEXT_MTP_WEIGHTS", "mxfp8"),
                 ("TF_CUDA_CARVEOUT", "0"), ("TENSORFOLD_IMAGE_TOKENS", "16384")):
        if rec.get(n) != v:
            errs.append(f"env of record has {n}={rec.get(n)!r}, shape needs {v}")
    for e in errs:
        print("FAIL " + e)
    print(f"checkpoint launcher gate: {len(errs)} failure(s); record {len(rec)} rows, extras {len(extra)}")
    return 1 if errs else 0


def dev_inline_rows():
    blk = DEV.read_text().split("exec env", 1)[1]
    rows = {}
    for n, v in re.findall(r"\b((?:TENSORFOLD|TF_FLASHNEXT)_[A-Z0-9_]+)=(\S+)", blk):
        if v.startswith('"$'):
            continue  # a launcher variable (HC_Q12, WARM_TURNS, MTP weights): the record states those
        rows[n] = v
    return rows


if __name__ == "__main__":
    sys.exit(main())

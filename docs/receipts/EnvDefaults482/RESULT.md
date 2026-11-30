# OTS-482: engine defaults written into dev.env, with read sites

## Tree the gate reads

The served table is the composed `main` tree: upstream TensorFold `b25ea98de72b708746501b2082a0c77d6932c1eb` plus the
37 patches of `patches/main-b25ea98de-r5-dev/`, applied by `patches/main-b25ea98de-r5-dev/apply.sh` (its SHA256SUMS
check passes). The tree is not in the repo. Rebuild it with:

    git clone --no-checkout <TensorFold clone> <dir>/tree
    git -C <dir>/tree checkout b25ea98de72b708746501b2082a0c77d6932c1eb
    bash patches/main-b25ea98de-r5-dev/apply.sh <dir>/tree      # "37 patches applied on b25ea98de..."

The composed tree is `ae27306d7137dab7497f7add353e96924cfd1779`, the tree `patches/main-b25ea98de-r5-dev/RECORD.md`
records for this apply. Senior review reproduced it two ways on the scratch tree: `git apply --cached` of the 37
patches into a scratch index read from `b25ea98de` (the `apply.sh --check` route), and `git add -A` of the applied
working tree into a fresh scratch index. Both `git write-tree` results are `ae27306d7137`. An earlier draft of this
receipt reported `b03945379e78`; that hash did not come from the applied tree.

## What was written

`dev.env` gained 26 settings the composed tree reads without a stated value. 25 are new rows, and
`TF_HY4_MEM_FLOOR_GIB` was a verdict-only line before. Each row states the engine's own default, or `unset` where the
reader tests presence (`unset` means the default). Every row's evidence points at its line in `sites.txt` below, which
holds that setting's read site from the composed tree. `defaults-worklist.txt` is the output of
`update-env-register.py --defaults-from-tree` for the same tree (26 `# missing` lines), and it is the source of the
values.

Verdicts in `register.env`: 17 `debt` (set to the engine default, not measured on this serve; qwen3_5 and flashnext
readers), 8 `inert` (another model family, a log or trace switch, the CLI pull timeouts, a path this single-node serve
never runs), plus `TF_HY4_MEM_FLOOR_GIB` as `inert` (it was `absent` before, which was wrong: the reader is in the tree).

## Gates on the head that carries this receipt

- `check-env-coverage.py --strict-carried` (tree above, `--scopes flashnext,cuda,common`): rc 0. Before the change
  it was 41 findings (26 MISSING, 1 VERDICT-ONLY, 14 UNREAD). The 14 UNREAD names are exempt now because each has a
  `raw` or `launcher` verdict; the gate prints them as "not a gap". Its selftest proves the exemption narrows to those
  two kinds: `retired` and unverdicted names still fail UNREAD (12 checks pass).
- Mutation: the exemption set with `retired` added makes the selftest fail (`SELFTEST-BAD 2`).
- `check-register-evidence.py`: 0 problems, 142 of 142 `dev.env` rows covered.
- `check-dev-env.py`, `check-launcher-contract.py`, `check-knob-cites.py` and their selftests: see the issue comment
  for the head's output.
- `check-receipt-index.py`: see the issue comment.

## Not changed

- `TF_FLASHNEXT_DEPTH` and `TF_FLASHNEXT_WINDOW` stay as `launcher` verdicts (production parity).
- `TENSORFOLD_NO_UPDATE_CHECK` keeps its `launcher` verdict. Its text now names the real sites: the benchmark server
  sets it for its child (`zig/src/server/benchmark_server.zig:82`), and `cli_capabilities.zig:145` is a test that
  asserts it is not listed. Nothing in the engine reads it.
- `stage2b.sh` and `screen/sens.py` still name the retired `TF_FLASHNEXT_SHARED_DRAFTS` (see the issue comment).

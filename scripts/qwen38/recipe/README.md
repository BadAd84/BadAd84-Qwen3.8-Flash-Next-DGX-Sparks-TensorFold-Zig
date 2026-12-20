# Recipe launcher, patched (OTS-1912)

`~/qwen-zig/start.sh` on spark6 is a clone of the MiaAI-Lab recipe (`fd3f43e`) plus uncommitted local edits; it is production's restart path
(`~/checkpoint-serve/start.sh`, `RECIPE=~/qwen-zig`). It had no tracked home. This directory is one.

- `start.sh.spark6-before`: the box file as found, sha256 `726d924f…c015f`.
- `start.sh`: the patched file, sha256 `c2bd9f54d64635e1484d1d46dfad1161dcc1a2ae202a8191205ecd81242f6f09`. Changes: (1) `KEY_ARGS` is defined before step 2 and
  passed to the step-2 argument pre-check `docker run`, so the r2 engine's "non-loopback host needs an API key" rule sees the key; (2) `curl_auth` sends the key (header file, not argv) on `served_name()` and the step-5 smoke test, which got 401 on every key-bound boot.
  A no-op when `TENSORFOLD_API_KEY` is unset (production today).
- `test-precheck-key.sh`: the three required cases plus the unpatched-launcher control (it fails on the old code).
- `s5-k-only-driver.sh` / `s5-router.sh`: the K-only S5 row (driver `ARMS_OVERRIDE=""`, `K_RECIPE=<staged dir>`), READY only after the
  key-bound `/health` is 200, and a 90 s guard-line poll in the router script.

Deploy: never edit the live file in place. Stage as a symlink farm (see the test header), then replace after the Senior's APPROVE and
keep `start.sh.bak-<ticket>`. Rollback = put the saved `start.sh` back (`start.sh.spark6-before`).

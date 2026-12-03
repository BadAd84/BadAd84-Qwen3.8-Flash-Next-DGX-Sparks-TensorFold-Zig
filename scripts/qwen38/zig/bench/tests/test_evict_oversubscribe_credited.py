#!/usr/bin/env python3
"""The recipe reports `credited_victims` as a /stats boot total, not only the per-run delta (OTS-597 leg 2,
2026-12-03: the delta is read after the flush, where A - the only credited state - is never a victim inside the
window, so both B boots read a delta of 0 while the boot counters were 3 and 2)."""
import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import evict_oversubscribe as e  # noqa: E402

MIB = 1 << 20
BUDGET = 4 << 30
STATE = 380 * MIB  # the committed 2026-12-03 spark6 per-state figure at 8,608 tokens


class FakeServe:
    """The leg-2 B-arm shape: credited victims are picked during the flush (earlier runs' leftovers), never
    inside a run's window, so the per-run delta is 0 and only the boot total carries the evidence."""

    def __init__(self, incomplete_run=None):
        self.credited = 0
        self.evictions = 0
        self.seen = {}
        self.incomplete_run = incomplete_run

    def stats(self):
        return {"states": 1, "bytes": STATE, "budget_bytes": BUDGET,
                "evictions_by_policy": {"main": self.evictions},
                "credited_victims": self.credited,
                "entries": [{"at": 8608, "bytes": STATE}]}

    def stream(self, base, model, prompt, tokens):
        run, label = prompt.split(":", 1)
        if label == "X_0":
            # the flush evicts credited leftovers: boot 0 counts 3, boot 1 counts 2, as the receipt's B boots did
            self.credited += 3 if run == "0" else 2
            self.evictions += 3
        n = self.seen.get(prompt, 0)
        self.seen[prompt] = n + 1
        if label == "A":
            # the A prompt is sent four times a run: A1, A2a, A2b (the resumes that earn the credit), A3
            cached = [2, 8608, 8608, 8666][min(n, 3)]
        else:
            cached = 2
        complete = not (label == "F1_0" and run == str(self.incomplete_run))
        return {"prompt_tokens": 8608, "cached_tokens": cached,
                "completion_tokens": 16, "ttft_s": 0.073, "elapsed_s": 0.1,
                "token_sha256": "sha-A" if label == "A" else "sha-F", "complete": complete}


def run_recipe(runs=2, incomplete_run=None):
    serve = FakeServe(incomplete_run=incomplete_run)
    out = io.StringIO()
    with tempfile.TemporaryDirectory() as tmp, \
            mock.patch.object(e, "stream", serve.stream), \
            mock.patch.object(e, "prompt_cache_stats", lambda base: serve.stats()), \
            mock.patch.object(e, "prompt_for", lambda seed, run, label, tokens: f"{run}:{label}"), \
            contextlib.redirect_stdout(out):
        path = os.path.join(tmp, "result.json")
        rc = e.main(["http://127.0.0.1:1", "m", "--runs", str(runs), "--output", path])
        with open(path, encoding="utf-8") as f:
            summary = json.load(f)
    return rc, summary, out.getvalue()


class BootTotal(unittest.TestCase):
    def test_the_delta_is_zero_while_the_boot_total_carries_the_credit(self):
        rc, summary, text = run_recipe()
        self.assertEqual(rc, 0)
        self.assertEqual(summary["credited_victims"], [0, 0])  # the pre-fix report: always 0, so useless
        self.assertEqual(summary["credited_victims_boot_total"], [3, 5])  # cumulative across this one boot
        self.assertEqual([r["credited_boot_total"] for r in summary["runs"]], [3, 5])
        self.assertIn("credited_boot_total [3, 5]", text)

    def test_boot_totals_are_the_ends_not_the_deltas(self):
        rows = [{"credited_start": 4, "credited_end": 7, "credited_boot_total": 7},
                {"credited_start": 7, "credited_end": 7, "credited_boot_total": 7}]
        self.assertEqual(e.credited_boot_totals(rows), [7, 7])

    def test_a_build_without_the_counter_still_refuses(self):
        block = FakeServe().stats()
        del block["credited_victims"]
        with mock.patch.object(e, "get_json", lambda base, path: {"prompt_cache": block}):
            with self.assertRaises(SystemExit):
                e.prompt_cache_stats("http://127.0.0.1:1")


class Completeness(unittest.TestCase):
    def test_an_incomplete_row_in_a_later_run_fails_the_recipe(self):
        # the pre-fix check read runs[0] only, so a truncated row in run 1 still returned success (OTS-632 rework)
        rc, summary, _ = run_recipe(incomplete_run=1)
        self.assertEqual(rc, 1)
        self.assertFalse(all(r["complete"] for run in summary["runs"] for r in run["rows"]))

    def test_every_run_is_checked(self):
        rc, _, _ = run_recipe(incomplete_run=None)
        self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()

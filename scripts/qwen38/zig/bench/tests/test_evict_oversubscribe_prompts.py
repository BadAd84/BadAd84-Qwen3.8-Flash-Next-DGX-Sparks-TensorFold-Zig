#!/usr/bin/env python3
"""prompt_for() is deterministic per (seed, run, label), so the `--cold-url` reference sends the same A prompt A1
sent (OTS-597, 2026-12-03: the first recipe embedded a uuid4 in every filler, so the cold boot compared a different
prompt and the cross-boot exactness check was void)."""
import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import evict_oversubscribe as e  # noqa: E402


class Prompts(unittest.TestCase):
    def test_same_seed_run_and_label_is_the_same_prompt(self):
        self.assertEqual(e.prompt_for(597, 0, "A", 9000), e.prompt_for(597, 0, "A", 9000))

    def test_a_does_not_depend_on_the_prompts_sent_before_it(self):
        # A warm boot flushes X_i before A1; a cold boot sends none. A must be the same prompt either way.
        first = e.prompt_for(597, 0, "A", 9000)
        for i in range(40):
            e.prompt_for(597, 0, f"X_{i}", 9000)
        self.assertEqual(first, e.prompt_for(597, 0, "A", 9000))

    def test_labels_runs_and_seeds_differ(self):
        self.assertNotEqual(e.prompt_for(597, 0, "F1_0", 9000), e.prompt_for(597, 0, "F1_1", 9000))
        self.assertNotEqual(e.prompt_for(597, 0, "A", 9000), e.prompt_for(597, 1, "A", 9000))
        self.assertNotEqual(e.prompt_for(597, 0, "A", 9000), e.prompt_for(598, 0, "A", 9000))

    def test_filler_is_reproducible_from_its_random(self):
        self.assertEqual(e.filler(9000, random.Random("597:0:A")), e.filler(9000, random.Random("597:0:A")))
        self.assertNotEqual(e.filler(9000, random.Random("597:0:A")), e.filler(9000, random.Random("597:0:B")))


if __name__ == "__main__":
    unittest.main()

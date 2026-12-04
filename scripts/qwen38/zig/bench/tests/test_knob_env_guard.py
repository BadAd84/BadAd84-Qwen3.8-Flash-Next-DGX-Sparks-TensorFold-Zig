"""OTS-597 0b's host test: the knob harness's override-delivery guard.

Run: python3 scripts/qwen38/zig/bench/tests/test_knob_env_guard.py
The guard lives beside the knob harness (docs/knob-receipt-2026-11-20/scripts/knob_env_guard.py);
the regression cases read the committed 2026-11-20 receipts, whose EVICT and PRICE arms carried
`differs_by: []` and measured the control twice (OTS-589 re-check).
"""
import json
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(REPO / "docs" / "knob-receipt-2026-11-20" / "scripts"))
import knob_env_guard  # noqa: E402

SCRIPTS = REPO / "docs" / "knob-receipt-2026-11-20" / "scripts"


class Dropped(unittest.TestCase):
    def test_a_delivered_override_is_silent(self):
        env = ["A=1", "TF_CACHE_EVICT=decayed_resume", "TENSORFOLD_X=0"]
        self.assertEqual(knob_env_guard.dropped("TF_CACHE_EVICT=decayed_resume", env), [])

    def test_a_dropped_override_is_named(self):
        env = ["A=1", "TENSORFOLD_X=0"]
        self.assertEqual(len(knob_env_guard.dropped("TF_CACHE_EVICT=decayed_resume", env)), 1)
        self.assertIn("outside the launcher's forward filter",
                      knob_env_guard.dropped("TF_CACHE_EVICT=decayed_resume", env)[0])

    def test_a_mismatched_value_is_named(self):
        bad = knob_env_guard.dropped("TF_X=2", ["TF_X=1"])
        self.assertEqual(len(bad), 1)
        self.assertIn("container carries TF_X=1", bad[0])

    def test_an_unset_override_still_present_is_named(self):
        self.assertEqual(len(knob_env_guard.dropped("TENSORFOLD_MEMORY_RESERVE_GIB=",
                                                    ["TENSORFOLD_MEMORY_RESERVE_GIB=10"])), 1)
        self.assertEqual(knob_env_guard.dropped("TENSORFOLD_MEMORY_RESERVE_GIB=", []), [])

    def test_no_overrides_is_never_flagged(self):
        self.assertEqual(knob_env_guard.dropped("none", []), [])
        self.assertEqual(knob_env_guard.dropped("", []), [])


class Uncovered(unittest.TestCase):
    BASE = ["TF_CACHE_EVICT=main", "TF_X=1"]

    def test_a_delivered_replace_shows_both_lines(self):
        self.assertEqual(knob_env_guard.uncovered(
            "TF_CACHE_EVICT=decayed_resume",
            ["TF_CACHE_EVICT=decayed_resume", "TF_CACHE_EVICT=main"], self.BASE), [])

    def test_a_new_name_delivered_shows_its_line(self):
        self.assertEqual(knob_env_guard.uncovered(
            "TF_NEW=1", ["TF_NEW=1"], self.BASE), [])

    def test_an_uncovered_override_is_named(self):
        self.assertEqual(knob_env_guard.uncovered(
            "TF_CACHE_EVICT=decayed_resume", [], self.BASE), ["TF_CACHE_EVICT=decayed_resume"])

    def test_an_override_equal_to_the_base_value_is_delivered(self):
        self.assertEqual(knob_env_guard.uncovered("TF_X=1", [], self.BASE), [])

    def test_no_overrides_is_never_flagged(self):
        self.assertEqual(knob_env_guard.uncovered("none", [], self.BASE), [])


class Filters(unittest.TestCase):
    def test_the_pristine_recipe_filter_drops_bare_tf_names(self):
        self.assertEqual(knob_env_guard.old_filter_drops("TF_CACHE_EVICT=decayed_resume"),
                         ["TF_CACHE_EVICT=decayed_resume"])
        self.assertEqual(knob_env_guard.old_filter_drops("TF_FLASHNEXT_DEPTH=15"), [])

    def test_the_widened_filter_carries_them(self):
        import re
        self.assertTrue(re.match(knob_env_guard.WIDENED_FILTER, "TF_CACHE_EVICT="))


class CommittedReceipts(unittest.TestCase):
    """The guard fires on the window that produced the false null and stays silent on engaged arms."""

    def test_w3_evict_arms_are_uncovered_and_chunk_solo_arms_are_not(self):
        s = json.loads((REPO / "docs/knob-receipt-2026-11-20/receipt/w3/summary.json").read_text())
        boots = {b["arm"]: b for b in s["boots"]}
        base_env = next(b["env"] for b in s["boots"] if b["arm"] == s["base_arms"][0])
        for arm in ("EVICT", "EVICTb"):
            self.assertEqual(knob_env_guard.uncovered(boots[arm]["overrides"],
                                                      boots[arm]["differs_by"], base_env),
                             ["TF_CACHE_EVICT=decayed_resume"], arm)
        for arm in ("P_16384", "P_3072", "P_16384b", "P_3072b"):
            self.assertEqual(knob_env_guard.uncovered(boots[arm]["overrides"],
                                                      boots[arm]["differs_by"], base_env), [], arm)

    def test_w2_price_arms_are_uncovered_and_reserve_arms_are_not(self):
        s = json.loads((REPO / "docs/knob-receipt-2026-11-20/receipt/w2/summary.json").read_text())
        boots = {b["arm"]: b for b in s["boots"]}
        base_env = next(b["env"] for b in s["boots"] if b["arm"] == s["base_arms"][0])
        for arm in ("PRICE", "PRICEb"):
            self.assertEqual(knob_env_guard.uncovered(boots[arm]["overrides"],
                                                      boots[arm]["differs_by"], base_env),
                             ["TF_SHARED_PRICE_LOG=1"], arm)
        for arm in ("RESERVE", "RESERVEb"):
            self.assertEqual(knob_env_guard.uncovered(boots[arm]["overrides"],
                                                      boots[arm]["differs_by"], base_env), [], arm)

    def test_the_guard_cli_fails_the_w3_summary(self):
        import subprocess
        r = subprocess.run([sys.executable, str(SCRIPTS / "knob_env_guard.py"),
                            "--check-summary",
                            str(REPO / "docs/knob-receipt-2026-11-20/receipt/w3/summary.json")],
                           capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("NOT-DELIVERED EVICT", r.stdout)
        self.assertIn("measured the control twice", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)

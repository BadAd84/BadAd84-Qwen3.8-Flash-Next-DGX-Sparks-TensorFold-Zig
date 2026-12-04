#!/usr/bin/env python3
"""size_pool() sizes the oversubscription workload from conversation-sized states only (OTS-597, 2026-12-03:
the spark6 pool held a hot 2-token entry and a 9-token one; bytes/states gave 194.6 MiB for a real ~363 MiB state,
capacity 21 instead of 10, and A was evicted before its resume on both arms)."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import evict_oversubscribe as e  # noqa: E402

MIB = 1 << 20
# the committed 2026-12-03 spark6 warm-up block (4 GiB pool, one 8,608-token state beside two tiny ones)
WARM = {"states": 3, "bytes": 612251904, "budget_bytes": 4294967296, "entries": [
    {"at": 8608, "bytes": 380631040}, {"at": 2, "bytes": 115702272}, {"at": 9, "bytes": 115918592}]}


class Sizing(unittest.TestCase):
    def test_tiny_resident_entries_do_not_halve_the_state_size(self):
        per, cap = e.size_pool(WARM)
        self.assertEqual(per, 380631040)
        self.assertEqual(cap, 9)  # (4096 MiB - 2 tiny) // 363 MiB = 10, minus one of headroom
        naive = int(WARM["budget_bytes"] // (WARM["bytes"] / WARM["states"]))
        self.assertEqual(naive, 21)  # what the first version computed

    def test_no_big_entry_falls_back_to_the_mean(self):
        per, cap = e.size_pool({"states": 2, "bytes": 200 * MIB, "budget_bytes": 1000 * MIB, "entries": []})
        self.assertEqual(per, 100 * MIB)
        self.assertEqual(cap, 9)


if __name__ == "__main__":
    unittest.main()

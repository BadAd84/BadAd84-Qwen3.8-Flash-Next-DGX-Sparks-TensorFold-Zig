#!/usr/bin/env python3
"""Unit tests for evict_replay.py (OTS-905): trace extraction, shape-faithful prompt synthesis,
replay concurrency/ordering, /stats engagement guards, cold-ref exactness, and ABBA pass rules."""
import contextlib
import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import evict_oversubscribe as eo  # noqa: E402
import evict_replay as er  # noqa: E402

GIB = 1 << 30


SAMPLE_RANK0_LINES = [
    "2026-12-04T18:00:05.000Z info: prompt cache: 14448 tokens, resumed at 0, kept 1; 4 states, 3200 MiB and 0 MiB spare of 6723 MiB (hits 10, misses 2, evicted 100, refused 0, failed 0)",
    "2026-12-04T18:00:06.000Z [tensorfold] done chatcmpl-aaaa prompt=14448 cached=0 thinking=True effort=none tokens=200 sha=1111 finish=stop rounds=10 accepted=5/10",
    "2026-12-04T18:00:10.000Z [tensorfold] done chatcmpl-prob prompt=13 cached=0 thinking=False effort=none tokens=1 sha=2222 finish=length rounds=0 accepted=0/0",
    "2026-12-04T18:00:15.000Z info: prompt cache: 16297 tokens, resumed at 14443, kept 1; 5 states, 4100 MiB and 0 MiB spare of 6723 MiB (hits 11, misses 2, evicted 102, refused 0, failed 0)",
    "2026-12-04T18:00:16.000Z [tensorfold] done chatcmpl-bbbb prompt=16297 cached=14443 thinking=True effort=none tokens=300 sha=3333 finish=stop rounds=20 accepted=10/20",
    "2026-12-04T18:00:20.000Z [tensorfold] done chatcmpl-cccc prompt=40000 cached=0 thinking=True effort=none tokens=400 sha=4444 finish=stop rounds=30 accepted=15/30",
    "2026-12-04T18:00:40.000Z info: prompt cache: 17100 tokens, resumed at 0, kept 1; 5 states, 4900 MiB and 0 MiB spare of 6723 MiB (hits 11, misses 3, evicted 110, refused 0, failed 0)",
    "2026-12-04T18:00:41.000Z [tensorfold] done chatcmpl-dddd prompt=17100 cached=0 thinking=True effort=none tokens=150 sha=5555 finish=stop rounds=12 accepted=8/12",
]


def _make_trace():
    return {
        "schema_version": er.SCHEMA_VERSION,
        "meta": {"source": "unit-test", "contains_prompt_text": False, "contains_secrets": False},
        "turns": [
            {"seq": 0, "t_offset_s": 0.0, "think_gap_s": 0.0, "conv_id": "C00", "turn_idx": 0,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 1000,
             "prev_prompt_tokens": None, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 0,
             "is_evicted_resume": False},
            {"seq": 1, "t_offset_s": 0.01, "think_gap_s": 0.0, "conv_id": "C01", "turn_idx": 0,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 20000,
             "prev_prompt_tokens": None, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 0,
             "is_evicted_resume": False},
            {"seq": 2, "t_offset_s": 0.02, "think_gap_s": 0.02, "conv_id": "C00", "turn_idx": 1,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 1500,
             "prev_prompt_tokens": 1000, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 995,
             "is_evicted_resume": False},
            {"seq": 3, "t_offset_s": 0.03, "think_gap_s": 0.02, "conv_id": "C01", "turn_idx": 1,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 22000,
             "prev_prompt_tokens": 20000, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 0,
             "is_evicted_resume": True},
        ],
    }


class TestExtraction(unittest.TestCase):
    def test_extract_links_prefix_and_evicted_resume_and_drops_probes(self):
        doc = er.extract_trace_from_rank0_lines(
            SAMPLE_RANK0_LINES, "2026-12-04T18:00:00", "2026-12-04T18:30:00", "test:rank0", skip_probes=True
        )
        # Health probe (13 tokens, 1 reply) must be filtered out; 4 real turns remain.
        self.assertEqual(doc["meta"]["requests"], 4)
        self.assertEqual(doc["meta"]["prod_evictions_delta"], 10)
        self.assertEqual(doc["meta"]["prod_budget_mib"], [6723])
        self.assertFalse(doc["meta"]["contains_prompt_text"])
        self.assertFalse(doc["meta"]["contains_secrets"])
        # Turn 0 (14448) -> Turn 1 (16297 hit 14443) -> Turn 3 (17100 evicted resume) form C00; 40000 is C01.
        turns = doc["turns"]
        self.assertEqual([t["conv_id"] for t in turns], ["C00", "C00", "C01", "C00"])
        self.assertEqual([t["turn_idx"] for t in turns], [0, 1, 0, 2])
        self.assertTrue(turns[3]["is_evicted_resume"])
        self.assertEqual(turns[3]["prev_prompt_tokens"], 16297)
        # No chatcmpl IDs leaked anywhere in serialized JSON.
        raw = json.dumps(doc)
        self.assertNotIn("chatcmpl-", raw)


class TestPromptSynthesizer(unittest.TestCase):
    def test_deterministic_and_strict_prefix_monotonic(self):
        s1 = er.PromptSynthesizer(seed=905)
        s2 = er.PromptSynthesizer(seed=905)
        tr = _make_trace()["turns"]
        p0 = s1.prompt_for_turn(tr[0])
        p2 = s1.prompt_for_turn(tr[2])
        p1 = s1.prompt_for_turn(tr[1])
        # Same seed + turn produces byte-identical prompt regardless of prior calls.
        self.assertEqual(p2, s2.prompt_for_turn(tr[2]))
        # Turn 1 of C00 strictly extends Turn 0 of C00.
        self.assertTrue(p2.startswith(p0 + "\n"))
        # Shared prefix group produces exact shared lines at the start of C00 and C01,
        # while their conversation-specific suffixes differ.
        shared_lines = p0.splitlines()[:9]
        self.assertEqual(p1.splitlines()[:9], shared_lines)
        self.assertNotEqual(p0.splitlines()[10], p1.splitlines()[10])

    def test_select_exact_sample_stratified_and_prefers_evicted_resumes(self):
        tr = _make_trace()["turns"]
        picked = er.select_exact_sample(tr, 2)
        self.assertEqual(picked, [2, 3])


class FakeReplayServe:
    def __init__(self, policy="main", budget_bytes=6 * GIB, evictions=20, credited=0,
                 fail_seq=None, corrupt_seq=None):
        self.policy = policy
        self.budget_bytes = budget_bytes
        self.evictions = evictions
        self.credited = credited
        self.fail_seq = fail_seq
        self.corrupt_seq = corrupt_seq
        self.calls = 0
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0
        self.conv_order = []

    def stats(self):
        with self.lock:
            ev = self.evictions if self.calls > 0 else 0
            cr = self.credited if self.calls > 0 else 0
            pol = {"main": ev, "decayed_resume": 0} if self.policy == "main" else {"main": 0, "decayed_resume": ev}
            return {
                "states": 4,
                "bytes": 2 * GIB,
                "budget_bytes": self.budget_bytes,
                "hits": self.calls,
                "misses": 1,
                "refused": 0,
                "failed": 0,
                "evictions_by_policy": pol,
                "credited_victims": cr,
            }

    def stream(self, base, model, prompt, max_tokens, enable_thinking=False):
        with self.lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            call_id = self.calls
            self.calls += 1
        try:
            time.sleep(0.005)
            toks = int(len(prompt.splitlines()) * er.TOKENS_PER_SYNTH_LINE)
            if self.fail_seq is not None and call_id == self.fail_seq:
                raise RuntimeError("injected timeout")
            is_cold = (base == "http://cold:1")
            sha_key = f"{len(prompt)}:{prompt[:80]}:{prompt[-40:]}"
            if self.corrupt_seq is not None and not is_cold and len(prompt.splitlines()) > 500:
                sha_key += ":corrupt"
            cached = 0 if is_cold else (int(toks * 0.9) if toks > 1200 else 0)
            return {
                "prompt_tokens": toks,
                "cached_tokens": cached,
                "completion_tokens": max_tokens,
                "ttft_s": 0.05 if cached > 0 else 1.5,
                "elapsed_s": 0.06,
                "token_sha256": f"sha-{abs(hash(sha_key)) % 100000:05d}",
                "complete": True,
            }
        finally:
            with self.lock:
                self.active -= 1


class TestReplayAndCompare(unittest.TestCase):
    def test_run_enforces_min_pool_gib_and_cold_exactness(self):
        trace = _make_trace()
        serve = FakeReplayServe(policy="decayed_resume", budget_bytes=4 * GIB, evictions=15, credited=3)
        with mock.patch.object(eo, "prompt_cache_stats", lambda base: serve.stats()), \
                mock.patch.object(er, "stream_turn", serve.stream):
            with self.assertRaises(SystemExit):
                er.run_replay("http://arm:1", "m", trace, "deadbeef", min_pool_gib=6.0)

        serve_ok = FakeReplayServe(policy="decayed_resume", budget_bytes=6 * GIB, evictions=15, credited=3)
        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(eo, "prompt_cache_stats", lambda base: serve_ok.stats()), \
                mock.patch.object(er, "stream_turn", serve_ok.stream), \
                contextlib.redirect_stdout(buf):
            out_path = os.path.join(tmp, "res.json")
            rc, res = er.run_replay(
                "http://arm:1", "m", trace, "deadbeef",
                concurrency=2, min_pool_gib=5.5, exact_sample=2,
                cold_url="http://cold:1", output=out_path,
            )
            self.assertEqual(rc, 0)
            self.assertTrue(res["complete_all"])
            self.assertTrue(res["exact_vs_cold_all"])
            self.assertEqual(res["stats_delta"]["evictions_by_policy_delta"]["decayed_resume"], 15)
            self.assertEqual(res["stats_delta"]["credited_victims_boot_total"], 3)
            self.assertTrue(os.path.exists(out_path))

    def test_run_fails_loudly_on_error_turn(self):
        trace = _make_trace()
        serve = FakeReplayServe(policy="main", budget_bytes=6 * GIB, fail_seq=1)
        buf = io.StringIO()
        with mock.patch.object(eo, "prompt_cache_stats", lambda base: serve.stats()), \
                mock.patch.object(er, "stream_turn", serve.stream), \
                contextlib.redirect_stdout(buf):
            rc, res = er.run_replay("http://arm:1", "m", trace, "deadbeef", concurrency=1, serial_reverify=False)
        self.assertEqual(rc, 1)
        self.assertFalse(res["complete_all"])

    def _arm_doc(self, policy, p50, p95, hit_rate, cached_ratio, cell_p50,
                 ev_main=0, ev_dec=0, credited=0, sha="sha-ok", budget=6 * GIB):
        return {
            "trace_sha256": "trace-abc",
            "complete_all": True,
            "pool_budget_bytes": budget,
            "config": {"concurrency": 8},
            "stats_delta": {
                "evictions_by_policy_delta": {"main": ev_main, "decayed_resume": ev_dec},
                "credited_victims_boot_total": credited,
            },
            "metrics": {
                "resumed_turns": {
                    "ttft_p50_s": p50,
                    "ttft_p95_s": p95,
                    "resumed_hit_rate": hit_rate,
                    "cached_token_ratio": cached_ratio,
                },
                "resumed_by_stratum": {
                    "lt16k": {"ttft_p50_s": cell_p50},
                    "16k_48k": {"ttft_p50_s": cell_p50},
                },
            },
            "rows": [{"seq": 2, "token_sha256": sha}],
            "serial_exact_probes": {"2": {"token_sha256": sha}},
        }

    def test_evaluate_abba_pass_fail_and_invalid(self):
        cold = {"complete_all": True, "items": [{"seq": 2, "token_sha256": "sha-ok"}]}
        a1 = self._arm_doc("main", 1.00, 18.0, 0.70, 0.68, 1.00, ev_main=200, ev_dec=0, credited=0)
        a2 = self._arm_doc("main", 1.05, 18.5, 0.71, 0.69, 1.04, ev_main=205, ev_dec=0, credited=0)
        b1 = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85, ev_main=0, ev_dec=190, credited=12)
        b2 = self._arm_doc("decayed_resume", 0.88, 8.2, 0.81, 0.79, 0.88, ev_main=0, ev_dec=192, credited=11)

        rc, rep = er.evaluate_abba([a1, a2], [b1, b2], cold_doc=cold)
        self.assertEqual(rc, 0)
        self.assertEqual(rep["verdict"], "PASS")

        # Missing cold-ref without waiver must be INVALID (no silent exactness skip).
        rc_nocold, rep_nocold = er.evaluate_abba([a1, a2], [b1, b2], cold_doc=None)
        self.assertEqual(rc_nocold, 2)
        self.assertEqual(rep_nocold["verdict"], "INVALID")

        # Exactness mismatch must FAIL.
        b_bad_sha = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                                  ev_main=0, ev_dec=190, credited=12, sha="sha-WRONG")
        rc_ex, rep_ex = er.evaluate_abba([a1, a2], [b1, b_bad_sha], cold_doc=cold)
        self.assertEqual(rc_ex, 10)
        self.assertEqual(rep_ex["verdict"], "FAIL")

        # Cell regression beyond A-vs-A noise floor must FAIL.
        b_slow = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 1.25,
                               ev_main=0, ev_dec=190, credited=12)
        rc_cell, rep_cell = er.evaluate_abba([a1, a2], [b_slow, b_slow], cold_doc=cold)
        self.assertEqual(rc_cell, 10)
        self.assertEqual(rep_cell["verdict"], "FAIL")

        # Zero credited_victims on B must be INVALID (engagement failure).
        b_unengaged = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                                    ev_main=0, ev_dec=190, credited=0)
        rc_eng, rep_eng = er.evaluate_abba([a1, a2], [b1, b_unengaged], cold_doc=cold)
        self.assertEqual(rc_eng, 2)
        self.assertEqual(rep_eng["verdict"], "INVALID")

        # Pool budget mismatch across boots must be INVALID.
        b_small_pool = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                                     ev_main=0, ev_dec=190, credited=12, budget=4 * GIB)
        rc_pool, rep_pool = er.evaluate_abba([a1, a2], [b1, b_small_pool], cold_doc=cold)
        self.assertEqual(rc_pool, 2)
        self.assertEqual(rep_pool["verdict"], "INVALID")

    def test_committed_real_traffic_trace_is_valid_and_zero_content(self):
        trace_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "traces", "qwen38-real-20261204T1800Z.json",
        )
        doc, sha = er.load_trace(trace_path)
        self.assertEqual(len(sha), 64)
        self.assertEqual(doc["meta"]["requests"], 130)
        self.assertFalse(doc["meta"]["contains_prompt_text"])
        self.assertFalse(doc["meta"]["contains_secrets"])
        raw = json.dumps(doc)
        self.assertNotIn("chatcmpl-", raw)
        sample = er.select_exact_sample(doc["turns"], 8)
        self.assertEqual(len(sample), 8)
        strata_hit = {er.stratum_for(t["prompt_tokens"]) for t in doc["turns"] if t["seq"] in sample}
        self.assertEqual(strata_hit, {"lt16k", "16k_48k", "48k_80k", "ge80k"})


if __name__ == "__main__":
    unittest.main()

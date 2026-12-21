#!/usr/bin/env python3
"""Unit tests for evict_replay.py (OTS-905): tree/branching trace extraction, shape-faithful
prompt synthesis, prod-env preflight diff, replay concurrency/ordering, /stats engagement guards,
cold-ref exactness, and ABBA pass/invalid/warning rules."""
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
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "..", ".."))
PROD_ENV_PATH = os.path.join(REPO_ROOT, "scripts", "qwen38", "zig", "target", "env", "prod.env")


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

# Interleaved A/B branching off one 7,612-token root (mirrors the D1 defect pattern):
# seq 0: root (7612)
# seq 1: branch A turn 1 (11391, cached 7607) -> parent 0
# seq 2: branch B turn 1 ( 9223, cached 7607) -> parent 0 (shrinks chronologically vs seq 1)
# seq 3: branch A turn 2 (35616, cached 11386) -> parent 1
# seq 4: branch B turn 2 (16650, cached  9218) -> parent 2 (shrinks chronologically vs seq 3)
# seq 5: branch B turn 3 (26978, cached 16645) -> parent 4 (16645 < 0.5 * 35616, MUST still be a hit vs parent 4)
INTERLEAVED_BRANCH_LINES = [
    "2026-12-04T18:04:10.000Z [tensorfold] done chatcmpl-r0 prompt=7612 cached=0 thinking=True effort=none tokens=200 sha=a0 finish=stop rounds=10 accepted=5/10",
    "2026-12-04T18:04:20.000Z [tensorfold] done chatcmpl-a1 prompt=11391 cached=7607 thinking=True effort=none tokens=200 sha=a1 finish=stop rounds=10 accepted=5/10",
    "2026-12-04T18:04:25.000Z [tensorfold] done chatcmpl-b1 prompt=9223 cached=7607 thinking=True effort=none tokens=200 sha=b1 finish=stop rounds=10 accepted=5/10",
    "2026-12-04T18:04:30.000Z [tensorfold] done chatcmpl-a2 prompt=35616 cached=11386 thinking=True effort=none tokens=200 sha=a2 finish=stop rounds=10 accepted=5/10",
    "2026-12-04T18:04:35.000Z [tensorfold] done chatcmpl-b2 prompt=16650 cached=9218 thinking=True effort=none tokens=200 sha=b2 finish=stop rounds=10 accepted=5/10",
    "2026-12-04T18:04:40.000Z [tensorfold] done chatcmpl-b3 prompt=26978 cached=16645 thinking=True effort=none tokens=200 sha=b3 finish=stop rounds=10 accepted=5/10",
]


def _make_trace():
    return {
        "schema_version": er.SCHEMA_VERSION,
        "meta": {"source": "unit-test", "contains_prompt_text": False, "contains_secrets": False},
        "turns": [
            {"seq": 0, "t_offset_s": 0.0, "think_gap_s": 0.0, "conv_id": "C00", "branch_id": "C00.b0",
             "resume_parent_seq": None, "turn_idx": 0,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 1000,
             "prev_prompt_tokens": None, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 0,
             "is_evicted_resume": False},
            {"seq": 1, "t_offset_s": 0.01, "think_gap_s": 0.0, "conv_id": "C01", "branch_id": "C01.b0",
             "resume_parent_seq": None, "turn_idx": 0,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 20000,
             "prev_prompt_tokens": None, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 0,
             "is_evicted_resume": False},
            {"seq": 2, "t_offset_s": 0.02, "think_gap_s": 0.02, "conv_id": "C00", "branch_id": "C00.b0",
             "resume_parent_seq": 0, "turn_idx": 1,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 1500,
             "prev_prompt_tokens": 1000, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 995,
             "is_evicted_resume": False},
            {"seq": 3, "t_offset_s": 0.03, "think_gap_s": 0.02, "conv_id": "C01", "branch_id": "C01.b0",
             "resume_parent_seq": 1, "turn_idx": 1,
             "shared_prefix_group": "sys", "shared_prefix_tokens": 200, "prompt_tokens": 22000,
             "prev_prompt_tokens": 20000, "reply_tokens": 16, "thinking": False, "prod_cached_tokens": 0,
             "is_evicted_resume": True},
        ],
    }


class TestExtractionAndBranching(unittest.TestCase):
    def test_extract_links_prefix_and_evicted_resume_and_drops_probes(self):
        doc = er.extract_trace_from_rank0_lines(
            SAMPLE_RANK0_LINES, "2026-12-04T18:00:00", "2026-12-04T18:30:00", "test:rank0", skip_probes=True
        )
        self.assertEqual(doc["meta"]["requests"], 4)
        self.assertEqual(doc["meta"]["prod_evictions_delta"], 10)
        self.assertEqual(doc["meta"]["prod_budget_mib"], [6723])
        self.assertFalse(doc["meta"]["contains_prompt_text"])
        self.assertFalse(doc["meta"]["contains_secrets"])
        turns = doc["turns"]
        self.assertEqual([t["conv_id"] for t in turns], ["C00", "C00", "C01", "C00"])
        self.assertEqual([t["resume_parent_seq"] for t in turns], [None, 0, None, 1])
        self.assertEqual([t["turn_idx"] for t in turns], [0, 1, 0, 2])
        self.assertTrue(turns[3]["is_evicted_resume"])
        self.assertEqual(turns[3]["prev_prompt_tokens"], 16297)
        self.assertNotIn("chatcmpl-", json.dumps(doc))

    def test_interleaved_ab_branches_keep_distinct_prefixes_and_parent_hit_metrics(self):
        # D1 regression test: two interleaved branches off one 7,612-token root must NOT collapse
        # into one linear stream or compute RESUMED_HIT_FRACTION against the other branch.
        doc = er.extract_trace_from_rank0_lines(
            INTERLEAVED_BRANCH_LINES, "2026-12-04T18:00:00", "2026-12-04T18:30:00", "test:branch", skip_probes=True
        )
        turns = doc["turns"]
        self.assertEqual(doc["meta"]["conversations"], 1)
        self.assertEqual(doc["meta"]["branches"], 2)
        self.assertEqual(doc["meta"]["fork_nodes"], 1)
        self.assertEqual([t["resume_parent_seq"] for t in turns], [None, 0, 0, 1, 2, 4])
        self.assertEqual([t["branch_id"] for t in turns], ["C00.b0", "C00.b0", "C00.b1", "C00.b0", "C00.b1", "C00.b1"])
        self.assertEqual([t["prev_prompt_tokens"] for t in turns], [None, 7612, 7612, 11391, 9223, 16650])

        synth = er.PromptSynthesizer(seed=905, turns=turns)
        p0 = synth.prompt_for_turn(turns[0])
        pa1 = synth.prompt_for_turn(turns[1])
        pb1 = synth.prompt_for_turn(turns[2])
        pa2 = synth.prompt_for_turn(turns[3])
        pb2 = synth.prompt_for_turn(turns[4])
        pb3 = synth.prompt_for_turn(turns[5])

        # Both branches share the exact root prompt, and diverge immediately on the first appended line.
        self.assertTrue(pa1.startswith(p0 + "\n"))
        self.assertTrue(pb1.startswith(p0 + "\n"))
        root_len = len(p0.splitlines())
        self.assertNotEqual(pa1.splitlines()[root_len], pb1.splitlines()[root_len])
        # Branch B is NEVER a prefix of Branch A (evicting A cannot spuriously recover from B).
        self.assertFalse(pa1.startswith(pb1))
        self.assertFalse(pa2.startswith(pb2))
        # Within each branch, every child strictly extends its own parent.
        self.assertTrue(pa2.startswith(pa1 + "\n"))
        self.assertTrue(pb2.startswith(pb1 + "\n"))
        self.assertTrue(pb3.startswith(pb2 + "\n"))

        # Hit metric check: seq 5 (cached=16645 against parent seq 4's 16650, even though seq 3 was 35616)
        # MUST be counted as a resumed hit (16645 >= 0.5 * 16650).
        rows = [
            {
                "seq": t["seq"],
                "turn_idx": t["turn_idx"],
                "resume_parent_seq": t["resume_parent_seq"],
                "target_prompt_tokens": t["prompt_tokens"],
                "prev_prompt_tokens": t["prev_prompt_tokens"],
                "prompt_tokens": t["prompt_tokens"],
                "cached_tokens": t["prod_cached_tokens"],
                "ttft_s": 0.5,
                "complete": True,
                "error": None,
                "is_evicted_resume": False,
            }
            for t in turns
        ]
        summary = er.summarize_rows(rows)
        self.assertEqual(summary["resumed_turns"]["resumed_count"], 5)
        self.assertEqual(summary["resumed_turns"]["resumed_hit_count"], 5)
        self.assertEqual(summary["resumed_turns"]["resumed_hit_rate"], 1.0)


class TestPromptSynthesizer(unittest.TestCase):
    def test_deterministic_and_strict_prefix_monotonic(self):
        tr = _make_trace()["turns"]
        s1 = er.PromptSynthesizer(seed=905, turns=tr)
        s2 = er.PromptSynthesizer(seed=905, turns=tr)
        p0 = s1.prompt_for_turn(tr[0])
        p2 = s1.prompt_for_turn(tr[2])
        p1 = s1.prompt_for_turn(tr[1])
        self.assertEqual(p2, s2.prompt_for_turn(tr[2]))
        self.assertTrue(p2.startswith(p0 + "\n"))
        shared_lines = p0.splitlines()[:9]
        self.assertEqual(p1.splitlines()[:9], shared_lines)
        self.assertNotEqual(p0.splitlines()[10], p1.splitlines()[10])

    def test_select_exact_sample_stratified_and_prefers_evicted_resumes(self):
        tr = _make_trace()["turns"]
        picked = er.select_exact_sample(tr, 2)
        self.assertEqual(picked, [2, 3])


class TestCheckEnvPreflight(unittest.TestCase):
    def _build_valid_main_env(self, arm="decayed_resume"):
        prod = er.parse_prod_env_section1(PROD_ENV_PATH)
        env = dict(prod)
        env.pop("TF_FLASHNEXT_MTP_FP8", None)
        env["TENSORFOLD_CUDA_KERNELS"] = "native"
        env["TF_FLASHNEXT_KV_PAGES"] = "4096"
        env["TF_FLASHNEXT_MTP_WEIGHTS"] = "mxfp8"
        env["TF_FLASHNEXT_HC_Q12"] = "0"
        env["TF_CACHE_EVICT"] = arm
        return env, prod

    def test_full_prod_block_plus_documented_main_overrides_passes(self):
        env, prod = self._build_valid_main_env("decayed_resume")
        self.assertEqual(er.check_arm_env_against_prod(env, prod, "decayed_resume"), [])

    def test_missing_prompt_cache_or_flashnext_knobs_fail_loudly(self):
        env, prod = self._build_valid_main_env("main")
        # Names the r2 production record (OTS-2013) carries in these prefixes. The zmerge8 record's
        # PROMPT_CACHE_WHOLE, PROMPT_CACHE_WHOLE_MIN and MULTI_LRU have no reader in the r2 engine and are gone.
        gone = ["TENSORFOLD_PROMPT_CACHE_KEEP_OTHERS", "TENSORFOLD_WARM_TURNS", "TF_FLASHNEXT_CHUNK",
                "TF_FLASHNEXT_WINDOW_CHECK"]
        for name in gone:
            self.assertIn(name, prod, f"{name} is no longer a carried row of prod.env; pick another")
            del env[name]
        problems = er.check_arm_env_against_prod(env, prod, "main")
        joined = "\n".join(problems)
        for name in gone:
            self.assertIn(name, joined)

    def test_wrong_arm_or_extra_knob_fails_loudly(self):
        env, prod = self._build_valid_main_env("main")
        env["TF_FLASHNEXT_BOGUS_KNOB"] = "1"
        problems = er.check_arm_env_against_prod(env, prod, "decayed_resume")
        joined = "\n".join(problems)
        self.assertIn("TF_CACHE_EVICT", joined)
        self.assertIn("TF_FLASHNEXT_BOGUS_KNOB", joined)


class FakeReplayServe:
    def __init__(self, policy="main", budget_bytes=6 * GIB, evictions=20, credited=0,
                 fail_seq=None):
        self.policy = policy
        self.budget_bytes = budget_bytes
        self.evictions = evictions
        self.credited = credited
        self.fail_seq = fail_seq
        self.calls = 0
        self.lock = threading.Lock()
        self.active = 0
        self.max_active = 0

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
                 ev_main=0, ev_dec=0, credited=0, sha="sha-ok", serial_sha=None,
                 budget=6500 * (1 << 20), cfg_overrides=None):
        cfg = {
            "concurrency": 8,
            "seed": 905,
            "reply_tokens": 16,
            "time_scale": 0.0,
            "thinking_mode": "off",
            "exact_sample": [2],
        }
        if cfg_overrides:
            cfg.update(cfg_overrides)
        return {
            "trace_sha256": "trace-abc",
            "complete_all": True,
            "pool_budget_bytes": budget,
            "config": cfg,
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
            "serial_exact_probes": {"2": {"token_sha256": serial_sha if serial_sha is not None else sha}},
        }

    def test_evaluate_abba_pass_fail_and_invalid(self):
        cold = {"complete_all": True, "trace_sha256": "trace-abc", "items": [{"seq": 2, "token_sha256": "sha-ok"}]}
        a1 = self._arm_doc("main", 1.00, 18.0, 0.70, 0.68, 1.00, ev_main=200, ev_dec=0, credited=0)
        a2 = self._arm_doc("main", 1.05, 18.5, 0.71, 0.69, 1.04, ev_main=205, ev_dec=0, credited=0)
        b1 = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85, ev_main=0, ev_dec=190, credited=12)
        b2 = self._arm_doc("decayed_resume", 0.88, 8.2, 0.81, 0.79, 0.88, ev_main=0, ev_dec=192, credited=11)

        rc, rep = er.evaluate_abba([a1, a2], [b1, b2], cold_doc=cold, min_pool_gib=6.0)
        self.assertEqual(rc, 0)
        self.assertEqual(rep["verdict"], "PASS")
        self.assertEqual(rep["warnings"], [])

        # Missing cold-ref without waiver must be INVALID.
        rc_nocold, rep_nocold = er.evaluate_abba([a1, a2], [b1, b2], cold_doc=None, min_pool_gib=6.0)
        self.assertEqual(rc_nocold, 2)
        self.assertEqual(rep_nocold["verdict"], "INVALID")

        # Exactness mismatch must FAIL.
        b_bad_sha = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                                  ev_main=0, ev_dec=190, credited=12, sha="sha-WRONG")
        rc_ex, rep_ex = er.evaluate_abba([a1, a2], [b1, b_bad_sha], cold_doc=cold, min_pool_gib=6.0)
        self.assertEqual(rc_ex, 10)
        self.assertEqual(rep_ex["verdict"], "FAIL")

        # Cell regression beyond A-vs-A noise floor must FAIL.
        b_slow = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 1.25,
                               ev_main=0, ev_dec=190, credited=12)
        rc_cell, rep_cell = er.evaluate_abba([a1, a2], [b_slow, b_slow], cold_doc=cold, min_pool_gib=6.0)
        self.assertEqual(rc_cell, 10)
        self.assertEqual(rep_cell["verdict"], "FAIL")

        # Zero credited_victims on B must be INVALID (engagement failure).
        b_unengaged = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                                    ev_main=0, ev_dec=190, credited=0)
        rc_eng, rep_eng = er.evaluate_abba([a1, a2], [b1, b_unengaged], cold_doc=cold, min_pool_gib=6.0)
        self.assertEqual(rc_eng, 2)
        self.assertEqual(rep_eng["verdict"], "INVALID")

        # Pool budget drift across boots must be INVALID.
        b_small_pool = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                                     ev_main=0, ev_dec=190, credited=12, budget=4 * GIB)
        rc_pool, rep_pool = er.evaluate_abba([a1, a2], [b1, b_small_pool], cold_doc=cold, min_pool_gib=0.0)
        self.assertEqual(rc_pool, 2)
        self.assertEqual(rep_pool["verdict"], "INVALID")

    def test_evaluate_abba_d3_zero_budget_min_pool_and_config_mismatch(self):
        cold = {"complete_all": True, "trace_sha256": "trace-abc", "items": [{"seq": 2, "token_sha256": "sha-ok"}]}
        a1 = self._arm_doc("main", 1.00, 18.0, 0.70, 0.68, 1.00, ev_main=200, credited=0)
        a2 = self._arm_doc("main", 1.05, 18.5, 0.71, 0.69, 1.04, ev_main=205, credited=0)
        b1 = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85, ev_dec=190, credited=12)

        # Zero pool_budget_bytes must NEVER skip pool checks: must be INVALID.
        b_zero = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85, ev_dec=190, credited=12, budget=0)
        rc_z, rep_z = er.evaluate_abba([a1, a2], [b1, b_zero], cold_doc=cold)
        self.assertEqual(rc_z, 2)
        self.assertIn("zero pool_budget_bytes", " ".join(rep_z["invalid_reasons"]))

        # All boots at 4 GiB (< --min-pool-gib 6.0) must be INVALID even when drift is 0%.
        a1_4 = self._arm_doc("main", 1.00, 18.0, 0.70, 0.68, 1.00, ev_main=200, budget=4 * GIB)
        a2_4 = self._arm_doc("main", 1.05, 18.5, 0.71, 0.69, 1.04, ev_main=205, budget=4 * GIB)
        b1_4 = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85, ev_dec=190, credited=12, budget=4 * GIB)
        b2_4 = self._arm_doc("decayed_resume", 0.88, 8.2, 0.81, 0.79, 0.88, ev_dec=192, credited=11, budget=4 * GIB)
        rc_min, rep_min = er.evaluate_abba([a1_4, a2_4], [b1_4, b2_4], cold_doc=cold, min_pool_gib=6.0)
        self.assertEqual(rc_min, 2)
        self.assertIn("--min-pool-gib", " ".join(rep_min["invalid_reasons"]))

        # Config mismatch (reply_tokens or seed or concurrency differing on one boot) must be INVALID.
        b_cfg = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                              ev_dec=190, credited=12, cfg_overrides={"reply_tokens": 32})
        rc_cfg, rep_cfg = er.evaluate_abba([a1, a2], [b1, b_cfg], cold_doc=cold, min_pool_gib=6.0)
        self.assertEqual(rc_cfg, 2)
        self.assertIn("config mismatch", " ".join(rep_cfg["invalid_reasons"]))

    def test_evaluate_abba_records_direct_c8_mismatches_and_warns_when_b_exceeds_a(self):
        # Advisory check: B has a direct C=8 mismatch rescued by serial fallback, while A has 0.
        cold = {"complete_all": True, "trace_sha256": "trace-abc", "items": [{"seq": 2, "token_sha256": "sha-ok"}]}
        a1 = self._arm_doc("main", 1.00, 18.0, 0.70, 0.68, 1.00, ev_main=200, credited=0)
        a2 = self._arm_doc("main", 1.05, 18.5, 0.71, 0.69, 1.04, ev_main=205, credited=0)
        b1 = self._arm_doc("decayed_resume", 0.85, 8.0, 0.82, 0.80, 0.85,
                           ev_dec=190, credited=12, sha="sha-batch-flip", serial_sha="sha-ok")
        b2 = self._arm_doc("decayed_resume", 0.88, 8.2, 0.81, 0.79, 0.88, ev_dec=192, credited=11)

        rc, rep = er.evaluate_abba([a1, a2], [b1, b2], cold_doc=cold, min_pool_gib=6.0)
        self.assertEqual(rc, 0)
        self.assertEqual(rep["exact_summary"]["B1"]["direct_mismatch_count"], 1)
        self.assertEqual(rep["exact_summary"]["A1"]["direct_mismatch_count"], 0)
        self.assertTrue(any("direct C=8 exactness mismatches higher on B than A" in w for w in rep["warnings"]))

    def test_committed_real_traffic_trace_is_valid_tree_and_zero_content(self):
        trace_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "traces", "qwen38-real-20261204T1800Z.json",
        )
        doc, sha = er.load_trace(trace_path)
        self.assertEqual(doc["schema_version"], 2)
        self.assertEqual(len(sha), 64)
        self.assertEqual(doc["meta"]["requests"], 130)
        self.assertFalse(doc["meta"]["contains_prompt_text"])
        self.assertFalse(doc["meta"]["contains_secrets"])
        self.assertNotIn("chatcmpl-", json.dumps(doc))
        # Every resumed turn must have resume_parent_seq and non-shrinking length vs its parent.
        turns = doc["turns"]
        resumed = [t for t in turns if t["resume_parent_seq"] is not None]
        self.assertEqual(len(resumed), doc["meta"]["resumed_turns"])
        for t in resumed:
            self.assertGreaterEqual(t["prompt_tokens"], t["prev_prompt_tokens"])
            self.assertIn(t["link_method"], ("cache_hit", "timing_evict_resume"))
        # Meta records link_methods and per-link evicted_resume_links_detail with method and candidate count.
        detail = doc["meta"]["evicted_resume_links_detail"]
        self.assertEqual(len(detail), doc["meta"]["evicted_resume_links"])
        self.assertEqual(doc["meta"]["ct105_timing_joined"], 130)
        self.assertEqual(doc["meta"]["ambiguous_unlinked_roots"], 0)
        for item in detail:
            self.assertEqual(item["method"], "timing_evict_resume")
            self.assertGreaterEqual(item["candidates"], 1)
        sample = er.select_exact_sample(turns, 8)
        self.assertEqual(sample, [40, 43, 94, 102, 113, 120, 121, 129])
        strata_hit = {er.stratum_for(t["prompt_tokens"]) for t in turns if t["seq"] in sample}
        self.assertEqual(strata_hit, {"lt16k", "16k_48k", "48k_80k", "ge80k"})

    def test_ct105_timing_pins_three_verified_pairs_and_no_timing_refuses_ambiguous_guess(self):
        # 1. Pin the three CT105-verified evicted-resume pairs on the committed trace (D6):
        #    41,321 -> 43,936 (0.164 s), 84,664 -> 85,626 (0.319 s), 53,869 -> 54,094 (0.046 s).
        trace_path = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "..", "traces", "qwen38-real-20261204T1800Z.json",
        )
        doc, _ = er.load_trace(trace_path)
        for candidate_doc in (doc, er.rebuild_trace_doc(doc)):
            turns = candidate_doc["turns"]
            by_seq = {t["seq"]: t for t in turns}
            for parent_p, child_p in ((41321, 43936), (84664, 85626), (53869, 54094)):
                matches = [t for t in turns if t["prompt_tokens"] == child_p]
                self.assertEqual(len(matches), 1)
                ch = matches[0]
                self.assertIsNotNone(ch["resume_parent_seq"])
                par = by_seq[ch["resume_parent_seq"]]
                self.assertEqual(par["prompt_tokens"], parent_p)
                self.assertEqual(ch["link_method"], "timing_evict_resume")
                self.assertEqual(ch["link_candidates"], 1)
                self.assertLess(ch["link_gap_s"], 1.0)

        # 2. Without CT105 timing, a cold miss with >1 eligible leaf candidate MUST stay a root
        #    (root_ambiguous_no_timing), never guess by growth.
        #    seq 0 (20000) and seq 1 (19500, smaller so it cannot attach to seq 0) are two independent
        #    leaves; seq 2 (22000) could follow either, so it must remain unlinked.
        ambig_rows = [
            {"t_offset_s": 0.0, "prompt_tokens": 20000, "prod_cached_tokens": 0, "reply_tokens": 500, "thinking": True},
            {"t_offset_s": 5.0, "prompt_tokens": 19500, "prod_cached_tokens": 0, "reply_tokens": 500, "thinking": True},
            {"t_offset_s": 20.0, "prompt_tokens": 22000, "prod_cached_tokens": 0, "reply_tokens": 500, "thinking": True},
        ]
        turns_nt, stats_nt = er.build_trace_tree(ambig_rows)
        self.assertIsNone(turns_nt[2]["resume_parent_seq"])
        self.assertEqual(turns_nt[2]["link_method"], "root_ambiguous_no_timing")
        self.assertEqual(turns_nt[2]["link_candidates"], 2)
        self.assertEqual(stats_nt["ambiguous_unlinked_roots"], 1)
        self.assertEqual(stats_nt["evicted_resume_links"], 0)

        # 3. With CT105 timing, global best-first matches 53,869 -> 54,094 by 0.046 s start-after-end gap
        #    even when a competing leaf (43,936) is closer in growth-vs-reply or finishes later.
        timed_rows = [
            {"t_offset_s": 0.0, "start_offset_s": 0.0, "end_offset_s": 310.097,
             "prompt_tokens": 53869, "prod_cached_tokens": 53088, "reply_tokens": 7616, "thinking": True},
            {"t_offset_s": 185.0, "start_offset_s": 185.375, "end_offset_s": 514.640,
             "prompt_tokens": 43936, "prod_cached_tokens": 0, "reply_tokens": 4045, "thinking": True},
            {"t_offset_s": 310.143, "start_offset_s": 310.143, "end_offset_s": 651.326,
             "prompt_tokens": 54094, "prod_cached_tokens": 0, "reply_tokens": 2919, "thinking": True},
        ]
        turns_t, stats_t = er.build_trace_tree(timed_rows)
        self.assertEqual(turns_t[2]["prompt_tokens"], 54094)
        self.assertEqual(turns_t[2]["resume_parent_seq"], 0)
        self.assertEqual(turns_t[2]["prev_prompt_tokens"], 53869)
        self.assertEqual(turns_t[2]["link_method"], "timing_evict_resume")
        self.assertEqual(turns_t[2]["link_candidates"], 1)
        self.assertAlmostEqual(turns_t[2]["link_gap_s"], 0.046, places=3)
        self.assertEqual(stats_t["evicted_resume_links"], 1)


if __name__ == "__main__":
    unittest.main()

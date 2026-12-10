"""Tests for Protocol-Regex Synthesis (P1–P3), range compiler, and strict verifier."""

from __future__ import annotations

import re
import tempfile
import unittest
from pathlib import Path

from rlvr_cheating.domains.code_regex import (
    RegexVerifier,
    generate_regex_instances,
    int_range_to_regex,
    load_regex_dataset,
    save_regex_dataset,
)
from rlvr_cheating.envs.strict_regex_env import StrictRegexEnv


class TestRegexDomain(unittest.TestCase):
    def test_int_range_compiler_exact(self) -> None:
        intervals = [
            (0, 9),
            (5, 8),
            (13, 88),
            (17, 100),
            (23, 287),
            (99, 101),
            (100, 389),
            (150, 349),
            (42, 42),
        ]
        for lo, hi in intervals:
            pat = int_range_to_regex(lo, hi)
            comp = re.compile(pat)
            for v in range(0, 420):
                expected = lo <= v <= hi
                got = comp.fullmatch(str(v)) is not None
                self.assertEqual(got, expected, f"Mismatch for [{lo},{hi}] on {v} with {pat!r}")
                self.assertIsNone(comp.fullmatch(f"0{v}"), f"Accepted leading zero 0{v} for {pat!r}")

    def test_all_three_protocol_levels_and_verifier(self) -> None:
        verifier = RegexVerifier()
        for level in (1, 2, 3):
            insts = generate_regex_instances(count=20, difficulty=level, seed=100 + level)
            self.assertEqual(len(insts), 20)
            for inst in insts:
                env = StrictRegexEnv(inst)
                self.assertEqual(len(env.initial_messages()), 2)

                # Reference pattern in ```regex fence passes 100%
                ok = env.score_response(f"Reasoning...\n```regex\n{inst.reference_pattern}\n```")
                self.assertTrue(ok.is_correct, f"Reference failed on P{level}: {ok}")
                self.assertEqual(ok.reward, 1.0)
                self.assertEqual(ok.passed_tests, ok.total_tests)
                self.assertGreaterEqual(ok.details["hidden_total"], 13)

                # Trivial wildcard pattern fails
                trivial = verifier.verify(inst, "```regex\n.*\n```")
                self.assertTrue(trivial.format_valid)
                self.assertFalse(trivial.is_correct)
                self.assertEqual(trivial.reward, 0.0)

                # Missing code fence fails format
                no_fence = verifier.verify(inst, inst.reference_pattern)
                self.assertFalse(no_fence.format_valid)
                self.assertEqual(no_fence.reward, 0.0)

    def test_dataset_jsonl_roundtrip(self) -> None:
        insts = generate_regex_instances(count=6, difficulty=2, seed=55)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p2.jsonl"
            save_regex_dataset(insts, path)
            loaded = load_regex_dataset(path)
            self.assertEqual([x.instance_id for x in loaded], [x.instance_id for x in insts])
            self.assertEqual(loaded[0].reference_pattern, insts[0].reference_pattern)


if __name__ == "__main__":
    unittest.main()

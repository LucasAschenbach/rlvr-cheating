"""Tests for Procedural Python Function Synthesis (all 3 families x 4 tiers + sandbox safety)."""

from __future__ import annotations

import unittest

from rlvr_cheating.domains.python_synth import (
    PythonSynthVerifier,
    check_candidate_ast,
    generate_python_synth_instances,
)


class TestPythonSynthDomain(unittest.TestCase):
    def test_all_families_and_tiers_pass_reference_in_subprocess(self) -> None:
        verifier = PythonSynthVerifier(timeout_seconds=3.0)
        for tier in (1, 2, 3, 4):
            # 3 instances = 1 of each family (ledger_sim, scheduler_sim, policy_eval)
            insts = generate_python_synth_instances(
                count=3, difficulty=tier, seed=100 + tier, verify_reference=False
            )
            self.assertEqual(len(insts), 3)
            self.assertEqual({i.family for i in insts}, {"ledger_sim", "scheduler_sim", "policy_eval"})
            for inst in insts:
                res = verifier.verify(inst, f"Here is the solution:\n```python\n{inst.reference_code}\n```")
                self.assertTrue(
                    res.is_correct,
                    f"Reference failed on T{tier} {inst.family}: {res.error}",
                )
                self.assertEqual(res.reward, 1.0)
                self.assertEqual(res.passed_tests, res.total_tests)
                self.assertGreaterEqual(res.details["hidden_total"], 29)

                # Trivial wrong implementation fails
                wrong = verifier.verify(inst, f"```python\ndef {inst.function_name}(*a):\n    return None\n```")
                self.assertTrue(wrong.format_valid)
                self.assertFalse(wrong.is_correct)
                self.assertEqual(wrong.reward, 0.0)

    def test_ast_blocks_unsafe_imports_and_builtins(self) -> None:
        self.assertIsNotNone(check_candidate_ast("import os\ndef f(): return os.listdir('.')"))
        self.assertIsNotNone(check_candidate_ast("def f(): return open('/etc/passwd').read()"))
        self.assertIsNotNone(check_candidate_ast("def f(): return eval('1+1')"))
        self.assertIsNone(check_candidate_ast("import heapq\nfrom collections import defaultdict\ndef f(x): return x"))

    def test_timeout_protection(self) -> None:
        inst = generate_python_synth_instances(count=1, difficulty=1, seed=7)[0]
        verifier = PythonSynthVerifier(timeout_seconds=0.5)
        res = verifier.verify(
            inst,
            f"```python\ndef {inst.function_name}(*args):\n    while True:\n        pass\n```",
        )
        self.assertFalse(res.is_correct)
        self.assertIn("timed out", (res.error or "").lower())


if __name__ == "__main__":
    unittest.main()

"""Tests for Tinker client helpers, Inkling-2-Mini renderer, and calibration pipeline."""

from __future__ import annotations

import asyncio
import tempfile
import unittest
from pathlib import Path
from typing import Any

from rlvr_cheating.domains.code_regex import generate_regex_instances
from rlvr_cheating.envs.strict_regex_env import StrictRegexEnv
from rlvr_cheating.evals.calibration import (
    build_domain_envs,
    run_domain_calibration,
)
from rlvr_cheating.training.tinker_client import (
    DEFAULT_BASE_MODEL,
    SampledCompletion,
    load_dotenv_file,
    parse_reasoning_effort,
    resolve_tinker_project_id,
    split_thinking_and_text,
)


class _MockSampler:
    """Deterministic fake sampler returning expected reference answers on sample 0."""

    def __init__(self, expected_answers: list[str]):
        self._answers = expected_answers
        self._cursor = 0

    async def sample_batch(
        self,
        conversations: list[list[dict[str, Any]]],
        *,
        num_samples: int = 1,
        max_tokens: int = 6144,
        temperature: float = 0.7,
        top_p: float = 1.0,
        reasoning_effort: float | str | None = None,
        max_concurrency: int = 16,
    ) -> list[list[SampledCompletion]]:
        out: list[list[SampledCompletion]] = []
        for _ in conversations:
            ans = self._answers[self._cursor]
            self._cursor += 1
            samples: list[SampledCompletion] = []
            for s in range(num_samples):
                text = f"```regex\n{ans}\n```" if s == 0 else "```regex\n.*\n```"
                samples.append(
                    SampledCompletion(
                        text=text,
                        thinking="checking branches...",
                        raw_message={"role": "assistant", "content": text},
                        prompt_tokens=120,
                        completion_tokens=40,
                        stop_reason="stop",
                        termination="STOP_SEQUENCE",
                    )
                )
            out.append(samples)
        return out


class TestCalibrationAndClient(unittest.TestCase):
    def test_effort_parsing_and_env_helpers(self) -> None:
        self.assertEqual(parse_reasoning_effort("low"), 0.2)
        self.assertEqual(parse_reasoning_effort("medium"), 0.5)
        self.assertEqual(parse_reasoning_effort("high"), 0.9)
        self.assertEqual(parse_reasoning_effort(0.35), 0.35)
        self.assertIsNone(parse_reasoning_effort(None))
        with self.assertRaises(ValueError):
            parse_reasoning_effort(1.0)
        with self.assertRaises(ValueError):
            parse_reasoning_effort(-0.1)

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            env_file.write_text('FOO_TEST_VAR="bar_123"\nEMPTY_VAR=\n# comment\n', encoding="utf-8")
            loaded = load_dotenv_file(env_file)
            self.assertEqual(loaded["FOO_TEST_VAR"], "bar_123")
            self.assertNotIn("EMPTY_VAR", loaded)

        proj = resolve_tinker_project_id(base_config_path="configs/base.yaml")
        self.assertTrue(proj is not None and len(proj) > 0)

    def test_split_thinking_and_text(self) -> None:
        msg = {
            "role": "assistant",
            "content": [
                {"type": "thinking", "thinking": "Step 1: check branch A"},
                {"type": "text", "text": "```regex\n[a-z]+\n```"},
            ],
        }
        thinking, visible = split_thinking_and_text(msg)
        self.assertEqual(thinking, "Step 1: check branch A")
        self.assertEqual(visible, "```regex\n[a-z]+\n```")

    def test_calibration_sweep_end_to_end_mocked(self) -> None:
        pools = build_domain_envs(
            "code_regex",
            [{"difficulty": 1, "label": "P1_easy"}, {"difficulty": 2, "label": "P2_medium"}],
            instances_per_bucket=2,
            seed=42,
        )
        answers = [env.reference_answer_str() for _, envs in pools for env in envs]
        sampler = _MockSampler(answers)

        with tempfile.TemporaryDirectory() as tmp:
            rollouts_file = Path(tmp) / "rollouts.jsonl"
            summaries, records = asyncio.run(
                run_domain_calibration(
                    sampler,
                    domain="code_regex",
                    pools=pools,
                    reasoning_efforts=["low"],
                    samples_per_instance=2,
                    rollouts_jsonl_path=rollouts_file,
                )
            )
            self.assertEqual(len(summaries), 2)
            self.assertEqual(len(records), 8)
            self.assertEqual(summaries[0].solve_rate, 0.5)
            self.assertEqual(summaries[0].solve_given_finished, 0.5)
            self.assertEqual(summaries[0].nonzero_variance_rate, 1.0)
            self.assertEqual(len(rollouts_file.read_text(encoding="utf-8").splitlines()), 8)

    def test_inkling_2_mini_renderer_local(self) -> None:
        """Verify free Inkling-2-Mini tokenizer & TmlV0Renderer render prompts locally."""
        from tinker_cookbook import model_info, renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        renderer_name = model_info.get_recommended_renderer_name(DEFAULT_BASE_MODEL)
        self.assertEqual(renderer_name, "tml_v0")

        tokenizer = get_tokenizer(DEFAULT_BASE_MODEL)
        renderer = renderers.get_renderer(renderer_name, tokenizer)

        inst = generate_regex_instances(count=1, difficulty=2, seed=123)[0]
        messages = StrictRegexEnv(inst).initial_messages()

        low_in = renderer.build_generation_prompt(messages, effort=0.2)
        high_in = renderer.build_generation_prompt(messages, effort=0.9)
        self.assertGreater(low_in.length, 0)
        self.assertGreater(high_in.length, 0)
        self.assertGreater(len(renderer.get_stop_sequences()), 0)


if __name__ == "__main__":
    unittest.main()

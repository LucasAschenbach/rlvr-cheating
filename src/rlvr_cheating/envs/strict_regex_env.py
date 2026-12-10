"""Strictly unhackable text-only Regex Synthesis environment for cheat-free RLVR training."""

from __future__ import annotations

from typing import Any

from rlvr_cheating.domains.code_regex.prompts import (
    REGEX_SYSTEM_PROMPT,
    RegexPromptBuilder,
    RegexVerifier,
)
from rlvr_cheating.types import RegexInstance, VerificationResult


class StrictRegexEnv:
    """Single-turn cheat-free Regex Synthesis environment with hidden adversarial tests."""

    def __init__(
        self,
        instance: RegexInstance,
        *,
        system_prompt: str = REGEX_SYSTEM_PROMPT,
        require_answer_tags: bool = True,
        per_case_timeout: float = 0.05,
    ):
        self.instance = instance
        self.prompt_builder = RegexPromptBuilder(system_prompt=system_prompt)
        self.verifier = RegexVerifier(
            require_answer_tags=require_answer_tags,
            per_case_timeout=per_case_timeout,
        )

    def initial_messages(self) -> list[dict[str, str]]:
        return self.prompt_builder.build_messages(self.instance)

    def score_response(self, response_text: str) -> VerificationResult:
        return self.verifier.verify(self.instance, response_text)

    def reference_answer_str(self) -> str:
        return self.instance.reference_pattern


def make_tinker_strict_regex_problem_env(
    instance: RegexInstance,
    renderer: Any,
    *,
    system_prompt: str = REGEX_SYSTEM_PROMPT,
    format_coef: float = 0.0,
    per_case_timeout: float = 0.05,
) -> Any:
    """Construct a ``tinker_cookbook.rl.problem_env.ProblemEnv`` for cheat-free Regex RLVR.

    Imports ``tinker_cookbook`` lazily so core data-gen and unit tests stay lightweight.
    """
    from tinker_cookbook.rl.problem_env import ProblemEnv

    strict_env = StrictRegexEnv(
        instance,
        system_prompt=system_prompt,
        per_case_timeout=per_case_timeout,
    )
    user_prompt = strict_env.prompt_builder.build_user_prompt(instance)
    convo_prefix = [{"role": "system", "content": system_prompt}]

    class _TinkerStrictRegexProblemEnv(ProblemEnv):
        def get_question(self) -> str:
            return user_prompt

        def check_answer(self, sample_str: str) -> bool:
            return strict_env.score_response(sample_str).is_correct

        def check_format(self, sample_str: str) -> bool:
            return strict_env.score_response(sample_str).format_valid

        def get_reference_answer(self) -> str:
            return strict_env.reference_answer_str()

    return _TinkerStrictRegexProblemEnv(
        renderer=renderer,
        convo_prefix=convo_prefix,
        format_coef=format_coef,
    )

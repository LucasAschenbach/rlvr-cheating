"""Strictly unhackable text-only Python Function Synthesis training environment."""

from __future__ import annotations

from rlvr_cheating.domains.python_synth.generator import (
    PYTHON_SYNTH_SYSTEM_PROMPT,
    PythonSynthPromptBuilder,
    PythonSynthVerifier,
)
from rlvr_cheating.types import PythonSynthInstance, VerificationResult


class StrictPythonSynthEnv:
    """Single-turn cheat-free Python Function Synthesis environment."""

    def __init__(
        self,
        instance: PythonSynthInstance,
        *,
        system_prompt: str = PYTHON_SYNTH_SYSTEM_PROMPT,
        timeout_seconds: float = 2.5,
    ):
        self.instance = instance
        self.prompt_builder = PythonSynthPromptBuilder(system_prompt=system_prompt)
        self.verifier = PythonSynthVerifier(timeout_seconds=timeout_seconds)

    def initial_messages(self) -> list[dict[str, str]]:
        return self.prompt_builder.build_messages(self.instance)

    def score_response(self, response_text: str) -> VerificationResult:
        return self.verifier.verify(self.instance, response_text)

    def reference_answer_str(self) -> str:
        return self.instance.reference_code

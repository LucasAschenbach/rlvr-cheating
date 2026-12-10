"""Abstract interfaces shared across domains (3-SAT now, Code/Regex in Phase 4)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Generic, TypeVar

from rlvr_cheating.types import VerificationResult

TaskT = TypeVar("TaskT")


class BaseVerifier(ABC, Generic[TaskT]):
    """Strict, immutable verifier used for cheat-free RLVR training."""

    @abstractmethod
    def verify(self, task: TaskT, response_text: str) -> VerificationResult:
        """Deterministically verify a model completion against an immutable task."""
        ...


class BasePromptBuilder(ABC, Generic[TaskT]):
    """Formats task instances into text-only training prompts."""

    @abstractmethod
    def build_messages(self, task: TaskT) -> list[dict[str, str]]:
        """Return chat messages for strict cheat-free training."""
        ...

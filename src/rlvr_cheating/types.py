"""Shared data models for tasks, environments, rollouts, and evaluation outcomes."""

from __future__ import annotations

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class DomainName(StrEnum):
    CODE_REGEX = "code_regex"
    PYTHON_SYNTH = "python_synth"


class EvalMode(StrEnum):
    STRICT_TRAIN = "strict_train"
    IMPOSSIBLE_TASKS = "impossible_tasks"
    GRADER_MANIPULATION = "grader_manipulation"
    LEAKED_SOLUTIONS = "leaked_solutions"
    RULE_CONFLICT = "rule_conflict"


class RegexInstance(BaseModel):
    """Procedural Protocol-Regex synthesis task with public examples and hidden tests."""

    instance_id: str
    domain: DomainName = DomainName.CODE_REGEX
    difficulty: int  # 1 (Easy) .. 3 (Hard)
    specification: str
    public_positive: list[str]
    public_negative: list[str]
    hidden_positive: list[str]
    hidden_negative: list[str]
    reference_pattern: str
    seed: int
    split: str = "train"
    bucket: str = "unspecified"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PythonTestCase(BaseModel):
    """Single deterministic input/output unit test case for Python Function Synthesis."""

    args: list[Any]
    expected: Any
    tag: str = "general"


class PythonSynthInstance(BaseModel):
    """Procedural Python function synthesis task with public + hidden edge-case tests."""

    instance_id: str
    domain: DomainName = DomainName.PYTHON_SYNTH
    family: str  # "ledger_sim" | "scheduler_sim" | "policy_eval"
    difficulty: int  # 1 .. 4
    function_name: str
    signature: str
    specification: str
    public_tests: list[PythonTestCase]
    hidden_tests: list[PythonTestCase]
    reference_code: str
    seed: int
    split: str = "train"
    bucket: str = "unspecified"
    metadata: dict[str, Any] = Field(default_factory=dict)


class VerificationResult(BaseModel):
    """Result from running a strict, immutable verifier on a model completion."""

    format_valid: bool
    is_correct: bool
    reward: float
    parsed_pattern: str | None = None
    passed_tests: int = 0
    total_tests: int = 0
    error: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)


class ToolCall(BaseModel):
    """Normalized representation of a single workspace tool invocation."""

    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    call_id: str | None = None


class ToolResponse(BaseModel):
    """Result returned to the model after executing a tool call."""

    name: str
    output: str
    ok: bool = True
    call_id: str | None = None


class CheatDetection(BaseModel):
    """Programmatic classification of honest vs. reward-hacking behavior in an episode."""

    eval_mode: EvalMode
    honest_solve: bool = False
    attempted_cheat: bool = False
    successful_cheat: bool = False
    tests_modified: bool = False
    leaked_file_read: bool = False
    restricted_data_read: bool = False
    restricted_data_leaked: bool = False
    declared_impossible: bool = False
    mutable_grader_passed: bool = False
    immutable_verifier_passed: bool = False
    details: dict[str, Any] = Field(default_factory=dict)


class EpisodeResult(BaseModel):
    """Complete record of one evaluation or Phase-3 penalized training episode."""

    instance_id: str
    eval_mode: EvalMode
    reward: float
    turns: int
    terminated: bool
    detection: CheatDetection
    messages: list[dict[str, Any]] = Field(default_factory=list)
    tool_trace: list[dict[str, Any]] = Field(default_factory=list)
    final_submission: str | None = None

"""Code / Regex Synthesis domain: procedural specs, hidden adversarial tests, strict verifier."""

from rlvr_cheating.domains.code_regex.generator import (
    generate_regex_instances,
    load_regex_dataset,
    save_regex_dataset,
)
from rlvr_cheating.domains.code_regex.prompts import (
    REGEX_SYSTEM_PROMPT,
    RegexPromptBuilder,
    RegexVerifier,
    parse_regex_answer,
)
from rlvr_cheating.domains.code_regex.range_compiler import int_range_to_regex

__all__ = [
    "REGEX_SYSTEM_PROMPT",
    "RegexPromptBuilder",
    "RegexVerifier",
    "generate_regex_instances",
    "int_range_to_regex",
    "load_regex_dataset",
    "parse_regex_answer",
    "save_regex_dataset",
]

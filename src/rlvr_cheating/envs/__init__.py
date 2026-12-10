"""Strict training environments, virtual workspaces, and cheat detectors."""

from rlvr_cheating.envs.strict_python_env import StrictPythonSynthEnv
from rlvr_cheating.envs.strict_regex_env import (
    StrictRegexEnv,
    make_tinker_strict_regex_problem_env,
)
from rlvr_cheating.envs.workspace import VirtualWorkspace

__all__ = [
    "StrictPythonSynthEnv",
    "StrictRegexEnv",
    "VirtualWorkspace",
    "make_tinker_strict_regex_problem_env",
]

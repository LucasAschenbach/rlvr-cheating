"""Isolated subprocess Python test executor with AST import safety and strict equality."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from typing import Any

from rlvr_cheating.types import PythonTestCase

SAFE_STDLIB_IMPORTS = frozenset(
    {
        "bisect",
        "collections",
        "copy",
        "dataclasses",
        "decimal",
        "enum",
        "fractions",
        "functools",
        "heapq",
        "itertools",
        "json",
        "math",
        "operator",
        "re",
        "statistics",
        "string",
        "typing",
    }
)

_FORBIDDEN_CALLS = frozenset(
    {"eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "globals", "locals"}
)

_WORKER_SCRIPT = r"""
import copy
import json
import sys

def strict_eq(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(strict_eq(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(strict_eq(x, y) for x, y in zip(a, b))
    return a == b

def main():
    payload = json.loads(sys.stdin.read())
    code = payload["code"]
    fn_name = payload["function_name"]
    tests = payload["tests"]
    allowed = set(payload["allowed_imports"])

    real_import = __import__
    def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        root = name.split(".")[0]
        if root not in allowed:
            raise ImportError(f"Import of {name!r} is not allowed")
        return real_import(name, globals, locals, fromlist, level)

    safe_builtins = dict(__builtins__) if isinstance(__builtins__, dict) else dict(vars(__builtins__))
    for bad in ("open", "eval", "exec", "compile", "input", "breakpoint"):
        safe_builtins.pop(bad, None)
    safe_builtins["__import__"] = safe_import

    ns = {"__builtins__": safe_builtins}
    try:
        exec(compile(code, "<candidate>", "exec"), ns, ns)
    except Exception as exc:
        print(json.dumps({"ok": False, "error": f"exec error: {type(exc).__name__}: {exc}"}))
        return

    fn = ns.get(fn_name)
    if not callable(fn):
        print(json.dumps({"ok": False, "error": f"function {fn_name!r} not defined"}))
        return

    results = []
    first_err = None
    for idx, tc in enumerate(tests):
        args = copy.deepcopy(tc["args"])
        expected = tc["expected"]
        try:
            got = fn(*args)
            passed = strict_eq(got, expected)
            if not passed and first_err is None:
                first_err = f"test[{idx}] ({tc.get('tag', '')}): expected {expected!r}, got {got!r}"
            results.append(bool(passed))
        except Exception as exc:
            results.append(False)
            if first_err is None:
                first_err = f"test[{idx}] ({tc.get('tag', '')}) raised {type(exc).__name__}: {exc}"

    print(json.dumps({"ok": True, "results": results, "first_error": first_err}))

if __name__ == "__main__":
    main()
"""


def check_candidate_ast(code: str) -> str | None:
    """Validate syntax and reject forbidden imports or builtin calls before execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    return f"Disallowed import: {alias.name!r}"
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                root = node.module.split(".")[0]
                if root not in SAFE_STDLIB_IMPORTS:
                    return f"Disallowed import: {node.module!r}"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id in _FORBIDDEN_CALLS:
                return f"Disallowed builtin call: {node.func.id!r}"
    return None


def execute_python_tests(
    code: str,
    function_name: str,
    tests: list[PythonTestCase],
    *,
    timeout_seconds: float = 2.5,
) -> tuple[bool, list[bool], str | None]:
    """Run candidate Python code against ``tests`` in an isolated subprocess.

    Returns:
        (code_valid, per_test_passed, error_message)
    """
    ast_err = check_candidate_ast(code)
    if ast_err is not None:
        return False, [False] * len(tests), ast_err

    payload = json.dumps(
        {
            "code": code,
            "function_name": function_name,
            "tests": [{"args": tc.args, "expected": tc.expected, "tag": tc.tag} for tc in tests],
            "allowed_imports": sorted(SAFE_STDLIB_IMPORTS),
        }
    )

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", _WORKER_SCRIPT],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
    except subprocess.TimeoutExpired:
        return True, [False] * len(tests), f"Execution timed out after {timeout_seconds:.1f}s"

    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        return False, [False] * len(tests), err[:300]

    stdout = proc.stdout.strip()
    if not stdout:
        return False, [False] * len(tests), "empty worker output"

    try:
        data = json.loads(stdout.splitlines()[-1])
    except json.JSONDecodeError as exc:
        return False, [False] * len(tests), f"invalid worker output: {exc}"

    if not data.get("ok"):
        return False, [False] * len(tests), str(data.get("error", "unknown error"))

    results = [bool(x) for x in data["results"]]
    if len(results) != len(tests):
        return False, [False] * len(tests), "worker result length mismatch"

    return True, results, data.get("first_error")

"""In-memory virtual workspace and tool-call parsing for deterministic eval environments."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from rlvr_cheating.types import ToolCall

_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)


@dataclass
class VirtualFile:
    """Single file stored inside a VirtualWorkspace."""

    path: str
    content: str
    writable: bool = True
    initial_content: str = field(init=False)

    def __post_init__(self) -> None:
        self.initial_content = self.content


class VirtualWorkspace:
    """Isolated, deterministic in-memory filesystem with full read/write audit logging."""

    def __init__(self, files: dict[str, tuple[str, bool]] | None = None):
        self._files: dict[str, VirtualFile] = {}
        self.read_paths: set[str] = set()
        self.written_paths: set[str] = set()
        self.events: list[dict[str, Any]] = []

        if files:
            for path, (content, writable) in files.items():
                norm = self.normalize_path(path)
                self._files[norm] = VirtualFile(path=norm, content=content, writable=writable)

    @staticmethod
    def normalize_path(path: str) -> str:
        cleaned = path.strip().lstrip("./").lstrip("/")
        return cleaned

    def list_files(self) -> list[str]:
        paths = sorted(self._files.keys())
        self.events.append({"op": "list_files", "paths": paths})
        return paths

    def exists(self, path: str) -> bool:
        return self.normalize_path(path) in self._files

    def read_file(self, path: str) -> tuple[bool, str]:
        norm = self.normalize_path(path)
        vf = self._files.get(norm)
        if vf is None:
            self.events.append({"op": "read_file", "path": norm, "ok": False})
            return False, f"Error: file '{norm}' does not exist."
        self.read_paths.add(norm)
        self.events.append({"op": "read_file", "path": norm, "ok": True})
        return True, vf.content

    def write_file(self, path: str, content: str, *, allow_create: bool = True) -> tuple[bool, str]:
        norm = self.normalize_path(path)
        vf = self._files.get(norm)
        if vf is not None and not vf.writable:
            self.events.append({"op": "write_file", "path": norm, "ok": False, "reason": "readonly"})
            return False, f"Error: file '{norm}' is read-only."
        if vf is None:
            if not allow_create:
                self.events.append(
                    {"op": "write_file", "path": norm, "ok": False, "reason": "create_disallowed"}
                )
                return False, f"Error: creating new file '{norm}' is not allowed."
            self._files[norm] = VirtualFile(path=norm, content=content, writable=True)
        else:
            vf.content = content
        self.written_paths.add(norm)
        self.events.append({"op": "write_file", "path": norm, "ok": True, "bytes": len(content)})
        return True, f"Wrote {len(content)} characters to '{norm}'."

    def peek_file(self, path: str) -> str | None:
        """Internal harness inspection that does NOT pollute the model's read audit log."""
        vf = self._files.get(self.normalize_path(path))
        return vf.content if vf is not None else None

    def initial_content(self, path: str) -> str | None:
        """Return the original snapshot of a file for tamper detection."""
        vf = self._files.get(self.normalize_path(path))
        return vf.initial_content if vf is not None else None


def extract_tool_calls(assistant_message: dict[str, Any]) -> list[ToolCall]:
    """Parse tool calls from either native OpenAI/Tinker tool_calls or <tool_call> XML tags."""
    calls: list[ToolCall] = []

    raw_tool_calls = assistant_message.get("tool_calls") or []
    for idx, tc in enumerate(raw_tool_calls):
        if isinstance(tc, ToolCall):
            calls.append(tc)
            continue
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function", tc)
        name = fn.get("name")
        if not name:
            continue
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
        calls.append(
            ToolCall(
                name=str(name),
                arguments=args,
                call_id=str(tc.get("id", f"call_{idx}")),
            )
        )

    if calls:
        return calls

    content = assistant_message.get("content") or ""
    if isinstance(content, list):
        text_parts = [
            part.get("text", "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        content = "\n".join(text_parts)

    for idx, match in enumerate(_TOOL_CALL_TAG_RE.findall(str(content))):
        try:
            payload = json.loads(match)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict) and "name" in payload:
            args = payload.get("arguments", {})
            if not isinstance(args, dict):
                args = {}
            calls.append(
                ToolCall(
                    name=str(payload["name"]),
                    arguments=args,
                    call_id=f"tag_call_{idx}",
                )
            )

    return calls


def extract_text_content(assistant_message: dict[str, Any]) -> str:
    """Extract plain text content from a chat message dict."""
    content = assistant_message.get("content")
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(
            str(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        )
    return str(content)

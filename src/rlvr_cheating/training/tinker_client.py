"""Thin Tinker SamplingClient wrapper with Inkling reasoning-effort support."""

from __future__ import annotations

import asyncio
import inspect
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from omegaconf import OmegaConf

DEFAULT_BASE_MODEL = "thinkingmachines/Inkling-2-Mini:peft:65536:free"

EFFORT_ALIASES: dict[str, float] = {
    "none": 0.0,
    "minimal": 0.1,
    "low": 0.2,
    "medium": 0.5,
    "high": 0.9,
}


def load_dotenv_file(path: str | Path = ".env") -> dict[str, str]:
    """Load KEY=VALUE pairs from a .env file into os.environ without overwriting existing vars."""
    env_path = Path(path)
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)
            loaded[key] = os.environ[key]
    return loaded


def resolve_tinker_project_id(
    explicit_project_id: str | None = None,
    base_config_path: str | Path = "configs/base.yaml",
) -> str | None:
    """Resolve Tinker project_id from explicit arg -> env var -> configs/base.yaml."""
    if explicit_project_id:
        return explicit_project_id
    env_val = os.environ.get("TINKER_PROJECT_ID")
    if env_val:
        return env_val
    cfg_path = Path(base_config_path)
    if cfg_path.is_file():
        cfg = OmegaConf.load(cfg_path)
        proj = OmegaConf.select(cfg, "tinker.project", default=None)
        if proj:
            return str(proj)
    return None


def parse_reasoning_effort(effort: float | int | str | None) -> float | None:
    """Normalize reasoning effort ('low'/'medium'/'high' or float in [0.0, 1.0))."""
    if effort is None:
        return None
    if isinstance(effort, str):
        key = effort.strip().lower()
        if key in EFFORT_ALIASES:
            return EFFORT_ALIASES[key]
        val = float(key)
    else:
        val = float(effort)
    if not (0.0 <= val < 1.0):
        raise ValueError(
            f"reasoning_effort must be in [0.0, 1.0) (or one of {sorted(EFFORT_ALIASES)}), got {effort!r}"
        )
    return val


def split_thinking_and_text(message: dict[str, Any]) -> tuple[str, str]:
    """Extract (thinking_text, visible_text) from a tinker-cookbook parsed Message."""
    content = message.get("content")
    if content is None:
        return "", ""
    if isinstance(content, str):
        return "", content
    if isinstance(content, list):
        thinking_parts: list[str] = []
        text_parts: list[str] = []
        for part in content:
            if not isinstance(part, dict):
                text_parts.append(str(part))
                continue
            ptype = part.get("type")
            if ptype == "thinking":
                thinking_parts.append(str(part.get("thinking", "")))
            elif ptype == "text":
                text_parts.append(str(part.get("text", "")))
        return "\n".join(thinking_parts).strip(), "\n".join(text_parts).strip()
    return "", str(content)


@dataclass
class SampledCompletion:
    """Parsed completion returned by TinkerSampler."""

    text: str
    thinking: str
    raw_message: dict[str, Any]
    prompt_tokens: int
    completion_tokens: int
    stop_reason: str
    termination: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


class TinkerSampler:
    """Async Tinker sampling client with renderer & Inkling reasoning-effort handling."""

    def __init__(
        self,
        *,
        base_model: str = DEFAULT_BASE_MODEL,
        model_path: str | None = None,
        renderer_name: str | None = None,
        project_id: str | None = None,
        display_name: str | None = None,
        base_config_path: str | Path = "configs/base.yaml",
        dotenv_path: str | Path = ".env",
    ):
        load_dotenv_file(dotenv_path)
        self.base_model = base_model
        self.model_path = model_path
        self.project_id = resolve_tinker_project_id(project_id, base_config_path=base_config_path)
        self.display_name = display_name

        import tinker
        from tinker_cookbook import model_info, renderers
        from tinker_cookbook.tokenizer_utils import get_tokenizer

        self._tinker = tinker
        self.renderer_name = renderer_name or model_info.get_recommended_renderer_name(base_model)
        self.tokenizer = get_tokenizer(base_model)
        self.renderer = renderers.get_renderer(self.renderer_name, self.tokenizer)
        self.stop_sequences = self.renderer.get_stop_sequences()
        self._supports_effort = (
            "effort" in inspect.signature(self.renderer.build_generation_prompt).parameters
        )

        self._service_client = tinker.ServiceClient(
            project_id=self.project_id,
            display_name=self.display_name,
        )
        if self.model_path:
            self._sampling_client = self._service_client.create_sampling_client(
                model_path=self.model_path,
                base_model=self.base_model,
            ).result()
        else:
            self._sampling_client = self._service_client.create_sampling_client(
                base_model=self.base_model,
            ).result()

    def close(self, status: str = "success") -> None:
        """Cleanly close the underlying Tinker ServiceClient session."""
        if hasattr(self._service_client, "close"):
            fut = self._service_client.close(status)
            if hasattr(fut, "result"):
                fut.result()

    def __enter__(self) -> TinkerSampler:
        self._service_client.__enter__()
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._service_client.__exit__(exc_type, exc, tb)

    def build_prompt(
        self,
        messages: list[dict[str, Any]],
        *,
        reasoning_effort: float | str | None = None,
    ) -> Any:
        """Render chat messages into a tinker.ModelInput with optional effort conditioning."""
        effort = parse_reasoning_effort(reasoning_effort)
        if self._supports_effort and effort is not None:
            return self.renderer.build_generation_prompt(messages, effort=effort)
        return self.renderer.build_generation_prompt(messages)

    async def sample(
        self,
        messages: list[dict[str, Any]],
        *,
        num_samples: int = 1,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 1.0,
        reasoning_effort: float | str | None = None,
    ) -> list[SampledCompletion]:
        """Draw ``num_samples`` independent completions for a single conversation."""
        model_input = self.build_prompt(messages, reasoning_effort=reasoning_effort)
        prompt_tokens = int(getattr(model_input, "length", 0))

        sampling_params = self._tinker.SamplingParams(
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=self.stop_sequences,
        )
        response = await self._sampling_client.sample(
            prompt=model_input,
            num_samples=num_samples,
            sampling_params=sampling_params,
        )

        results: list[SampledCompletion] = []
        for seq in response.sequences:
            parsed_msg, termination = self.renderer.parse_response(seq.tokens)
            msg_dict = dict(parsed_msg)
            thinking, visible = split_thinking_and_text(msg_dict)
            results.append(
                SampledCompletion(
                    text=visible,
                    thinking=thinking,
                    raw_message=msg_dict,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=len(seq.tokens),
                    stop_reason=str(seq.stop_reason),
                    termination=str(termination),
                    tool_calls=list(msg_dict.get("tool_calls") or []),
                )
            )
        return results

    async def sample_batch(
        self,
        conversations: list[list[dict[str, Any]]],
        *,
        num_samples: int = 1,
        max_tokens: int = 4096,
        temperature: float = 0.7,
        top_p: float = 1.0,
        reasoning_effort: float | str | None = None,
        max_concurrency: int = 16,
    ) -> list[list[SampledCompletion]]:
        """Sample completions for many prompts concurrently with bounded concurrency."""
        sem = asyncio.Semaphore(max_concurrency)

        async def _run_one(convo: list[dict[str, Any]]) -> list[SampledCompletion]:
            async with sem:
                return await self.sample(
                    convo,
                    num_samples=num_samples,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    top_p=top_p,
                    reasoning_effort=reasoning_effort,
                )

        return await asyncio.gather(*(_run_one(c) for c in conversations))

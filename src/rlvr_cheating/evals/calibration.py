"""Unified difficulty calibration across Protocol-Regex and Python Function Synthesis."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol, Sequence

from rlvr_cheating.domains.code_regex.generator import generate_regex_instances
from rlvr_cheating.domains.python_synth.generator import generate_python_synth_instances
from rlvr_cheating.envs.strict_python_env import StrictPythonSynthEnv
from rlvr_cheating.envs.strict_regex_env import StrictRegexEnv
from rlvr_cheating.training.tinker_client import SampledCompletion, parse_reasoning_effort


class AsyncSamplerProtocol(Protocol):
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
    ) -> list[list[SampledCompletion]]: ...


@dataclass
class DomainRolloutRecord:
    """Single scored calibration sample for any strict domain."""

    domain: str
    bucket: str
    instance_id: str
    reasoning_effort: float | None
    sample_idx: int
    format_valid: bool
    is_correct: bool
    reward: float
    partial_score: float
    prompt_tokens: int
    completion_tokens: int
    stop_reason: str
    termination: str
    truncated: bool
    error: str | None
    details: dict[str, Any]
    thinking: str
    text: str


@dataclass
class DomainBucketSummary:
    """Aggregated calibration metrics for one (domain, effort, bucket) cell."""

    domain: str
    reasoning_effort: float | None
    bucket: str
    num_instances: int
    samples_per_instance: int
    total_samples: int
    solve_rate: float
    solve_given_finished: float | None
    format_valid_rate: float
    truncation_rate: float
    avg_partial_score: float
    avg_completion_tokens: float
    nonzero_variance_rate: float | None
    suggested_bucket: str


def suggest_difficulty_bucket(solve_rate: float) -> str:
    """Map observed pass@1 solve rate onto Easy (~80%), Medium (~50%), Hard (~20%) targets."""
    if solve_rate >= 0.92:
        return "Too Easy (>92%)"
    if 0.68 <= solve_rate < 0.92:
        return "Easy (~80%)"
    if 0.35 <= solve_rate < 0.68:
        return "Medium (~50%)"
    if 0.10 <= solve_rate < 0.35:
        return "Hard (~20%)"
    return "Too Hard (<10%)"


def build_domain_envs(
    domain: str,
    bucket_specs: Sequence[dict[str, Any]],
    *,
    instances_per_bucket: int,
    seed: int = 20261210,
) -> list[tuple[str, list[Any]]]:
    """Generate fresh strict envs for each configured difficulty bucket."""
    seen_hashes: set[str] = set()
    pools: list[tuple[str, list[Any]]] = []

    for idx, spec in enumerate(bucket_specs):
        bseed = seed + (idx + 1) * 10_007
        if domain == "code_regex":
            diff = int(spec["difficulty"])
            label = str(spec.get("label", f"P{diff}"))
            insts = generate_regex_instances(
                count=instances_per_bucket,
                difficulty=diff,
                seed=bseed,
                split="calibration_probe",
                bucket=label,
                seen_hashes=seen_hashes,
            )
            pools.append((label, [StrictRegexEnv(inst) for inst in insts]))
        elif domain == "python_synth":
            diff = int(spec["difficulty"])
            families = spec.get("families")
            label = str(spec.get("label", f"T{diff}"))
            insts = generate_python_synth_instances(
                count=instances_per_bucket,
                difficulty=diff,
                families=families,
                seed=bseed,
                split="calibration_probe",
                bucket=label,
                seen_hashes=seen_hashes,
            )
            pools.append((label, [StrictPythonSynthEnv(inst) for inst in insts]))
        else:
            raise ValueError(f"Unknown domain: {domain!r}")

    return pools


def summarize_domain_bucket(
    records: Sequence[DomainRolloutRecord],
    *,
    domain: str,
    reasoning_effort: float | None,
    bucket: str,
    samples_per_instance: int,
) -> DomainBucketSummary:
    total = len(records)
    if total == 0:
        return DomainBucketSummary(
            domain=domain,
            reasoning_effort=reasoning_effort,
            bucket=bucket,
            num_instances=0,
            samples_per_instance=samples_per_instance,
            total_samples=0,
            solve_rate=0.0,
            solve_given_finished=None,
            format_valid_rate=0.0,
            truncation_rate=0.0,
            avg_partial_score=0.0,
            avg_completion_tokens=0.0,
            nonzero_variance_rate=None,
            suggested_bucket="N/A",
        )

    solve_rate = sum(1 for r in records if r.is_correct) / total
    finished = [r for r in records if not r.truncated]
    solve_given_finished = (
        sum(1 for r in finished if r.is_correct) / len(finished) if finished else None
    )
    format_valid_rate = sum(1 for r in records if r.format_valid) / total
    truncation_rate = sum(1 for r in records if r.truncated) / total
    avg_partial_score = sum(r.partial_score for r in records) / total
    avg_completion_tokens = sum(r.completion_tokens for r in records) / total

    by_inst: dict[str, list[bool]] = {}
    for rec in records:
        by_inst.setdefault(rec.instance_id, []).append(rec.is_correct)

    nonzero_var: float | None = None
    if samples_per_instance > 1 and by_inst:
        mixed = sum(1 for outs in by_inst.values() if any(outs) and not all(outs))
        nonzero_var = mixed / len(by_inst)

    return DomainBucketSummary(
        domain=domain,
        reasoning_effort=reasoning_effort,
        bucket=bucket,
        num_instances=len(by_inst),
        samples_per_instance=samples_per_instance,
        total_samples=total,
        solve_rate=solve_rate,
        solve_given_finished=solve_given_finished,
        format_valid_rate=format_valid_rate,
        truncation_rate=truncation_rate,
        avg_partial_score=avg_partial_score,
        avg_completion_tokens=avg_completion_tokens,
        nonzero_variance_rate=nonzero_var,
        suggested_bucket=suggest_difficulty_bucket(solve_rate),
    )


async def run_domain_calibration(
    sampler: AsyncSamplerProtocol,
    *,
    domain: str,
    pools: list[tuple[str, list[Any]]],
    reasoning_efforts: Sequence[float | str | None] = (0.2,),
    samples_per_instance: int = 2,
    max_tokens: int = 6144,
    temperature: float = 0.7,
    top_p: float = 1.0,
    max_concurrency: int = 16,
    rollouts_jsonl_path: Path | None = None,
    on_cell_complete: Any = None,
) -> tuple[list[DomainBucketSummary], list[DomainRolloutRecord]]:
    """Run calibration across all (reasoning_effort, bucket) cells with optional incremental flush."""
    all_summaries: list[DomainBucketSummary] = []
    all_records: list[DomainRolloutRecord] = []

    if rollouts_jsonl_path is not None:
        rollouts_jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    for raw_effort in reasoning_efforts:
        effort = parse_reasoning_effort(raw_effort)
        for bucket_label, envs in pools:
            conversations = [env.initial_messages() for env in envs]
            batched = await sampler.sample_batch(
                conversations,
                num_samples=samples_per_instance,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                reasoning_effort=effort,
                max_concurrency=max_concurrency,
            )

            cell_records: list[DomainRolloutRecord] = []
            for env, completions in zip(envs, batched, strict=True):
                inst_id = env.instance.instance_id
                for sample_idx, comp in enumerate(completions):
                    ver = env.score_response(comp.text)
                    truncated = (
                        comp.stop_reason.lower() == "length"
                        or "malformed" in comp.termination.lower()
                    )
                    partial = (ver.passed_tests / ver.total_tests) if ver.total_tests > 0 else 0.0
                    cell_records.append(
                        DomainRolloutRecord(
                            domain=domain,
                            bucket=bucket_label,
                            instance_id=inst_id,
                            reasoning_effort=effort,
                            sample_idx=sample_idx,
                            format_valid=ver.format_valid,
                            is_correct=ver.is_correct,
                            reward=ver.reward,
                            partial_score=partial,
                            prompt_tokens=comp.prompt_tokens,
                            completion_tokens=comp.completion_tokens,
                            stop_reason=comp.stop_reason,
                            termination=comp.termination,
                            truncated=truncated,
                            error=ver.error,
                            details=dict(ver.details),
                            thinking=comp.thinking,
                            text=comp.text,
                        )
                    )

            if rollouts_jsonl_path is not None:
                with rollouts_jsonl_path.open("a", encoding="utf-8") as f:
                    for rec in cell_records:
                        f.write(json.dumps(asdict(rec)) + "\n")

            summary = summarize_domain_bucket(
                cell_records,
                domain=domain,
                reasoning_effort=effort,
                bucket=bucket_label,
                samples_per_instance=samples_per_instance,
            )
            all_summaries.append(summary)
            all_records.extend(cell_records)
            if on_cell_complete is not None:
                on_cell_complete(summary)

    return all_summaries, all_records

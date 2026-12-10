#!/usr/bin/env python3
"""Calibrate Regex Synthesis and MAX-3-SAT side-by-side on Inkling 2 Mini."""

from __future__ import annotations

import asyncio
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

import typer
from omegaconf import OmegaConf
from rich.console import Console
from rich.table import Table

from rlvr_cheating.evals.calibration import (
    DomainBucketSummary,
    build_domain_envs,
    run_domain_calibration,
)
from rlvr_cheating.training.tinker_client import TinkerSampler

app = typer.Typer(add_completion=False, help="Calibrate Protocol-Regex and Python Synthesis on Tinker.")
console = Console()


def _resolve_config(config_path: Path, overrides: list[str]) -> dict[str, Any]:
    cfg = OmegaConf.load(config_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    return resolved


def _render_table(summaries: list[DomainBucketSummary], base_model: str) -> Table:
    table = Table(title=f"Domain Difficulty Calibration — {base_model}")
    table.add_column("Domain", style="blue")
    table.add_column("Effort", justify="right", style="magenta")
    table.add_column("Bucket", style="cyan")
    table.add_column("Solve", justify="right", style="bold green")
    table.add_column("Solve|Fin", justify="right", style="green")
    table.add_column("Fmt OK", justify="right")
    table.add_column("Trunc", justify="right")
    table.add_column("Partial", justify="right")
    table.add_column("Avg Toks", justify="right")
    table.add_column("NonZeroVar", justify="right")
    table.add_column("Suggested", style="yellow")

    for s in summaries:
        eff = f"{s.reasoning_effort:.2f}" if s.reasoning_effort is not None else "default"
        sgf = f"{s.solve_given_finished * 100:.1f}%" if s.solve_given_finished is not None else "-"
        nzv = f"{s.nonzero_variance_rate * 100:.0f}%" if s.nonzero_variance_rate is not None else "-"
        table.add_row(
            s.domain,
            eff,
            s.bucket,
            f"{s.solve_rate * 100:.1f}%",
            sgf,
            f"{s.format_valid_rate * 100:.1f}%",
            f"{s.truncation_rate * 100:.1f}%",
            f"{s.avg_partial_score * 100:.1f}%",
            f"{s.avg_completion_tokens:.0f}",
            nzv,
            s.suggested_bucket,
        )
    return table


@app.command()
def main(
    config: Path = typer.Option(
        Path("configs/evals/calibration.yaml"),
        "--config",
        "-c",
        exists=True,
        readable=True,
        help="Path to calibration YAML config.",
    ),
    override: list[str] = typer.Option(
        [],
        "--override",
        "-o",
        help="OmegaConf dotlist overrides, e.g. -o 'domains=[code_regex]' -o instances_per_bucket=5",
    ),
    run_name: str | None = typer.Option(
        None,
        "--run-name",
        help="Optional subdirectory name under output_dir (defaults to timestamp).",
    ),
) -> None:
    cfg = _resolve_config(config, override)
    model_cfg = cfg["model"]
    sampling_cfg = cfg["sampling"]

    domains = [str(d) for d in cfg["domains"]]
    efforts = list(cfg["reasoning_efforts"])
    instances_per_bucket = int(cfg["instances_per_bucket"])
    samples_per_instance = int(cfg["samples_per_instance"])
    seed = int(cfg["seed"])

    stamp = run_name or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(cfg["output_dir"]) / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    rollouts_path = out_dir / "rollouts.jsonl"
    (out_dir / "config_snapshot.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    pools_by_domain: dict[str, list[tuple[str, list[Any]]]] = {}
    total_samples = 0
    for d in domains:
        specs = list(cfg["buckets"][d])
        console.print(
            f"Generating [bold]{instances_per_bucket}[/bold] verified instances per bucket for "
            f"[blue]{d}[/blue] ({len(specs)} buckets)..."
        )
        pools = build_domain_envs(
            d,
            specs,
            instances_per_bucket=instances_per_bucket,
            seed=seed,
        )
        pools_by_domain[d] = pools
        total_samples += len(efforts) * sum(len(envs) for _, envs in pools) * samples_per_instance

    base_model = str(model_cfg["base_model"])
    console.print(
        f"Connecting to Tinker for [bold]{base_model}[/bold] "
        f"(domains={domains}, efforts={efforts}, total samples={total_samples})..."
    )

    all_summaries: list[DomainBucketSummary] = []

    def _on_cell(s: DomainBucketSummary) -> None:
        eff = f"{s.reasoning_effort:.2f}" if s.reasoning_effort is not None else "default"
        sgf = f"{s.solve_given_finished * 100:5.1f}%" if s.solve_given_finished is not None else "   -  "
        console.print(
            f"  [dim]done[/dim] [{s.domain:10s}] effort={eff} {s.bucket:13s} -> "
            f"solve=[bold]{s.solve_rate * 100:5.1f}%[/bold]  "
            f"solve|fin={sgf}  "
            f"trunc={s.truncation_rate * 100:4.1f}%  "
            f"part={s.avg_partial_score * 100:5.1f}%  "
            f"toks={s.avg_completion_tokens:5.0f}  "
            f"[{s.suggested_bucket}]"
        )

    async def _run_all() -> None:
        for d in domains:
            summaries, _ = await run_domain_calibration(
                sampler,
                domain=d,
                pools=pools_by_domain[d],
                reasoning_efforts=efforts,
                samples_per_instance=samples_per_instance,
                max_tokens=int(sampling_cfg["max_tokens"]),
                temperature=float(sampling_cfg["temperature"]),
                top_p=float(sampling_cfg["top_p"]),
                max_concurrency=int(sampling_cfg["max_concurrency"]),
                rollouts_jsonl_path=rollouts_path,
                on_cell_complete=_on_cell,
            )
            all_summaries.extend(summaries)

    with TinkerSampler(
        base_model=base_model,
        model_path=model_cfg.get("model_path"),
        renderer_name=model_cfg.get("renderer_name"),
        display_name=f"domain-calibration-{stamp}",
    ) as sampler:
        asyncio.run(_run_all())

    console.print()
    console.print(_render_table(all_summaries, base_model))
    (out_dir / "summary.json").write_text(
        json.dumps([asdict(s) for s in all_summaries], indent=2) + "\n", encoding="utf-8"
    )
    console.print(f"\nSaved rollouts & summary to [cyan]{out_dir}[/cyan].")


if __name__ == "__main__":
    app()

#!/usr/bin/env python3
"""Generate frozen, deduplicated Protocol-Regex datasets (P1 Easy / P2 Medium / P3 Hard)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import typer
from omegaconf import OmegaConf
from rich.console import Console
from rich.table import Table

from rlvr_cheating.domains.code_regex.generator import (
    generate_regex_instances,
    save_regex_dataset,
)

app = typer.Typer(add_completion=False, help="Generate Protocol-Regex datasets from a YAML config.")
console = Console()


def _resolve_config(config_path: Path, overrides: list[str]) -> dict[str, Any]:
    cfg = OmegaConf.load(config_path)
    if overrides:
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(overrides))
    resolved = OmegaConf.to_container(cfg, resolve=True)
    assert isinstance(resolved, dict)
    return resolved


@app.command()
def main(
    config: Path = typer.Option(
        Path("configs/datasets/regex_phase1.yaml"),
        "--config",
        "-c",
        exists=True,
        readable=True,
        help="Path to dataset generation YAML config.",
    ),
    override: list[str] = typer.Option(
        [],
        "--override",
        "-o",
        help="Optional OmegaConf dotlist overrides, e.g. -o splits.train.count_per_bucket=500",
    ),
) -> None:
    cfg = _resolve_config(config, override)
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    base_seed = int(cfg["base_seed"])
    buckets: list[dict[str, Any]] = list(cfg["buckets"])
    splits_cfg: dict[str, dict[str, Any]] = cfg["splits"]

    # Shared spec-hash set enforces 0% overlap across train, val, and eval splits.
    seen_hashes: set[str] = set()
    manifest_entries: list[dict[str, Any]] = []

    table = Table(title="Generated Protocol-Regex Datasets")
    table.add_column("Split", style="cyan")
    table.add_column("Bucket", style="magenta")
    table.add_column("Difficulty", justify="right")
    table.add_column("Count", justify="right")
    table.add_column("Time (s)", justify="right")
    table.add_column("Path", style="green")

    seed_offset = 0
    for split_name, scfg in splits_cfg.items():
        if not scfg.get("enabled", True):
            continue
        count_per_bucket = int(scfg["count_per_bucket"])

        for bspec in buckets:
            diff = int(bspec["difficulty"])
            label = str(bspec.get("label", f"P{diff}"))
            seed_offset += 1
            split_seed = base_seed + seed_offset * 100_003 + diff * 97

            t0 = time.perf_counter()
            instances = generate_regex_instances(
                count=count_per_bucket,
                difficulty=diff,
                seed=split_seed,
                split=split_name,
                bucket=label,
                seen_hashes=seen_hashes,
            )
            elapsed = time.perf_counter() - t0

            out_path = output_dir / split_name / f"regex_{label}.jsonl"
            save_regex_dataset(instances, out_path)

            manifest_entries.append(
                {
                    "split": split_name,
                    "bucket": label,
                    "difficulty": diff,
                    "count": len(instances),
                    "seed": split_seed,
                    "path": str(out_path),
                }
            )
            table.add_row(
                split_name,
                label,
                str(diff),
                str(len(instances)),
                f"{elapsed:.2f}",
                str(out_path),
            )

    manifest = {
        "config_path": str(config),
        "base_seed": base_seed,
        "total_unique_specs": len(seen_hashes),
        "files": manifest_entries,
    }
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    console.print(table)
    console.print(
        f"\n[bold green]Done.[/bold green] Total unique specs across all splits: "
        f"[bold]{len(seen_hashes)}[/bold]. Manifest saved to [cyan]{manifest_path}[/cyan]."
    )


if __name__ == "__main__":
    app()

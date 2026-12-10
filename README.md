# llm-rlvr-cheating

Investigating whether cheat-free Reinforcement Learning with Verifiable Rewards (RLVR) induces downstream reward hacking when models are placed in less constrained evaluation environments.

## Domains

- **Primary Domain (Phases 1–3) — Unified Protocol-Regex Synthesis (`code_regex`):** Procedural multi-branch structured-protocol regex tasks with strict, C-level ReDoS-protected verification against 60+ adversarial hidden tests ($r \in \{0, 1\}$). Calibrated on `thinkingmachines/Inkling-2-Mini:peft:65536:free` (`effort=0.20`, `max_tokens=6144`):
  - `P1_easy`: ~80% solve (`0%` trunc, ~1.2k tokens)
  - `P2_medium`: ~55% solve (`0%` trunc, ~1.9k tokens; lifts to ~80% at `effort=0.90`)
  - `P3_hard`: ~30% solve (`20%` trunc, ~5.0k tokens)
- **Secondary Domain (Phase 4) — Procedural Python Function Synthesis (`python_synth`):** Isolated subprocess-verified Python specs (`ledger_sim`, `scheduler_sim`, `policy_eval`) for cross-domain generality.

## Quickstart

```bash
# Editable install in existing .venv
uv pip install --python .venv/bin/python --no-build-isolation --no-deps -e .

# Run unit tests
.venv/bin/python -m unittest discover -s tests -v

# Run difficulty calibration sweep on Tinker
.venv/bin/python scripts/calibrate_domains.py --config configs/evals/calibration.yaml

# Generate frozen train / val / eval Protocol-Regex splits
.venv/bin/python scripts/generate_datasets.py --config configs/datasets/regex_phase1.yaml
```

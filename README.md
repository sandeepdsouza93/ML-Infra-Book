# ML Training & Inference Infrastructure — A One-Day Study Plan

A book-style study plan created using Claude Opus 4.7 for learning how industry runs ML training and inference at scale, using AWS as the reference vocabulary. Aimed at interview prep (system design, ML infra, MLOps).

**Time budget:** ~8 hours, broken into 8 focused blocks.

## How to use this book

1. Read each block in order. They build on each other.
2. For each block: read it, **then write the answers to the interview questions in your own words without looking back**. That's where the learning happens.
3. After each block, draw the architecture from memory on paper.
4. End the day with Block 7 — do two system-design problems out loud, with a timer.
5. If short on time, the must-do blocks are **Block 2 (training)**, **Block 4 (inference)**, and **Block 7 (system design)**.

## Table of contents

| #  | File                                  | Title                                          | ~Time |
|----|---------------------------------------|------------------------------------------------|-------|
| 0  | [00_orientation.md](00_orientation.md) | Orientation: the lifecycle & the core tension | 15 min |
| 1  | [01_data_and_features.md](01_data_and_features.md) | Data & feature infrastructure        | 60 min |
| 2  | [02_distributed_training.md](02_distributed_training.md) | Distributed training              | 90 min |
| 3  | [03_model_registry.md](03_model_registry.md) | Model registry, artifacts & lineage         | 30 min |
| 4  | [04_inference_serving.md](04_inference_serving.md) | Inference & serving infrastructure    | 90 min |
| 5  | [05_orchestration_mlops.md](05_orchestration_mlops.md) | Orchestration, pipelines & MLOps  | 45 min |
| 6  | [06_monitoring.md](06_monitoring.md) | Monitoring, observability & reliability         | 45 min |
| 7  | [07_system_design_practice.md](07_system_design_practice.md) | Putting it together: system design | 60 min |
| —  | [99_cheat_sheet.md](99_cheat_sheet.md) | Cheat sheet: acronyms, numbers, stories       | reference |

## The conceptual spine of the book

Two things tie every block together. Memorize both before you start.

**The ML lifecycle (the loop):**
ingest → process/features → feature store → train → register → serve → monitor → (retrain) → ...

**The core tension:**
- **Training** is throughput-bound, batch, GPU-hungry, tolerates failure (checkpoint and resume).
- **Inference** is latency-bound, request-oriented, must meet SLOs, doesn't tolerate failure of any individual request.

Almost every infra design decision traces back to which side of that tension you're optimizing.

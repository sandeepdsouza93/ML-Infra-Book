# Block 0 — Orientation (15 min)

> **Goal:** Lock in the mental model that the rest of the book hangs on — the ML lifecycle and the training-vs-inference tension.

---

## 1. The ML lifecycle (the loop)

Every production ML system is some version of this loop. Memorize it — almost every system design question maps onto one or more of these stages.

```
   ┌─────────────────────────────────────────────────────────┐
   │                                                         │
   ▼                                                         │
┌──────────┐   ┌────────────┐   ┌──────────┐   ┌──────────┐  │
│ Data     │ → │ Processing │ → │ Feature  │ → │ Training │  │
│ ingest   │   │ + features │   │ store    │   │          │  │
└──────────┘   └────────────┘   └────┬─────┘   └────┬─────┘  │
                                     │              │        │
                                     ▼              ▼        │
                                ┌──────────┐  ┌──────────┐   │
                                │ Serving  │  │ Model    │   │
                                │ /        │←─│ registry │   │
                                │ inference│  └──────────┘   │
                                └────┬─────┘                 │
                                     ▼                       │
                                ┌──────────┐                 │
                                │ Monitor  │─────────────────┘
                                │ + drift  │   (triggers retrain)
                                └──────────┘
```

The stages:

1. **Data ingestion & storage** — raw data lands somewhere durable (S3, Kafka).
2. **Processing & feature engineering** — turn raw data into model-ready features (Spark, Flink).
3. **Feature store** — serve consistent features to *both* training and inference.
4. **Training** — produces a model artifact.
5. **Model registry** — versioned store with metadata, approval state, lineage.
6. **Serving** — online (real-time), batch (offline), async, or streaming.
7. **Monitoring** — system metrics + model metrics (drift, accuracy).
8. **Continuous training (CT)** — close the loop: monitoring or schedule triggers retraining.

**Why it's a loop, not a pipeline:** the world changes. The data your model trained on stops looking like today's data. Without the feedback loop, models silently rot.

---

## 2. The core tension: training vs inference

| Dimension          | Training                          | Inference                                  |
|--------------------|-----------------------------------|--------------------------------------------|
| Optimized for      | **Throughput** (samples/sec)      | **Latency** (p50, p99 in ms)               |
| Workload shape     | Batch, long-running (hours–weeks) | Many small requests, must respond in ms    |
| Compute            | GPUs/TPUs, often clusters         | Mix: GPUs for big models, CPUs for small   |
| Cost driver        | GPU-hours                         | Replica count × uptime                     |
| Tolerates failure? | Yes — checkpoint and resume       | No — request fails immediately             |
| Network            | High intra-cluster BW critical    | Low request latency critical               |
| Scaling pattern    | Scale up for one job              | Scale out + autoscale on load              |

Almost every interesting infra tradeoff falls out of this table. Examples:

- **Quantization** matters in inference (latency, cost) but is often skipped in training (accuracy).
- **Checkpointing** is critical for training (lose hours otherwise) but irrelevant for inference.
- **Dynamic batching** is a serving trick to recover throughput at the cost of a tiny latency hit.

---

## Quick check — answer these out loud before moving on

1. What problem does the feedback loop (monitoring → retraining) solve?
2. Name two design decisions that would be different if you cared about training cost vs inference cost.
3. Where in the lifecycle does "training/serving skew" come from? (Hint: it's about two stages using the *same thing* differently.)

---

**Next:** [Block 1 — Data & Feature Infrastructure](01_data_and_features.md)
